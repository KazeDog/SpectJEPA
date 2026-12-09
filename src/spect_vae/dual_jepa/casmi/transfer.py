"""Frozen JEPA downstream transfer to a locked CASMI development panel.

Not a CASMI-trained model or a certified clean holdout benchmark. Query APIs
accept observed fields only; all candidate structures come from the fixed library.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .candidates import CandidateLibrary, fingerprint
from .core import identity_policy, reciprocal_rank, sha256, write_json
from .reference import connect

OBSERVED = ('spectrum_id', 'precursor', 'adduct', 'mode', 'instrument', 'energy', 'peaks', 'peak_error')


def observations(rows):
    return [{k: r[k] for k in OBSERVED} for r in rows]


def checked_queries(rows):
    for r in rows:
        if set(r) != set(OBSERVED):
            raise ValueError('Only observed spectrum fields may enter prediction')


def supported_forward(r):
    return (r['adduct'] == '[M+H]+' and r['mode'] == 'positive'
            and r['precursor'] is not None and np.isfinite(r['precursor'])
            and 0 < r['precursor'] <= 1000 and r['peak_error'] is None)


def energies(raw):
    value = json.loads(raw)
    values = value if isinstance(value, list) else [value]
    return sorted({float(v) for v in values if isinstance(v, (int, float))
                   and np.isfinite(v) and v >= 0}) or [None]


def prepare_panel(data, library, output, count=500):
    if count < 1:
        raise ValueError('Positive panel size required')
    policy = identity_policy()
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((data/'audit.json').read_text())
    if audit['identity_policy'] != policy or sha256(data/'index.sqlite') != audit['index_sha256']:
        raise ValueError('CASMI source binding differs')
    db = connect(data/'index.sqlite')
    lib = CandidateLibrary(library)
    keys = [r[0] for r in db.execute("SELECT key FROM molecules WHERE split='valid' ORDER BY key")]
    selected = [keys[i] for i in np.linspace(0, len(keys)-1, min(count,len(keys)), dtype=int)]
    panel = []
    for key in tqdm(selected, desc='Lock CASMI transfer panel'):
        rows = list(db.execute("SELECT * FROM spectra WHERE split='valid' AND key=? ORDER BY spectrum_id", (key,)))
        candidates, detail = lib.lookup([dict(precursor_mz=r['precursor'],adduct=r['adduct'],mode=r['mode']) for r in rows])
        panel.append(dict(key=key, query_ids=[r['spectrum_id'] for r in rows], candidates=candidates,
                          forward_query_ids=[r['spectrum_id'] for r in rows if supported_forward(r)],
                          instruments=sorted({str(r['instrument']) for r in rows}),
                          sources=sorted({str(r['source']) for r in rows}), **detail))
    write_json(output/'panel.json', panel)
    write_json(output/'manifest.json', dict(data=str(data.resolve()), library=str(Path(library).resolve()),
        data_audit_sha256=sha256(data/'audit.json'), candidate_audit_sha256=sha256(Path(library)/'audit.json'),
        panel_sha256=sha256(output/'panel.json'), population=len(keys), molecules=len(panel),
        bounded=len(panel)<len(keys), selection='evenly spaced canonical key order; no coverage/score selection',
        identity_policy=policy, split='valid', holdout_read=False,
        scope='Frozen downstream transfer diagnostic; no CASMI optimization or submission',
        exposure='SECS, CANOPUS, NIST and external pretraining overlap with CASMI not certified'))
    lib.close(); db.close()


def load_panel(directory):
    directory = Path(directory)
    m = json.loads((directory/'manifest.json').read_text())
    if sha256(directory/'panel.json') != m['panel_sha256']:
        raise ValueError('Panel changed')
    data, library = Path(m['data']), Path(m['library'])
    if sha256(data/'audit.json') != m['data_audit_sha256'] or sha256(library/'audit.json') != m['candidate_audit_sha256']:
        raise ValueError('Panel sources changed')
    audit = json.loads((data/'audit.json').read_text())
    if sha256(data/'index.sqlite') != audit['index_sha256']:
        raise ValueError('Spectrum index changed')
    lib = CandidateLibrary(library)
    lib.close()
    return m, json.loads((directory/'panel.json').read_text()), connect(data/'index.sqlite')


def query_rows(db, item):
    rows = list(db.execute("SELECT * FROM spectra WHERE split='valid' AND key=? ORDER BY spectrum_id", (item['key'],)))
    if [r['spectrum_id'] for r in rows] != item['query_ids']:
        raise ValueError('Query membership changed')
    return observations(rows)


def rank_scores(candidates, scores):
    if len(candidates) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid candidate scores')
    return sorted([dict(r, score=float(s)) for r,s in zip(candidates,scores)],
                  key=lambda r: (-r['score'],r['minimum_abs_ppm'],r['key']))[:25]


@lru_cache(maxsize=32768)
def source_fp(smiles):
    # Existing CANOPUS head learned original-SMILES Morgan targets. Do not
    # silently use the library's tautomer-canonical fingerprints instead.
    return np.unpackbits(np.frombuffer(fingerprint(smiles),np.uint8),bitorder='little').astype(np.float32)


def fingerprint_rank(candidates, predictions):
    if not candidates or not len(predictions):
        return []
    p = np.asarray(predictions, np.float32)
    if p.ndim != 2 or p.shape[1] != 4096 or not np.isfinite(p).all():
        raise ValueError('Nonfinite or malformed fingerprint predictions')
    p = (p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)).mean(0)
    p /= max(float(np.linalg.norm(p)),1e-12)
    scores = []
    for i in range(0,len(candidates),256):
        fp = np.stack([source_fp(r['smiles']) for r in candidates[i:i+256]])
        scores.extend((fp@p/np.maximum(np.linalg.norm(fp,axis=1),1e-12)).tolist())
    return rank_scores(candidates,scores)


def fingerprint_inputs(rows):
    checked_queries(rows)
    specs, valids, ids = [], [], []
    for r in rows:
        if r['peak_error'] is not None or r['precursor'] is None or not np.isfinite(r['precursor']) or r['precursor'] <= 0:
            continue
        peaks = np.frombuffer(r['peaks'],dtype='<f8').reshape(-1,2)
        if not len(peaks):
            continue
        peaks = peaks[np.sort(np.argsort(peaks[:,1])[-60:])]
        s = np.zeros((61,2),np.float32); v = np.zeros(61,bool)
        s[0] = [r['precursor'],1.1]; s[1:len(peaks)+1] = peaks
        s[1:len(peaks)+1,1] /= s[1:len(peaks)+1,1].max()
        v[:len(peaks)+1] = True
        specs.append(s); valids.append(v); ids.append(r['spectrum_id'])
    return specs, valids, ids


def safe_conformer(smiles):
    from ..unimol_conformers import conformer
    try:
        _, payload, status = conformer(smiles)
        return smiles, json.loads(payload), status
    except (ValueError, RuntimeError) as error:
        return smiles, None, type(error).__name__+': '+str(error)


class ForwardScorer:
    def __init__(self, model, device, output, workers, batch_size):
        self.model, self.device, self.output = model, device, output
        self.batch_size = batch_size
        # spawn avoids forking a CUDA/PyTorch runtime.
        import multiprocessing
        self.pool = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
        self.cache = {}
        self.failures = {}

    @torch.no_grad()
    def latents(self, candidates):
        from ..data import JointCollator, to_device
        from ..unimol_encoder import SYMBOLS
        new = sorted({r['smiles'] for r in candidates if r['smiles'] not in self.cache and r['smiles'] not in self.failures})
        prepared = []
        with (self.output/'conformers.jsonl').open('a') as log:
            for smi, payload, status in self.pool.map(safe_conformer,new,chunksize=1):
                log.write(json.dumps(dict(smiles=smi,status=status,payload=payload))+'\n')
                if payload is None:
                    self.failures[smi] = status
                    continue
                symbols = payload['symbols']
                if any(a not in SYMBOLS for a in symbols):
                    self.failures[smi] = 'unsupported element'; continue
                inputs = dict(tokens=np.asarray([SYMBOLS.index(a) for a in symbols],np.int64),
                              positions=np.asarray(payload['positions'],np.float32),valid=np.ones(len(symbols),bool))
                prepared.append(dict(id=smi, group_id=0, inputs={'molecule':inputs}))
        for offset in range(0,len(prepared),self.batch_size):
            rows = prepared[offset:offset+self.batch_size]
            batch = to_device(JointCollator(self.model.names)(rows),self.device)
            z = self.model.online['molecule'](batch['inputs']['molecule'],native_only=True).global_latent
            if not torch.isfinite(z).all():
                raise ValueError('Nonfinite molecular representation')
            for row, vector in zip(rows,z.cpu()):
                self.cache[row['id']] = vector
        return [i for i,r in enumerate(candidates) if r['smiles'] in self.cache]

    @torch.no_grad()
    def rank(self, candidates, rows):
        from ..records import condition_vector
        from ..generation import prediction_sqrt_max, target_spectrum
        checked_queries(rows)
        rows = [r for r in rows if supported_forward(r)]
        if not candidates or not rows:
            return [], dict(used_spectra=len(rows),failed_candidates=0)
        eligible = self.latents(candidates)
        scores = np.full(len(candidates),-1.,np.float64)
        spec = self.model.config['generation']['ms']
        for offset in range(0,len(eligible),self.batch_size):
            indices = eligible[offset:offset+self.batch_size]
            z = torch.stack([self.cache[candidates[i]['smiles']] for i in indices]).to(self.device)
            totals = np.zeros(len(indices),np.float64)
            for r in rows:
                peaks = np.frombuffer(r['peaks'],dtype='<f8').reshape(-1,2).copy()
                tensor = torch.as_tensor(peaks,device=self.device,dtype=torch.float32)
                target = target_spectrum('ms',dict(mz=tensor[None,:,0],intensity=tensor[None,:,1],
                    valid=torch.ones((1,len(peaks)),device=self.device,dtype=torch.bool)),{**spec,'normalization':'sqrt_max'}).flatten(1)
                merged = []
                for energy in energies(r['energy']):
                    c = condition_vector(dict(precursor_mz=r['precursor'], adduct=r['adduct'],ion_mode=r['mode'],
                         instrument_family=r['instrument'] or '', collision_energy='' if energy is None else f'{energy} eV'))
                    # Missing NCE/fragmentation stay missing; never invent HCD or NCE.
                    c = torch.as_tensor(c,device=self.device).expand(len(z),-1)
                    prediction = self.model.decoders['ms'](z,c)
                    merged.append(prediction_sqrt_max(prediction,spec).flatten(1).square())
                prediction = torch.stack(merged).mean(0).sqrt()
                totals += F.cosine_similarity(prediction,target.expand_as(prediction),dim=1).cpu().numpy()/len(rows)
            scores[indices] = totals
        return rank_scores(candidates,scores),dict(used_spectra=len(rows),failed_candidates=len(candidates)-len(eligible))


def summarize(ledger, name):
    n = len(ledger)
    covered = [r for r in ledger if r['answer_in_candidates']]
    def metrics(rows):
        return dict(molecules=len(rows),mrr25=sum(r[name]['rr25'] for r in rows)/len(rows) if rows else None,
                    top1=sum(r[name]['rank']==1 for r in rows)/len(rows) if rows else None,
                    top5=sum(r[name]['rank'] is not None and r[name]['rank']<=5 for r in rows)/len(rows) if rows else None,
                    top25=sum(r[name]['rank'] is not None for r in rows)/len(rows) if rows else None)
    return dict(all=metrics(ledger),answer_in_candidates=metrics(covered),
                candidate_coverage=len(covered)/n if n else None,
                forward_compatible=metrics([r for r in ledger if r['forward_query_ids']]),
                timstof_present=metrics([r for r in ledger if 'timsTOF' in r['instruments']]))


def result(ranking, truth):
    keys = [r['key'] for r in ranking]
    return dict(rank=keys.index(truth)+1 if truth in keys else None,
                rr25=reciprocal_rank(keys,truth),top25=ranking)


@torch.no_grad()
def evaluate(panel_dir, output, checkpoint, route, device='cuda', workers=8, batch_size=16,
             fingerprint_initialization='jepa'):
    from ..fingerprint import FingerprintModel
    from ..training import load_model
    identity_policy()
    if route not in ('fingerprint','spectrum') or min(workers,batch_size)<1:
        raise ValueError('Invalid route or sizes')
    output, checkpoint = Path(output), Path(checkpoint)
    output.mkdir(parents=True,exist_ok=False)
    manifest, panel, db = load_panel(panel_dir)
    checkpoint_sha = sha256(checkpoint)
    if checkpoint.name != 'checkpoint_best.pt':
        raise ValueError('Use a validation-selected downstream checkpoint')
    if route == 'fingerprint':
        payload = torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        if fingerprint_initialization not in ('jepa', 'official'):
            raise ValueError('Unknown fingerprint initialization')
        if payload['initialization']['kind'] != fingerprint_initialization or payload.get('bounded'):
            raise ValueError(f'Expected unbounded {fingerprint_initialization} fingerprint finetuning')
        model = FingerprintModel(payload['config']['encoder'])
        model.load_state_dict(payload['model'],strict=True)
        provenance = dict(initialization=payload['initialization'],fold=payload['fold'],best=payload['best'])
        model = model.to(device).eval()
        names = ('fingerprint_all','fingerprint_mh')
    else:
        model,payload = load_model(checkpoint,device)
        if model.generation_readout != 'molecule_native_v1' or payload['config']['experiment']['strategy'] != 'protected_ab_native_readout_to_nist_ms':
            raise ValueError('Expected A+B native molecular MS model')
        provenance = dict(experiment=payload['config']['experiment'],cursor=payload['cursor'])
        model.eval(); names = ('spectrum',)
    del payload
    binding = dict(route=route,manifest=manifest,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=checkpoint_sha,
        checkpoint_provenance=provenance,device=device,workers=workers,batch_size=batch_size,
        peak_protocol='audited exact-mz merged top256; fingerprint top60 linear; spectrum 1Da sqrt-max cosine',
        candidate_fingerprint='Morgan4096 radius2 on original candidate SMILES to match existing CANOPUS target; NOT canonical library fp',
        forward_policy='M+H positive only, precursor<=1000; observed eV only; missing NCE/fragmentation preserved; multiple eV predictions averaged in linear intensity',
        identity_features='RDKit2026.03.3; original downstream feature construction used RDKit2024; transfer difference recorded',
        model_selection='Existing source validation-best; no CASMI selection; fixed fold0 for fingerprint, no CASMI-based fold choice',
        started=time.time(),code_sha256={str(p):sha256(p) for p in [Path(__file__),Path('scripts/evaluate_casmi26_transfer.py')]})
    write_json(output/'run_config.json',binding)
    forward = ForwardScorer(model,device,output,workers,batch_size) if route=='spectrum' else None
    ledger = []
    try:
        with (output/'queries.jsonl').open('x') as log:
            for item in tqdm(panel,desc=f'CASMI {fingerprint_initialization if route=="fingerprint" else "jepa"} {route}'):
                rows = query_rows(db,item)
                candidates = item['candidates']
                row = {k:v for k,v in item.items() if k!='candidates'}
                row['answer_in_candidates'] = item['key'] in {r['key'] for r in candidates}
                if route=='fingerprint':
                    specs,valids,ids = fingerprint_inputs(rows)
                    predictions = []
                    for i in range(0,len(specs),batch_size):
                        p = model(torch.as_tensor(np.stack(specs[i:i+batch_size]),device=device),
                                  torch.as_tensor(np.stack(valids[i:i+batch_size]),device=device))
                        predictions.extend(p.cpu().numpy())
                    row['fingerprint_all'] = result(fingerprint_rank(candidates,predictions),item['key'])
                    common = [p for p,k in zip(predictions,ids) if k in item['forward_query_ids']]
                    row['fingerprint_mh'] = result(fingerprint_rank(candidates,common),item['key'])
                    row['used_spectra'] = len(predictions)
                else:
                    ranked, detail = forward.rank(candidates,rows)
                    row['spectrum'] = result(ranked,item['key']); row.update(detail)
                log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush(); ledger.append(row)
                write_json(output/'progress.json',dict(completed=len(ledger),total=len(panel),elapsed=time.time()-binding['started']))
    finally:
        if forward:
            forward.pool.shutdown()
        db.close()
    if sha256(checkpoint)!=checkpoint_sha:
        raise ValueError('Source checkpoint changed during inference')
    report = dict(status='complete',route=route,checkpoint_sha256=checkpoint_sha,manifest=manifest,
                  metrics={name:summarize(ledger,name) for name in names},elapsed_seconds=time.time()-binding['started'])
    write_json(output/'report.json',report)
    return report
