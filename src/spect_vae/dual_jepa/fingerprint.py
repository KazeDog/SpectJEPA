"""DreaMS-inspired native-token fingerprint prediction and formula retrieval.

Standalone downstream task. Neither structures nor fingerprints enter the MS
encoder. Paper Eq.9 (ReLU) is explicit; pinned upstream code omits that ReLU.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .dreams_encoder import DreaMSPretrainedEncoder, _DreaMSCore


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


class FingerprintHead(nn.Module):
    def __init__(self,width=1024,bits=4096):
        super().__init__()
        self.phi=nn.Linear(width,width,bias=False)
        self.rho=nn.Linear(width,bits,bias=False)

    def forward(self,tokens):
        # Fixed precursor+peak slots, as upstream DeepSets. Padding convention is
        # part of the frozen input protocol and identical in both comparisons.
        return self.rho(F.relu(self.phi(tokens)).sum(1))


class FingerprintModel(nn.Module):
    def __init__(self,settings):
        super().__init__()
        self.settings=dict(settings)
        self.core=_DreaMSCore(settings,1000.)
        self.head=FingerprintHead(settings['width'])

    def forward(self,spec,valid):
        return self.head(self.core(spec,valid))

    def initialize(self,path,kind,expected_sha):
        if digest(path)!=expected_sha:raise ValueError('Initialization SHA differs')
        if kind=='official':
            adapter=DreaMSPretrainedEncoder({'mz_scale':1000.},512,self.settings)
            result=adapter.load_official(path,expected_sha)
            self.core.load_state_dict(adapter.core.state_dict(),strict=True)
            return dict(kind=kind,source_sha256=expected_sha,source=result,pretraining_updates=None)
        if kind!='jepa':raise ValueError(kind)
        payload=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if payload['config']['training'].get('encoder_schedule',{}).get('kind')!='protected_dual_task_v1':
            raise ValueError('Requires the bound protected A+B pretraining source')
        from .model import encoder_settings
        if encoder_settings(payload['config']['model'],'ms')!=self.settings:
            raise ValueError('JEPA MS encoder settings differ')
        prefix='online.ms.core.'
        state={k[len(prefix):]:v for k,v in payload['model'].items() if k.startswith(prefix)}
        if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite source')
        self.core.load_state_dict(state,strict=True)
        return dict(kind=kind,source_sha256=expected_sha,pretraining_updates=int(payload['model']['updates']),
                    pretraining_data_sha256=payload['data_sha256'],source_initialization=payload['initialization'],
                    adapters_cross_and_molecule_loaded=False)


class CANOPUSFingerprintDataset(torch.utils.data.Dataset):
    def __init__(self,root,fold,split):
        self.root=Path(root)
        if fold not in (0,1,2) or split not in ('train','val','test'):raise ValueError('Invalid fold/split')
        self.queries=pd.read_parquet(self.root/'queries.parquet')
        self.indices=np.flatnonzero(self.queries[f'fold{fold}'].eq(split).to_numpy())
        if not len(self.indices):raise ValueError('Empty partition')
        self.spec=np.load(self.root/'spectra.npy',mmap_mode='r')
        self.valid=np.load(self.root/'valid.npy',mmap_mode='r')
        self.targets=np.load(self.root/'targets_packed.npy',mmap_mode='r')

    def __len__(self):return len(self.indices)

    def __getitem__(self,i):
        j=int(self.indices[i])
        return dict(spec=torch.from_numpy(self.spec[j].copy()),valid=torch.from_numpy(self.valid[j].copy()),
                    target=torch.from_numpy(np.unpackbits(self.targets[j],bitorder='little').astype(np.float32)),index=j)


class FormulaCandidates:
    def __init__(self,root,device='cpu'):
        self.root=Path(root);self.device=device
        self.fps=np.load(self.root/'candidate_fps.npy',mmap_mode='r')
        self.keys=np.load(self.root/'candidate_keys.npy',mmap_mode='r')
        self.offsets=pd.read_parquet(self.root/'formula_index.parquet').set_index('formula').to_dict('index')

    def retrieve(self,prediction,formula,key):
        ix=self.offsets[formula];start=int(ix['offset']);n=int(ix['count'])
        pred=F.normalize(torch.as_tensor(prediction,device=self.device,dtype=torch.float32).reshape(1,-1),dim=1)[0]
        scores=[]
        for offset in range(start,start+n,4096):
            raw=np.unpackbits(self.fps[offset:min(offset+4096,start+n)],axis=1,bitorder='little')
            fp=torch.as_tensor(raw,device=self.device,dtype=torch.float32)
            score=(fp@pred)/fp.norm(dim=1).clamp_min(1e-8)
            scores.append(score.cpu().numpy())
        scores=np.concatenate(scores)
        if not np.isfinite(scores).all():raise ValueError('Nonfinite retrieval scores')
        # Explicit reproducible tie policy, retaining every candidate record.
        order=np.argsort(-scores,kind='stable')
        match=self.keys[start:start+n][order]==key.encode()
        positives=np.flatnonzero(match)
        rank=int(positives[0]+1) if len(positives) else None
        return dict(rank=rank,candidates=n,positive_candidates=int(match.sum()),
                    top_candidate_indices=(start+order[:10]).tolist(),top_scores=scores[order[:10]].astype(float).tolist())


@torch.no_grad()
def evaluate(model,dataset,batch_size,device,retrieval=True):
    model.eval();predictions=[];loss_sum=0.;count=0
    loader=torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    for batch in loader:
        pred=model(batch['spec'].to(device),batch['valid'].to(device))
        targets=batch['target'].to(device)
        losses=1-F.cosine_similarity(pred,targets,dim=1)
        if not torch.isfinite(losses).all():raise ValueError('Nonfinite evaluation')
        loss_sum+=float(losses.sum());count+=len(losses)
        predictions.extend(zip(batch['index'].tolist(),pred.cpu().numpy()))
    result=dict(records=count,loss=loss_sum/count,fingerprint_cosine=1-loss_sum/count)
    ledger=[]
    if retrieval:
        candidates=FormulaCandidates(dataset.root,device)
        for index,pred in predictions:
            row=dataset.queries.iloc[index]
            found=candidates.retrieve(pred,row.formula,row.inchikey14)
            ledger.append(dict(record_id=row.record_id,inchikey14=row.inchikey14,formula=row.formula,**found))
        result.update(topk={str(k):sum(x['rank'] is not None and x['rank']<=k for x in ledger)/count for k in [1,5,10,20,25,50,100,200]},
                      mrr=sum(1/x['rank'] if x['rank'] else 0 for x in ledger)/count,
                      mrr25=sum(1/x['rank'] if x['rank'] is not None and x['rank']<=25 else 0 for x in ledger)/count,
                      positive_coverage=sum(x['rank'] is not None for x in ledger)/count,
                      missing_positive=sum(x['rank'] is None for x in ledger),
                      aggregation='per spectrum; all queries retained; no positive injection',
                      tie_policy='descending cosine, ascending candidate_index')
    return result,ledger
