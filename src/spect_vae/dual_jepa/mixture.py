"""Immutable multi-source manifest, source-balanced batches, and resumable sampling."""
import bisect
from collections import Counter
import json
import sqlite3
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from .data import JointDataset, expanded, sha256


def build_mixture(config, output):
    cfg = config['data']
    if cfg['purpose'] != 'pretrain':
        raise ValueError('Shared mixture is a strict pretraining protocol')
    root = expanded(cfg['clean_root'])
    current = json.loads((root/'CURRENT.json').read_text())
    revision = root/current['active_data_revision']
    protected = set()
    protected_hashes = {}
    audit = revision/'provenance/exclusion_v4'
    for path in sorted(audit.glob('*_protected_rows.parquet')):
        table = pq.read_table(path)
        protected_hashes[str(path)] = sha256(path)
        field = 'audit_key' if 'audit_key' in table.column_names else 'inchikey14'
        protected.update(str(k) for k in table[field].to_pylist() if k)
    overlay = current.get('canopus_pretraining_override', {})
    if overlay:
        alias_path = root/overlay['additional_protected_keys']
        protected_hashes[str(alias_path)] = sha256(alias_path)
        table = pq.read_table(alias_path)
        field = 'inchikey14' if 'inchikey14' in table.column_names else 'audit_key'
        protected.update(table[field].to_pylist())
    if not protected:
        raise ValueError('No protected identity union found')
    members, splits, counts = [], {}, {}
    for item in cfg['members']:
        path = expanded(item['index'])
        prov = json.loads((path/'provenance.json').read_text())
        if prov['purpose'] != 'pretrain' or prov.get('limit_per_split', 0):
            raise ValueError(f'Expected full audited pretraining index: {path}')
        if sha256(path/'index.sqlite') != prov['index_sha256']:
            raise ValueError(f'Changed source index: {path}')
        if prov.get('family') == 'canopus' and overlay and str(root/overlay['train']) not in prov['sources']:
            raise ValueError('CANOPUS source omits required safety override')
        if prov['format']=='raw_records_v1' and item['modalities'] != prov['modalities']:
            raise ValueError(f'Native source preprocessing differs: {item["name"]}')
        if item.get('ir_axis') and prov.get('family')=='qm9s':
            physical = prov['config']['quantum_spectra']['ir']
            if item['ir_axis']['range'] != physical['axis'] or item['ir_axis']['points'] != physical['shape'][0]:
                raise ValueError('QM9S declared source axis differs from materialized grid')
        table = 'records' if prov['format']=='raw_records_v1' else 'molecules'
        conn = sqlite3.connect(f'file:{path / "index.sqlite"}?mode=ro', uri=True)
        member_counts = {}
        for key, split in conn.execute(f'SELECT group_key,split FROM {table}'):
            if split not in {'train','val'} or key in protected:
                raise ValueError(f'Protected/evaluation molecule in pretraining: {item["name"]}/{key}')
            if key in splits and splits[key] != split:
                raise ValueError(f'Cross-source train/monitor conflict: {key}')
            splits[key] = split
            member_counts[split] = member_counts.get(split,0)+1
        conn.close()
        counts[item['name']] = member_counts
        members.append({**item, 'provenance_sha256':sha256(path/'provenance.json'),
                        'index_sha256':prov['index_sha256'], 'counts':member_counts})
    if len(set(m['name'] for m in members)) != len(members) or any(m['weight']<=0 for m in members):
        raise ValueError('Source names must be unique and weights positive')
    axis = cfg.get('ir_alignment')
    if not axis:
        raise ValueError('A declared physical IR alignment is required')
    from .spectral_axis import validate_alignment
    validate_alignment(axis)
    evidence = expanded(axis['evidence'])
    references = json.loads(evidence.read_text())
    for filename, reference in references['sources'].items():
        if sha256(evidence.parent/filename) != reference['sha256']:
            raise ValueError('IR coordinate reference changed')
    metadata = json.loads((evidence.parent/'meta_data_dict.json').read_text())['ir_spectra']
    for item in members:
        if item['name']=='secs':
            spec=item['modalities']['ir']['input']
            native=metadata['dimensions'][spec['crop_start']:spec['crop_end']]
            if item['ir_axis']['range'] != [native[0],native[-1]] or item['ir_axis']['points'] != len(native):
                raise ValueError('SECS crop does not match declared physical axis')
    output = expanded(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {'format':'dual_jepa_mixture_v1','purpose':'pretrain','members':members,
              'counts':counts,'unique_molecules':len(splits),'protected_keys':len(protected),
              'protected_sources_sha256':protected_hashes,
              'protected_overlap':0,'cross_source_split_conflicts':0,
              'current_sha256':sha256(root/'CURRENT.json'),'ir_alignment':axis,
              'model_modalities':config['model']['modalities'],
              'axis_reference_sha256':sha256(evidence), 'axis_reference_commit':references['commit'],
              'sampling':'one source per global batch; weighted draws; shuffled source cycles without within-batch replacement',
              'pairing':'original observation only; never cross-source joins'}
    (output/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['counts','unique_molecules','protected_keys','protected_overlap']}))
    return report


class MixedDataset(Dataset):
    def __init__(self, index, split, modalities):
        self.root = expanded(index)
        self.provenance = json.loads((self.root/'provenance.json').read_text())
        self.members = self.provenance['members']
        for name, spec in modalities.items():
            if self.provenance['model_modalities'].get(name) != spec:
                raise ValueError(f'Shared model modality spec differs: {name}')
        self.datasets, self.offsets = [], [0]
        for item in self.members:
            path = expanded(item['index'])
            if sha256(path/'provenance.json') != item['provenance_sha256']:
                raise ValueError(f'Mixture member provenance changed: {item["name"]}')
            prov = json.loads((path/'provenance.json').read_text())
            # Loading has its own source-native preprocessing. Encoders use the shared model spec.
            source_specs = item['modalities']
            dataset = JointDataset(path, split, {n:v for n,v in source_specs.items() if n in modalities})
            self.datasets.append(dataset)
            self.offsets.append(self.offsets[-1]+len(dataset))
        self.names = [m['name'] for m in self.members]
        self.weights = np.array([m['weight'] for m in self.members], dtype=float)
        self.weights /= self.weights.sum()
        self.modalities = modalities
        from .spectral_axis import validate_alignment
        validate_alignment(self.provenance['ir_alignment'])

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        source = bisect.bisect_right(self.offsets,index)-1
        if source<0 or source>=len(self.datasets):
            raise IndexError(index)
        row = self.datasets[source][index-self.offsets[source]]
        row['id'] = self.names[source]+':'+row['id']
        row['source'] = self.names[source]
        if 'ir' in row['inputs']:
            from .spectral_axis import align_ir
            row['inputs']['ir']['values'] = align_ir(row['inputs']['ir']['values'],
                self.members[source]['ir_axis'], self.provenance['ir_alignment'])
        return row


class MixtureBatches:
    """Reproducible global schedule. Rank slices are disjoint; resume replays offset.

    Epoch is a configured number of updates, not a full pass over each source.
    Source tails shorter than a global batch are dropped on each shuffle cycle.
    """
    def __init__(self, sizes, weights, batch_size, rank, world, seed, epoch,
                 offset=0, steps=1000):
        self.sizes, self.weights = list(sizes), list(weights)
        self.batch_size, self.rank, self.world = batch_size, rank, world
        self.seed, self.epoch, self.offset, self.steps = seed, epoch, offset, steps
        if not 0<=rank<world or steps<=0 or not 0<=offset<=steps:
            raise ValueError('Invalid distributed sampler cursor')
        if any(n<batch_size*world for n in sizes):
            raise ValueError('Every source needs one disjoint global batch')
        if len(weights)!=len(sizes) or any(w<=0 for w in weights):
            raise ValueError('Positive sampling weight required for every source')

    def __len__(self):
        return self.steps-self.offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed+self.epoch*1000003)
        choices = torch.multinomial(torch.tensor(self.weights,dtype=torch.double),self.steps,
                                    replacement=True,generator=generator).tolist()
        positions=[0]*len(self.sizes);cycles=[0]*len(self.sizes);orders={}
        starts=np.cumsum([0]+self.sizes[:-1]).tolist()
        width=self.batch_size*self.world
        for step,source in enumerate(choices):
            if source not in orders or positions[source]+width>self.sizes[source]:
                seed=self.seed+self.epoch*1000003+source*1000033+cycles[source]*1000037+17
                orders[source]=torch.randperm(self.sizes[source],generator=torch.Generator().manual_seed(seed))
                positions[source]=0;cycles[source]+=1
            pos=positions[source]+self.rank*self.batch_size
            batch=(orders[source][pos:pos+self.batch_size]+starts[source]).tolist()
            positions[source]+=width
            if step>=self.offset:
                yield batch


class FullEpochBatches:
    """One visit per indexed record, with disjoint ranks and no dropped tails.

    Shuffle records inside each source, then shuffle the global batch schedule.
    Full batches retain a single source; source remainders are packed together.
    Rebalance an undersized final batch so every rank has a real record. Local
    tail sizes may differ, but never exceed batch_size. No padding or replacement.
    All random draws use private generators; the cursor counts attempted batches.
    """
    version = "full_pass_v1"

    def __init__(self, sizes, batch_size, rank, world, seed, epoch, offset=0):
        if (not sizes or any(type(n) is not int or n < 0 for n in sizes)
                or type(batch_size) is not int or batch_size < 1
                or world < 1 or not 0 <= rank < world or epoch < 0):
            raise ValueError("Invalid full-pass sampler configuration")
        if sum(sizes) < world:
            raise ValueError("Full-pass training needs at least one real record per rank")
        self.sizes, self.rank, self.world = list(sizes), rank, world
        self.starts = np.cumsum([0] + self.sizes).tolist()
        width = batch_size * world
        generator = torch.Generator().manual_seed(seed + epoch * 1000003)
        batches, remainder = [], []
        for source, size in enumerate(sizes):
            order = (torch.randperm(size, generator=generator) + self.starts[source]).tolist()
            complete = size // width * width
            batches.extend(order[start:start + width] for start in range(0, complete, width))
            remainder.extend(order[complete:])
        if remainder:
            order = torch.randperm(len(remainder), generator=generator).tolist()
            remainder = [remainder[i] for i in order]
            batches.extend(remainder[start:start + width] for start in range(0, len(remainder), width))
        if len(batches[-1]) < world:
            needed = world - len(batches[-1])
            if len(batches) < 2 or len(batches[-2]) - needed < world:
                raise ValueError("Increase per-rank batch_size to retain tails without padding or empty ranks")
            batches[-1].extend(batches[-2][-needed:])
            del batches[-2][-needed:]
        schedule = torch.randperm(len(batches), generator=generator).tolist()
        self.batches = [batches[i] for i in schedule]
        if type(offset) is not int or not 0 <= offset <= len(self.batches):
            raise ValueError("Invalid full-pass sampler cursor")
        self.offset = offset

    def __len__(self):
        return len(self.batches) - self.offset

    def __iter__(self):
        for batch in self.batches[self.offset:]:
            yield batch[self.rank::self.world]

    def source_counts(self, step):
        """Global source exposures for a zero-based batch; independent of rank."""
        return Counter(bisect.bisect_right(self.starts, i) - 1 for i in self.batches[step])
