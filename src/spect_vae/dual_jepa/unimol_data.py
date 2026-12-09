"""Raw NIST records plus cached structure-only Uni-Mol coordinates."""
from collections import OrderedDict
import json
import sqlite3
import numpy as np
from torch.utils.data import Dataset
from .data import expanded,sha256
from .records import RecordDataset
from .unimol_encoder import SYMBOLS


class UniMolRecordDataset(Dataset):
    def __init__(self,index,split,modalities):
        self.root=expanded(index);self.modalities=modalities
        self.provenance=json.loads((self.root/'provenance.json').read_text())
        if split not in self.provenance['allowed_splits']:raise ValueError('Split is not in this conformer index')
        source=expanded(self.provenance['source_index'])
        for path,key in [(source/'provenance.json','source_provenance_sha256'),(source/'index.sqlite','source_index_sha256'),
                         (self.root/'conformers.sqlite','conformers_sha256')]:
            if sha256(path)!=self.provenance[key]:raise ValueError('Uni-Mol source/cache hash mismatch')
        if 'molecule' in modalities and modalities['molecule']!=self.provenance['modalities']['molecule']:raise ValueError('Uni-Mol input specification mismatch')
        self.base=RecordDataset(source,split,{n:s for n,s in modalities.items() if n!='molecule'})
        self.rows=self.base.rows;self.connection=None;self.cache=OrderedDict()

    def __len__(self):return len(self.base)

    def __getitem__(self,index):
        row=self.base[index];smiles=self.rows[index][1]
        if 'molecule' not in self.modalities:return row
        if self.connection is None:self.connection=sqlite3.connect(f'file:{self.root}/conformers.sqlite?mode=ro',uri=True)
        if smiles not in self.cache:
            result=self.connection.execute('SELECT payload FROM conformers WHERE smiles=?',(smiles,)).fetchone()
            if result is None:raise ValueError('Missing conformer; no silently dropped records')
            raw=json.loads(result[0]);tokens=np.asarray([SYMBOLS.index(a) if a in SYMBOLS else 1 for a in raw['symbols']],np.int64)
            positions=np.asarray(raw['positions'],np.float32)
            if not len(tokens) or positions.shape!=(len(tokens),3) or not np.isfinite(positions).all():raise ValueError('Invalid conformer')
            self.cache[smiles]=dict(tokens=tokens,positions=positions,valid=np.ones(len(tokens),bool))
            while len(self.cache)>512:self.cache.popitem(last=False)
        self.cache.move_to_end(smiles);row['inputs']['molecule']=self.cache[smiles]
        return row
