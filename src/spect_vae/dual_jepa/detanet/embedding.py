"""DetaNet author electronic/nuclear embedding, with a registered device-safe buffer.

Adapted from WeiHuQLU/DetaNet, commit 4f92e643ab64651b91c4a1392cf389ddfd0d89f0,
detanet_model/modules/embedding.py. Copyright (c) 2024 Wei Hu, MIT License.
See LICENSE in this directory. The original table/initialization are retained
unless the explicit SECS iodine extension is selected.
"""
from torch import nn,device,tensor,float32,zeros
from ..detanet_encoder import Swish
def get_elec_feature(max_atomic_number,device,extension=None):
    '''
    Electronic feature of the first 4 periodic elements.
     The number of single and paired electrons in an orbital.
     Also indicates the filled and half-filled state of the orbitals.
      '''
    elec_feature = tensor(
        # P:Pair electron
        # S:Single electron
        #|  1s |  2s |  2p |  3s |  3p |  4s |  3d |  4p |
        # P  S  P  S  P  S  P  S  P  S  P  S  P  S  P  S
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 0 None
         [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 1 H
         [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 2 He
         [2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 3 Li
         [2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 4 Be
         [2, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 5 B
         [2, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 6 C
         [2, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 7 N
         [2, 0, 2, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 8 O
         [2, 0, 2, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 9 F
         [2, 0, 2, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 10 Ne
         [2, 0, 2, 0, 6, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 11 Na
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, ],  # 12 Me
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, ],  # 13 Al
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, ],  # 14 Si
         [2, 0, 2, 0, 6, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0, ],  # 15 P
         [2, 0, 2, 0, 6, 0, 2, 0, 2, 2, 0, 0, 0, 0, 0, 0, ],  # 16 S
         [2, 0, 2, 0, 6, 0, 2, 0, 4, 1, 0, 0, 0, 0, 0, 0, ],  # 17 Cl
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 0, 0, 0, 0, 0, ],  # 18 Ar
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1, 0, 0, 0, 0, ],  # 19 K
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 0, 0, 0, ],  # 20 Ca
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 1, 0, 0, ],  # 21 Sc
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 2, 0, 0, ],  # 22 Ti
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 3, 0, 0, ],  # 23 V
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1, 0, 5, 0, 0, ],  # 24 Cr
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 0, 5, 0, 0, ],  # 25 Mn
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 2, 4, 0, 0, ],  # 26 Fe
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 4, 3, 0, 0, ],  # 27 Co
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0, 6, 2, 0, 0, ],  # 28 Ni
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 0, 1,10, 0, 0, 0, ],  # 29 Cu
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 0, ],  # 30 Zn
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 1, ],  # 31 Ga
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 2, ],  # 32 Ge
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 0, 3, ],  # 33 As
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 2, 2, ],  # 34 Se
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 4, 1, ],  # 35 Br
         [2, 0, 2, 0, 6, 0, 2, 0, 6, 0, 2, 0,10, 0, 6, 0, ],  # 36 Kr
         ], dtype=float32)
    if extension == 'iodine_53_v1':
        if max_atomic_number != 53:
            raise ValueError('The SECS iodine extension requires max_atomic_number=53')
        # Preserve every author entry for Z<=36. Add explicit 5s,4d,5p
        # paired/single columns for I: [Kr] 4d10 5s2 5p5. Intermediate
        # elements 37..52 are not supported and are rejected in forward.
        expanded = zeros((54,22),dtype=float32)
        expanded[:37,:16] = elec_feature
        expanded[53,:16] = elec_feature[36]
        expanded[53,16:] = tensor([2,0,10,0,4,1],dtype=float32)
        elec_feature = expanded
    elif extension is not None or not 1 <= max_atomic_number <= 36:
        raise ValueError('Author elements 1..36, or explicit iodine_53_v1, are required')
    elec=elec_feature[0:max_atomic_number+1]
    return (elec/elec.max()).to(device)

class Embedding(nn.Module):
    def __init__(self,num_features,act,max_atomic_number=9,device=device('cuda'),extension=None):
        super(Embedding,self).__init__()
        self.extension = extension
        self.register_buffer('elec', get_elec_feature(max_atomic_number=max_atomic_number,device=device,
                                                     extension=extension))
        if act != 'swish':
            raise ValueError('DetaNet adapter uses the author default learnable swish')
        self.act=Swish(num_features)
        self.elec_emb = nn.Linear(self.elec.shape[1], num_features, bias=False)
        self.nuclare_emb = nn.Embedding(max_atomic_number+1, num_features)
        self.ls = nn.Linear(num_features, num_features)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.ls.weight)
        self.ls.bias.data.fill_(0)
        self.nuclare_emb.reset_parameters()
        nn.init.xavier_uniform_(self.elec_emb.weight)

    def forward(self,z):
        '''
        The initial invariant feature of an atom consists of a mixture of nuclear one-hot and electronic features
        S0=ls(ln(O(z))+lq(Q(z)))
        '''
        if self.extension == 'iodine_53_v1' and ((z > 36) & (z != 53)).any():
            raise ValueError('SECS extension supports iodine 53 only above atomic number 36')
        return self.act(self.ls(self.nuclare_emb(z)+self.elec_emb(self.elec[z,:])))
