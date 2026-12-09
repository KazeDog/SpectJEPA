"""Trainable Uni-Mol v1 no-H encoder using pinned official torch modules (MIT).

Construction/resume never downloads or loads external weights. Downstream
initialization explicitly loads and hashes the approved official checkpoint.
"""
from types import SimpleNamespace
import torch
from torch import nn
from .unimol_vendor.transformers import TransformerEncoderWithPair
from .unimol_vendor.gaussian import GaussianLayer, NonLinearHead
from .global_adapter import adapter_policy, global_adapter

SYMBOLS = ('[CLS]','[UNK]','[PAD]','[SEP]','C','N','O','S','H','Cl','F','Br','I','Si',
           'P','B','Na','K','Al','Ca','Sn','As','Hg','Fe','Zn','Cr','Se','Gd','Au','Li','[MASK]')


class UniMolEncoder(nn.Module):
    def __init__(self, latent, settings):
        super().__init__()
        width=settings['width'];heads=settings['heads']
        if latent!=width:raise ValueError('Uni-Mol native CLS requires latent=width')
        self.config=SimpleNamespace(d_model=width)
        self.embed_tokens=nn.Embedding(len(SYMBOLS),width,padding_idx=2)
        self.encoder=TransformerEncoderWithPair(encoder_layers=settings['layers'],embed_dim=width,
            ffn_embed_dim=settings['ffn_dim'],attention_heads=heads,emb_dropout=settings['dropout'],
            dropout=settings['dropout'],attention_dropout=settings['dropout'],activation_dropout=0.,
            max_seq_len=512,activation_fn='gelu',no_final_head_layer_norm=True)
        self.gbf=GaussianLayer(128,len(SYMBOLS)**2)
        self.gbf_proj=NonLinearHead(128,heads,'gelu')
        self.adapter_policy = adapter_policy(settings)
        if self.adapter_policy == 'mlp_v1':
            self.global_adapter = global_adapter(width, latent)

    def prepared(self,data,local_mask=None):
        valid=data['valid'];tokens=data['tokens'].long();coordinates=data['positions'].float()
        if tokens.shape!=valid.shape or coordinates.shape!=(*valid.shape,3):raise ValueError('Invalid Uni-Mol inputs')
        if not valid.any(1).all() or tokens[valid].min()<0 or tokens[valid].max()>=len(SYMBOLS):raise ValueError('Invalid atom tokens')
        mask=torch.zeros_like(valid) if local_mask is None else local_mask & valid
        visible=valid & ~mask
        # Hidden coordinates cannot affect the center or visible distances.
        center=coordinates.masked_fill(~visible[...,None],0).sum(1,keepdim=True)/visible.sum(1)[:,None,None].clamp_min(1)
        xyz=(coordinates-center).masked_fill(~visible[...,None],0)
        batch,n=valid.shape;lengths=valid.sum(1)
        seq=torch.full((batch,n+2),2,dtype=torch.long,device=tokens.device);seq[:,0]=0
        seq[:,1:n+1]=tokens.masked_fill(mask,30).masked_fill(~valid,2)
        seq[torch.arange(batch,device=tokens.device),lengths+1]=3
        coords=torch.nn.functional.pad(xyz,(0,0,1,1))
        # Match the official double-precision distance_matrix then FP32 cast.
        distances=(coords[:,:,None].double()-coords[:,None,:].double()).square().sum(-1).sqrt().float()
        masked=torch.nn.functional.pad(mask,(1,1))
        distances=distances.masked_fill(masked[:,:,None]|masked[:,None,:],0)
        edges=seq[:,:,None]*len(SYMBOLS)+seq[:,None,:]
        return seq,coords,distances,edges

    def forward(self,data,local_mask=None,perturb=None,*,native_only=False):
        from .model import Encoding
        seq,_,distances,edges=self.prepared(data,local_mask)
        x=self.embed_tokens(seq)
        if perturb is not None:
            if local_mask is not None or perturb.shape!=(*data['valid'].shape,x.shape[-1]):raise ValueError('Invalid FLAG atom perturbation')
            x=x+torch.nn.functional.pad(perturb*data['valid'][...,None],(0,0,1,1))
        bias=self.gbf_proj(self.gbf(distances,edges)).permute(0,3,1,2).contiguous()
        bias=bias.view(-1,seq.shape[1],seq.shape[1])
        padding=seq.eq(2)
        encoded=self.encoder(x,padding_mask=padding if padding.any() else None,attn_mask=bias)[0]
        native = encoded[:, 0]
        global_ = self.global_adapter(native) if self.adapter_policy == 'mlp_v1' and not native_only else native
        return Encoding(encoded[:,1:-1],data['valid'],global_, native)

    def load_official(self,path,expected_sha256):
        from .data import sha256,expanded
        path=expanded(path)
        if not expected_sha256 or sha256(path)!=expected_sha256:raise ValueError('Uni-Mol weight SHA256 mismatch')
        source=torch.load(path,map_location='cpu',weights_only=False)['model']
        # Pair-output normalization is an unused pretraining head; official
        # unimol_tools molecule_architecture disables it for representations.
        pair_head={'encoder.final_head_layer_norm.weight','encoder.final_head_layer_norm.bias'}
        kept={k:v for k,v in source.items() if k.startswith(('embed_tokens.','encoder.','gbf.','gbf_proj.')) and k not in pair_head}
        unused=[k for k in source if k not in kept]
        if any(k not in pair_head and not k.startswith(('lm_head.','pair2coord_proj.','dist_head.')) for k in unused):raise ValueError('Unexpected external checkpoint keys')
        expected = {k for k in self.state_dict() if not k.startswith('global_adapter.')}
        if set(kept) != expected:
            raise ValueError('Missing or unexpected Uni-Mol backbone keys')
        missing, unexpected = self.load_state_dict(kept, strict=False)
        if unexpected or any(not k.startswith('global_adapter.') for k in missing):
            raise ValueError('Invalid Uni-Mol initialization')
        return dict(path=str(path),sha256=expected_sha256,loaded_tensors=len(kept),unused_pretraining_heads=unused,
                    parameters=sum(p.numel() for p in self.parameters()),trainable=True,
                    global_adapter=self.adapter_policy, random_adapter_tensors=missing)
