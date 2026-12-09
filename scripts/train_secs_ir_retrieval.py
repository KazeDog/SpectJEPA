"""SECS-protocol IR-only retrieval, full negatives, validation selection and test."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from spect_vae.dual_jepa.ir_retrieval import (Collator, IRDataset, RetrievalModel, checked,
    load_config, retrieval_metrics, symmetric_loss)
from spect_vae.dual_jepa.data import sha256


def atomic_json(path, obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)


def save(path, obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def restore(value):
    random.setstate(value['python']); np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'].cpu()); torch.cuda.set_rng_state(value['cuda'].cpu())


def state_hash(state):
    h=hashlib.sha256()
    for k,v in state.items(): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def move(inputs,device): return {k:v.to(device,non_blocking=True) for k,v in inputs.items()}


@torch.no_grad()
def evaluate(model,dataset,collate,cfg,device,rank,world):
    # DDP broadcasts BN buffers on the first validation forward in the reference.
    if world>1:
        for buffer in model.buffers():
            contiguous=buffer.contiguous()
            dist.broadcast(contiguous,0)
            if contiguous.data_ptr()!=buffer.data_ptr():buffer.copy_(contiguous)
    model.eval(); mol=[]; ir=[]; ids=[]
    subset=Subset(dataset,range(rank,len(dataset),world))
    loader=DataLoader(subset,batch_size=cfg['batch_per_rank'],shuffle=False,collate_fn=collate,
        num_workers=cfg['workers'],pin_memory=True,generator=torch.Generator().manual_seed(0))
    for inputs,values,indices in tqdm(loader,desc=f'{dataset.split} encode',disable=rank!=0):
        eval_precision=cfg['test_precision'] if dataset.split=='test' else cfg['validation_precision']
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=eval_precision=='bf16'):
            m,s=model(move(inputs,device),values.to(device,non_blocking=True))
        mol.append(m.cpu());ir.append(s.cpu());ids.append(indices)
    local=(torch.cat(ids).numpy(),torch.cat(mol).numpy(),torch.cat(ir).numpy())
    gathered=[None]*world
    if world>1: dist.all_gather_object(gathered,local)
    else: gathered=[local]
    result=None; ranks=None
    if rank==0:
        indices=np.concatenate([x[0] for x in gathered]);order=np.argsort(indices)
        assert np.array_equal(indices[order],np.arange(len(dataset)))
        m=torch.from_numpy(np.concatenate([x[1] for x in gathered])[order])
        s=torch.from_numpy(np.concatenate([x[2] for x in gathered])[order])
        if not torch.isfinite(m).all() or not torch.isfinite(s).all(): raise ValueError('Nonfinite evaluation embedding')
        losses=[]; weights=[]
        for start in range(0,len(m),cfg['global_batch']):
            stop=min(start+cfg['global_batch'],len(m))
            losses.append(float(symmetric_loss(m[start:stop].to(device),s[start:stop].to(device),cfg['temperature'])))
            weights.append(stop-start)
        result,ranks=retrieval_metrics(m,s,dataset.frame,device)
        result['loss']=float(np.average(losses,weights=weights))
    objects=[result]
    if world>1: dist.broadcast_object_list(objects,src=0)
    return objects[0],ranks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/secs_ir_retrieval.yaml');p.add_argument('--output',required=True)
    p.add_argument('--group',choices=['secs','unimol','jepa','official'],required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--resume')
    p.add_argument('--data',help='Only for a separately certified bounded-check dataset')
    p.add_argument('--stop-after',type=int,default=0);p.add_argument('--batch-per-rank',type=int)
    p.add_argument('--check-epochs',type=int,default=0);p.add_argument('--evaluate-only',action='store_true')
    args=p.parse_args(); cfg=load_config(args.config); train_cfg=dict(cfg['training'])
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    torch.cuda.set_device(local); device=torch.device('cuda',local);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if world>1: dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=60))
    bounded=bool(args.stop_after or args.check_epochs or args.data)
    if args.batch_per_rank is not None:
        if not bounded: raise ValueError('Formal batch changes require a new pinned config')
        train_cfg['batch_per_rank']=args.batch_per_rank;train_cfg['global_batch']=world*args.batch_per_rank
    if args.check_epochs: train_cfg['max_epochs']=args.check_epochs
    if not bounded and not args.evaluate_only:
        assert world==train_cfg['world_size'] and world*train_cfg['batch_per_rank']==train_cfg['global_batch']
    if args.group=='official' and not args.evaluate_only: raise ValueError('Published checkpoint is evaluation only')
    out=Path(args.output)
    if rank==0: out.mkdir(parents=True,exist_ok=False)
    if world>1: dist.barrier()
    root=Path(args.data) if args.data else Path(cfg['data_root'])/cfg['input_index']
    provenance_path=root/('spectra_ready.json' if args.group=='official' and args.evaluate_only else 'provenance.json')
    provenance=json.loads(provenance_path.read_text());data_sha=sha256(provenance_path)
    if not bounded and args.group!='official': assert provenance['format']=='secs_ir_clean_retrieval_v1'
    if rank==0:
        for name,expected in provenance['artifacts'].items(): checked(root/name,expected)
    if world>1: dist.barrier()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    model=RetrievalModel(cfg,args.group,initialize=not bool(args.resume)).to(device)
    if args.group=='jepa':
        inputs=Path(cfg['data_root'])/'secs_unimol_dreams_v1_20261007/unimol_inputs/provenance.json'
        inputs_provenance=json.loads(inputs.read_text())
        payload=torch.load(cfg['jepa_checkpoint'],map_location='cpu',weights_only=False,mmap=True)
        assert sha256(inputs)==payload['data_sha256']
        assert provenance['pretraining_index_sha256']==inputs_provenance['source_index_sha256']
        assert not any(provenance['pretraining_eval_overlap'].values())
        del payload
    head_sha=state_hash({k:v for k,v in model.state_dict().items() if '_head.' in k})
    collate=Collator(cfg,args.group)
    opt=torch.optim.AdamW(model.parameters(),lr=train_cfg['learning_rate'],weight_decay=train_cfg['weight_decay'])
    start_epoch=0;start_batch=0;step=0;best=None;bad=0;loss_sum=0.;loss_count=0
    random.seed(args.seed+rank+1);np.random.seed(args.seed+rank+1);torch.manual_seed(args.seed+rank+1);torch.cuda.manual_seed_all(args.seed+rank+1)
    if args.resume:
        old=torch.load(args.resume,map_location='cpu',weights_only=False)
        assert old['config']==cfg and old['train_config']==train_cfg and old['data_sha256']==data_sha
        assert old['group']==args.group and old['seed']==args.seed and old['world_size']==world
        if old['bounded'] and not bounded: raise ValueError('Bounded-check checkpoint cannot initialize formal continuation')
        model.load_state_dict(old['model'],strict=True);opt.load_state_dict(old['optimizer'])
        start_epoch,start_batch=old['cursor'];step=old['step'];best=old['best'];bad=old['bad_epochs']
        loss_sum=old['epoch_loss_sum'];loss_count=old['epoch_loss_count'];head_sha=old['head_initial_sha256']
        restore(old['rng_by_rank'][rank]);del old
        prior=Path(args.resume).parent/'checkpoint_best.pt'
        if rank==0 and prior.exists(): shutil.copy2(prior,out/'checkpoint_best.pt')
    binding=dict(config=cfg,train_config=train_cfg,group=args.group,seed=args.seed,world_size=world,data_sha256=data_sha,
        bounded=bounded,resume=args.resume,head_initial_sha256=head_sha,parameters=sum(x.numel() for x in model.parameters()),
        started_unix=time.time(),code_sha256={str(p):sha256(p) for p in (Path(__file__),Path('src/spect_vae/dual_jepa/ir_retrieval.py'))},
        preprocessing='SECS raw crop; Uni-Mol groups visible-minmax crop and zero mask channel',
        initialization='released checkpoint' if args.group=='official' else args.group,
        test_selection=False,validation_policy='clean validation loss, patience 3',reference_eval_batch=train_cfg['batch_per_rank'])
    if rank==0: atomic_json(out/'run_config.json',binding)
    if args.evaluate_only:
        result,ranks=evaluate(model,IRDataset(root,'test',args.group),collate,train_cfg,device,rank,world)
        if rank==0:
            atomic_json(out/'test_report.json',dict(metrics=result,provenance=binding))
            np.savez(out/'test_ranks.npz',**ranks)
        if world>1:dist.destroy_process_group()
        return
    wrapped=DistributedDataParallel(model,device_ids=[local],broadcast_buffers=True) if world>1 else model
    train=IRDataset(root,'train',args.group);valid=IRDataset(root,'val',args.group)
    def checkpoint(cursor,paths):
        states=[None]*world
        if world>1:dist.all_gather_object(states,rng())
        else:states=[rng()]
        if rank==0:
            payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),config=cfg,train_config=train_cfg,
                data_sha256=data_sha,group=args.group,seed=args.seed,world_size=world,bounded=bounded,
                cursor=cursor,step=step,best=best,bad_epochs=bad,rng_by_rank=states,
                epoch_loss_sum=loss_sum,epoch_loss_count=loss_count,head_initial_sha256=head_sha)
            for path in paths:save(out/path,payload)
            print(json.dumps(dict(checkpoint=paths,step=step,epoch=cursor[0]+1,best=best)),flush=True)
        if world>1:dist.barrier()
    stop_at=step+args.stop_after if args.stop_after else float('inf')
    for epoch in range(start_epoch,train_cfg['max_epochs']):
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        global_batch=train_cfg['global_batch'];per_rank=train_cfg['batch_per_rank'];n_batches=len(order)//global_batch
        offset=start_batch if epoch==start_epoch else 0
        batches=[order[i*global_batch+rank*per_rank:i*global_batch+(rank+1)*per_rank] for i in range(offset,n_batches)]
        loader=DataLoader(train,batch_sampler=batches,collate_fn=collate,num_workers=train_cfg['workers'],pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed+epoch+1000))
        wrapped.train()
        with tqdm(total=n_batches,initial=offset,desc=f'{args.group} seed{args.seed} epoch{epoch+1}',disable=rank!=0) as bar:
            for batch_no,(inputs,values,_) in enumerate(loader,start=offset):
                stop=torch.tensor(int((out/'STOP').exists()),device=device)
                if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
                if stop.item():
                    checkpoint((epoch,batch_no),['checkpoint_last.pt'])
                    if rank==0:atomic_json(out/'training_summary.json',dict(reason='manual_stop',step=step))
                    if world>1:dist.destroy_process_group()
                    return
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    m,s=wrapped(move(inputs,device),values.to(device,non_blocking=True))
                if world>1:m=torch.cat(all_gather(m));s=torch.cat(all_gather(s))
                loss=symmetric_loss(m,s,train_cfg['temperature'])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no update applied')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),train_cfg['gradient_clip'],error_if_nonfinite=True)
                opt.step();step+=1;loss_sum+=float(loss.detach());loss_count+=1
                if rank==0:
                    row=dict(epoch=epoch+1,epoch_step=batch_no+1,step=step,loss=float(loss.detach()),gradient_norm=float(norm),lr=train_cfg['learning_rate'])
                    with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    bar.update();bar.set_postfix(loss=f'{row["loss"]:.5f}',step=step)
                if step>=stop_at:
                    checkpoint((epoch,batch_no+1),['checkpoint_last.pt'])
                    if rank==0:atomic_json(out/'training_summary.json',dict(reason='bounded_check',step=step))
                    if world>1:dist.destroy_process_group()
                    return
                if step%train_cfg['checkpoint_interval']==0:
                    checkpoint((epoch,batch_no+1),['checkpoint_last.pt',f'checkpoint_{epoch+1}e_{step}step.pt'])
        result,_=evaluate(model,valid,collate,train_cfg,device,rank,world)
        improved=best is None or result['loss']<best['loss']
        bad=0 if improved else bad+1
        if improved:best=dict(epoch=epoch+1,step=step,loss=result['loss'],metrics=result)
        if rank==0:
            with (out/'monitor.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch+1,step=step,train_loss=loss_sum/loss_count,validation=result,bad_epochs=bad))+'\n')
        loss_sum=0.;loss_count=0
        checkpoint((epoch+1,0),['checkpoint_last.pt']+(['checkpoint_best.pt'] if improved else []))
        if bad>=train_cfg['patience']:break
    state=torch.load(out/'checkpoint_best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True);del state
    result,ranks=evaluate(model,IRDataset(root,'test',args.group),collate,train_cfg,device,rank,world)
    if rank==0:
        atomic_json(out/'test_report.json',dict(metrics=result,best=best,checkpoint_sha256=sha256(out/'checkpoint_best.pt'),provenance=binding))
        np.savez(out/'test_ranks.npz',**ranks)
        atomic_json(out/'training_summary.json',dict(reason='early_stopping' if bad>=train_cfg['patience'] else 'budget_complete',
            epoch=epoch+1,step=step,best=best,ended_unix=time.time(),test=result))
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
