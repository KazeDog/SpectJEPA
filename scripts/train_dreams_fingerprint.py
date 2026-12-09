"""Single-GPU CANOPUS native DreaMS fingerprint finetuning with exact resume.

Separate processes handle official folds/initializations; no DDP batch changes.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
import yaml

from spect_vae.dual_jepa.fingerprint import CANOPUSFingerprintDataset,FingerprintModel,digest,evaluate


def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def save(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--fold',type=int,choices=[0,1,2],required=True);p.add_argument('--kind',choices=['official','jepa'],required=True)
    p.add_argument('--source',required=True);p.add_argument('--source-sha256',required=True)
    p.add_argument('--resume');p.add_argument('--stop-after',type=int,default=0)
    p.add_argument('--skip-final-test',action='store_true',help='Development checks only; formal comparisons require final test')
    args=p.parse_args();cfg=yaml.safe_load(Path(args.config).read_text());out=Path(args.output)
    if args.stop_after<0:raise ValueError('negative bound')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    data=Path(args.data);provenance=json.loads((data/'provenance.json').read_text());data_sha=digest(data/'provenance.json')
    for name,expected in provenance['artifacts'].items():
        if digest(data/name)!=expected:raise ValueError('Changed data artifact '+name)
    if any(x['pretrain_train_overlap'] or x['pretrain_monitor_overlap'] for x in provenance['folds'].values()):raise ValueError('Leaked source')
    model=FingerprintModel(cfg['encoder'])
    head_sha=hashlib_state(model.head.state_dict())
    initialization=model.initialize(args.source,args.kind,args.source_sha256)
    if args.kind=='jepa':
        audited_index=Path(provenance['pretraining_index'])
        inputs=audited_index.parent.parent/'unimol_inputs/provenance.json'
        source_data=json.loads(inputs.read_text())
        if (digest(audited_index)!=provenance['pretraining_index_sha256']
                or source_data['source_index_sha256']!=provenance['pretraining_index_sha256']
                or digest(inputs)!=initialization['pretraining_data_sha256']):
            raise ValueError('Checkpoint pretraining pool differs from audited identity pool')
    # Source loading must not change the paired head or subsequent dropout stream.
    assert hashlib_state(model.head.state_dict())==head_sha
    torch.manual_seed(cfg['seed']+1);torch.cuda.manual_seed_all(cfg['seed']+1)
    model.to(device);opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    start_epoch,start_batch,step,best,bad=0,0,0,None,0
    if args.resume:
        old=torch.load(args.resume,map_location=device,weights_only=False)
        if (old['config']!=cfg or old['data_sha256']!=data_sha or old['fold']!=args.fold
                or old['initialization']!=initialization):raise ValueError('Resume binding differs')
        model.load_state_dict(old['model'],strict=True);opt.load_state_dict(old['optimizer'])
        start_epoch,start_batch=old['cursor'];step=old['step'];best=old['best'];bad=old['bad_epochs']
        restore(old['rng'])
        prior=Path(args.resume).parent/'checkpoint_best.pt'
        if prior.exists():
            import shutil
            shutil.copy2(prior,out/'checkpoint_best.pt')
    train=CANOPUSFingerprintDataset(data,args.fold,'train');valid=CANOPUSFingerprintDataset(data,args.fold,'val')
    binding=dict(config=cfg,data_sha256=data_sha,initialization=initialization,fold=args.fold,kind=args.kind,
                 source=str(Path(args.source).resolve()),source_sha256=args.source_sha256,head_initial_sha256=head_sha,
                 bounded=bool(args.stop_after),resume=args.resume,device=device,train_records=len(train),valid_records=len(valid),
                 model_parameters=sum(p.numel() for p in model.parameters()),started_unix=time.time(),
                 validation_selection='top1 then fingerprint cosine; test never selects',test_policy='final validation-best only',
                 code_sha256={str(p):digest(p) for p in [Path(__file__),Path('src/spect_vae/dual_jepa/fingerprint.py'),Path('src/spect_vae/dual_jepa/dreams_encoder.py')]})
    atomic_json(out/'run_config.json',binding)
    stop_at=step+args.stop_after if args.stop_after else math.inf
    epoch_loss_sum=0.;epoch_count=0
    if args.resume:epoch_loss_sum=old.get('epoch_loss_sum',0.);epoch_count=old.get('epoch_count',0)
    def payload(cursor):
        return dict(model=model.state_dict(),optimizer=opt.state_dict(),config=cfg,data_sha256=data_sha,
                    fold=args.fold,initialization=initialization,cursor=cursor,step=step,best=best,bad_epochs=bad,rng=rng(),
                    epoch_loss_sum=epoch_loss_sum,epoch_count=epoch_count,bounded=bool(args.stop_after))
    for epoch in range(start_epoch,cfg['epochs']):
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(cfg['seed']+epoch)).tolist()
        offset=start_batch if epoch==start_epoch else 0
        batches=[order[i:i+cfg['batch_size']] for i in range(0,len(order),cfg['batch_size'])]
        model.train()
        with tqdm(total=len(batches),initial=offset,desc=f'{args.kind} fold{args.fold} epoch{epoch+1}') as bar:
            for batch_no in range(offset,len(batches)):
                if (out/'STOP').exists():
                    save(out/'checkpoint_last.pt',payload((epoch,batch_no)))
                    atomic_json(out/'training_summary.json',dict(reason='manual_stop',step=step,epoch=epoch+1));return
                batch=torch.utils.data.default_collate([train[i] for i in batches[batch_no]])
                opt.zero_grad(set_to_none=True)
                pred=model(batch['spec'].to(device),batch['valid'].to(device));target=batch['target'].to(device)
                loss=1-F.cosine_similarity(pred,target).mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; stopped without updating')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
                opt.step();step+=1;epoch_loss_sum+=float(loss.detach())*len(target);epoch_count+=len(target)
                row=dict(epoch=epoch+1,epoch_step=batch_no+1,step=step,loss=float(loss.detach()),gradient_norm=float(norm),lr=cfg['lr'],records=len(target))
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                bar.update();bar.set_postfix(loss=f'{row["loss"]:.5f}',step=step)
                if step>=stop_at:
                    save(out/'checkpoint_last.pt',payload((epoch,batch_no+1)))
                    atomic_json(out/'training_summary.json',dict(reason='bounded_check',step=step,epoch=epoch+1));return
        result,_=evaluate(model,valid,cfg['batch_size'],device)
        score=(result['topk']['1'],result['fingerprint_cosine'])
        improved=best is None or score>tuple(best['score'])
        bad=0 if improved else bad+1
        if improved:best=dict(epoch=epoch+1,step=step,score=list(score),validation=result)
        record=dict(epoch=epoch+1,step=step,train_loss=epoch_loss_sum/epoch_count,validation=result,best=best,bad_epochs=bad)
        with (out/'monitor.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        epoch_loss_sum=0.;epoch_count=0
        state=payload((epoch+1,0));save(out/'checkpoint_last.pt',state)
        if improved:save(out/'checkpoint_best.pt',state)
        print(json.dumps(dict(checkpoint='best+last' if improved else 'last',**record)),flush=True)
        if bad>=cfg['patience']:break
    reason='early_stopping' if bad>=cfg['patience'] else 'budget_complete'
    atomic_json(out/'training_summary.json',dict(reason=reason,epoch=epoch+1,step=step,best=best,ended_unix=time.time()))
    if not args.skip_final_test:
        state=torch.load(out/'checkpoint_best.pt',map_location=device,weights_only=False)
        model.load_state_dict(state['model'],strict=True)
        test=CANOPUSFingerprintDataset(data,args.fold,'test')
        scores,ledger=evaluate(model,test,cfg['batch_size'],device)
        atomic_json(out/'test_report.json',dict(selected_on='validation only',checkpoint_sha256=digest(out/'checkpoint_best.pt'),
                    best=best,fold=args.fold,kind=args.kind,metrics=scores,data_sha256=data_sha,initialization=initialization))
        (out/'test_per_query.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in ledger))
        print(json.dumps(dict(status='complete',test=scores)),flush=True)


def hashlib_state(state):
    import hashlib
    h=hashlib.sha256()
    for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


if __name__=='__main__':main()
