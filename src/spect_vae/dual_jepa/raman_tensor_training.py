"""Full-data, resumable DDP training for the optional joint Raman readout.

Only this downstream experiment uses this engine. There is no pretraining,
test-based selection, derivative-flow baseline modification, or probe transfer.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch_geometric.data import Batch
from tqdm.auto import tqdm
import yaml

from .detanet_aligned_training import (REPO, append_json, atomic_json, atomic_torch,
    canonical_hash, configure_execution_policy, now, resolve_path, restore_rng,
    rng_state, seed_all, sha256)
from .raman_physical_data import RamanPhysicalDataset
from .raman_physical_optimization import make_optimizer, gradient_groups, validate_settings
from .raman_tensor_models import FORMAT as MODEL_FORMAT, RamanTensorModel

FORMAT = 'raman_tensor_full_training_v1'
CHECKPOINT_FORMAT = 'raman_tensor_full_checkpoint_v1'
COMPONENTS = ('Hi', 'Hij', 'depolar')


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def reduce_sum(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def shared_stop(local, device):
    vote = torch.tensor(int(local), device=device)
    if dist.is_initialized():
        dist.all_reduce(vote, op=dist.ReduceOp.MAX)
    return bool(vote)


def epoch_order(count, seed, epoch):
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed+epoch)).tolist()


def local_indices(order, batch_size, batch_number, process_rank, processes):
    selected = order[batch_number*batch_size:(batch_number+1)*batch_size]
    if len(selected) < processes:
        raise ValueError('A global tail smaller than world size needs an explicit padding protocol')
    return selected[process_rank::processes]


def finite_state(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite Raman model or optimizer state')
    elif isinstance(value, dict):
        for item in value.values():
            finite_state(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_state(item)


def metrics(sums, counts, scales, records):
    original = {k: float(sums[i]/counts[i]) for i,k in enumerate(COMPONENTS)}
    normalized = {k: original[k]/scales[k]**2 for k in COMPONENTS}
    return dict(total_loss=sum(normalized.values())/3, normalized=normalized,
        original_unit_MSE=original, elements={k:int(counts[i]) for i,k in enumerate(COMPONENTS)},
        records=int(records), aggregation='element_weighted_per_property_equal_mean_of_three')


def train_step(wrapper, optimizer, batch, scales, settings, completed, lr_factor, device):
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = group['base_lr']*lr_factor*min(1., (completed+1)/settings['warmup_updates'])
    values = wrapper(batch)
    counts = torch.tensor([getattr(batch,k).numel() for k in COMPONENTS], device=device, dtype=torch.float64)
    global_counts = reduce_sum(counts.clone())
    squared = torch.stack([(values[k].double()-getattr(batch,k).double()).square().sum() for k in COMPONENTS])
    loss = sum(world()*squared[i]/global_counts[i]/scales[k]**2 for i,k in enumerate(COMPONENTS))/3
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite Raman joint loss before backward')
    loss.backward()
    model = wrapper.module if isinstance(wrapper, DistributedDataParallel) else wrapper
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
    groups = gradient_groups(model) if completed < 10 or (completed+1) % 100 == 0 else None
    optimizer.step()
    totals = reduce_sum(squared.detach())
    records = reduce_sum(torch.tensor(batch.num_graphs,device=device))
    result = metrics(totals.tolist(), global_counts.tolist(), scales, records)
    result.update(gradient_norm_before_clip=float(norm), gradient_norm_by_module=groups,
                  learning_rates={g['name']:g['lr'] for g in optimizer.param_groups})
    return result


@torch.no_grad()
def evaluate(model, dataset, scales, device, batch_size):
    # Native module bypasses DDP forward: nonpadded partitions may have unequal
    # batch counts; only the final sums enter a collective.
    model.eval()
    totals = torch.zeros(7, dtype=torch.float64, device=device)
    indices = list(range(rank(), len(dataset), world()))
    iterator = range(0,len(indices),batch_size)
    if rank() == 0:
        iterator = tqdm(iterator,desc='Full Raman validation',dynamic_ncols=True)
    for start in iterator:
        batch = Batch.from_data_list([dataset[i] for i in indices[start:start+batch_size]]).to(device)
        value = model(batch)
        for j,k in enumerate(COMPONENTS):
            difference = value[k].double()-getattr(batch,k).double()
            totals[j] += difference.square().sum()
            totals[3+j] += difference.numel()
        totals[6] += batch.num_graphs
    reduce_sum(totals)
    assert int(totals[6]) == len(dataset), 'Validation repeated or omitted records'
    if not torch.isfinite(totals).all():
        raise FloatingPointError('Nonfinite full Raman validation')
    return metrics(totals[:3].tolist(),totals[3:6].tolist(),scales,totals[6])


@torch.no_grad()
def spectrum_probe(model, dataset, device, count):
    """Fixed validation diagnostic; FULL CSV reference, never a selection metric."""
    import zipfile
    from .optical_data import parse_source_csv
    from .raman_physical_synthesis import simulate_raman, spectrum_metrics, RamanSynthesisError
    model.eval()
    rows = []
    archive = dataset.provenance['references']['source_csv_archive']['path']
    with zipfile.ZipFile(archive) as source:
        for index in range(min(count,len(dataset))):
            record = dataset[index]
            batch = Batch.from_data_list([record]).to(device)
            value = model(batch)
            n = len(record.z)
            edge = (~torch.eye(n,dtype=torch.bool,device=device)).nonzero().T
            complete = batch.clone(); complete.edge_index = edge
            ids = torch.arange(n,device=device)
            h = value['full_hessian'][0].reshape(n,3,n,3)
            prediction, target = None, None
            row = dict(id=str(record.record_id), split='val',predicted_valid=False,target_valid=False)
            try:
                prediction,_ = simulate_raman(h[ids,:,ids,:],h[edge[1],:,edge[0],:],value['depolar'],complete)
                row['predicted_valid'] = True
            except RamanSynthesisError as error:
                row['prediction_error'] = str(error)
            item = dataset._metadata[index]
            info = source.getinfo(item['source_zip_member'])
            assert info.CRC == int(item['source_crc32'])
            raw,z,pos = parse_source_csv(source.read(info).decode())
            np.testing.assert_array_equal(z,record.z.numpy())
            np.testing.assert_array_equal(pos.astype(np.float32),record.pos.numpy())
            reference = torch.as_tensor(np.asarray(raw[10+3*n:10+6*n],np.float64),device=device).reshape(n,3,n,3)
            try:
                target,_ = simulate_raman(reference[ids,:,ids,:],reference[edge[1],:,edge[0],:],
                                         batch.depolar,complete)
                row['target_valid'] = True
                row['scores'] = spectrum_metrics(None if prediction is None else prediction.cpu().numpy(),target.cpu().numpy())
            except RamanSynthesisError as error:
                row['target_error'] = str(error)
            rows.append(row)
    keys = sorted({k for row in rows for k in row.get('scores',{})})
    return dict(scope='fixed_validation_diagnostic_not_selection_or_test',reference='full_CSV_Hessian_and_raw_depolar',
        denominator=len(rows), predicted_valid=sum(r['predicted_valid'] for r in rows),
        target_valid=sum(r['target_valid'] for r in rows),
        invalid_policy='all selected records retained; undefined reference receives zero in all-record diagnostic',
        mean_all_records={k:sum(r.get('scores',{}).get(k,0.) for r in rows)/len(rows) for k in keys}, rows=rows)


def load_bundle(config):
    root = resolve_path(config['initialization_root'])
    report = json.loads((root/'report.json').read_text())
    if config.get('initialization_report_sha256') != sha256(root/'report.json'):
        raise ValueError('Initialization/statistics report SHA differs')
    assert report['records'] == 115477 and report['optimizer_updates'] == 0
    assert report['statistics_split'] == 'train' and report['parent_sha256'] == config['parent_sha256']
    assert sha256(root/'native_initial.pt') == report['native_initial_sha256']
    native = torch.load(root/'native_initial.pt',map_location='cpu',weights_only=False)
    assert native['optimizer_updates'] == 0 and native['parent_sha256'] == config['parent_sha256']
    return report,native


def source_files(config_path):
    paths = list((REPO/'src/spect_vae/dual_jepa').glob('*.py'))
    paths += [REPO/'scripts/train_raman_tensor.py',Path(config_path).resolve()]
    return {str(p.relative_to(REPO)):sha256(p) for p in sorted(paths)}


def run(args):
    config = yaml.safe_load(Path(args.config).read_text())
    if config.get('format') != FORMAT or config['protocol']['model'] != MODEL_FORMAT:
        raise ValueError('Explicit formal Raman tensor protocol required')
    settings, training = validate_settings(config['optimization']), config['training']
    assert training['epochs'] > 0 and training['global_batch_size'] > 0
    assert min(args.train_limit,args.val_limit,args.stop_after) >= 0
    processes = int(os.environ.get('WORLD_SIZE','1'))
    local_rank = int(os.environ.get('LOCAL_RANK','0'))
    torch.set_num_threads(2)
    device = torch.device('cuda',local_rank)
    torch.cuda.set_device(device)
    configure_execution_policy(device,deterministic=True)
    if processes > 1:
        dist.init_process_group('nccl',timeout=dt.timedelta(seconds=3600))
    seed_all(int(config['seed'])+rank(),device)
    output = Path(args.output).resolve()
    if rank() == 0:
        output.mkdir(parents=True,exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    stopped = {'value':False}
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:stopped.update(value=True))
    def should_stop():
        return shared_stop(stopped['value'] or (output/'STOP').exists(),device)
    data_root = resolve_path(config['data_root'])
    if sha256(data_root/'provenance.json') != config['data_provenance_sha256']:
        raise ValueError('Full Raman data provenance SHA differs')
    train = RamanPhysicalDataset(data_root,'train',limit=args.train_limit or None)
    valid = RamanPhysicalDataset(data_root,'val',limit=args.val_limit or None)
    bounded = bool(args.train_limit or args.val_limit or args.stop_after)
    if not bounded and (train.bounded or valid.bounded or len(train)!=115477 or len(valid)!=6336):
        raise ValueError('Bounded inputs may not become formal training')
    bundle,native = load_bundle(config)
    if bundle['data_provenance_sha256'] != config['data_provenance_sha256']:
        raise ValueError('Raman statistics are bound to another dataset')
    if train.provenance['pretraining_overlap']['eval_overlap_count'] != 0:
        raise ValueError('Selected JEPA source vs downstream eval overlap')
    scales,units = bundle['full_loss_RMS'],bundle['output_calibration']
    model = RamanTensorModel(units,seed=config['seed']).to(device)
    model.molecule.load_state_dict(native['model'],strict=True)
    del native
    optimizer = make_optimizer(model,settings)
    binding = dict(config=config,source_files=source_files(args.config),world_size=world(),
        train_records=len(train),validation_records=len(valid),bounded=bounded,
        data_provenance_sha256=config['data_provenance_sha256'])
    state = dict(epoch=0,batch=0,updates=0,best_loss=None,best_epoch=0,stale=0,
                 lr_stale=0,lr_factor=1.,epoch_sums=[0.,0.,0.],epoch_counts=[0,0,0],epoch_records=0)
    resume = None
    if args.resume:
        if not args.resume_sha256 or sha256(args.resume) != args.resume_sha256:
            raise ValueError('Resume checkpoint SHA required and must match')
        saved = torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved['format'] != CHECKPOINT_FORMAT or saved['binding'] != binding:
            raise ValueError('Resume source, code, world size or scientific protocol mismatch')
        finite_state(saved['model']);finite_state(saved['optimizer'])
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        state = copy.deepcopy(saved['state'])
        resume = dict(path=str(Path(args.resume).resolve()),sha256=args.resume_sha256,
                      state=copy.deepcopy(state))
        resume_rng = saved['rng_by_rank'][rank()]
        del saved
    wrapper = DistributedDataParallel(model,device_ids=[local_rank],find_unused_parameters=True,
        broadcast_buffers=False) if processes>1 else model
    if args.resume:
        restore_rng(resume_rng,device)
    start_updates = state['updates']
    if rank() == 0:
        atomic_json(output/'run_config.json',dict(format=FORMAT,started_utc=now(),binding=binding,
            bounded=bounded,formal_training=not bounded,full_split_counts={'train':len(train),'val':len(valid)},
            source=bundle['initialization'],scales=scales,units=units,model=model.metadata(),
            model_parameters=sum(p.numel() for p in model.parameters()),source_resume=resume,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            test_read=False,selection='full_validation_three_normalized_MSE_mean'))
    latest_terms = None
    def save(name):
        finite_state(model.state_dict());finite_state(optimizer.state_dict())
        random_states = [None]*world() if rank()==0 else None
        local_rng = rng_state(device)
        if dist.is_initialized():
            dist.gather_object(local_rng,random_states,dst=0)
        else:
            random_states = [local_rng]
        if rank()==0:
            if shutil.disk_usage(output).free < 2*1024**3:
                raise OSError('Less than 2 GiB free; refusing to risk partial Raman checkpoint')
            value = dict(format=CHECKPOINT_FORMAT,binding=binding,state=copy.deepcopy(state),
                model=model.state_dict(),optimizer=optimizer.state_dict(),rng_by_rank=random_states,
                scales=scales,units=units,bounded=bounded)
            atomic_torch(output/name,value)
            saved_epoch=max(1,state['epoch']+int(state['batch']>0))
            event=dict(type='checkpoint',name=name,epoch=saved_epoch,batch=state['batch'],
                successful_updates=state['updates'],best_loss=state['best_loss'],
                latest_losses=latest_terms,utc=now())
            append_json(output/'events.jsonl',event)
            tqdm.write(f"Saved {name}: epoch={saved_epoch}, batch={state['batch']}, "
                f"update={state['updates']}, best_valid_loss={state['best_loss']}, "
                f"losses={None if latest_terms is None else {k:latest_terms[k] for k in ('total_loss','normalized','original_unit_MSE')}}")
        if dist.is_initialized():
            dist.barrier()
    reason = 'budget_complete'
    try:
        while state['epoch'] < training['epochs']:
            order = epoch_order(len(train),config['seed'],state['epoch'])
            total_batches = math.ceil(len(order)/training['global_batch_size'])
            numbers = range(state['batch'],total_batches)
            progress = tqdm(numbers,total=total_batches,initial=state['batch'],
                desc=f"Raman epoch {state['epoch']+1}",disable=rank()!=0,dynamic_ncols=True)
            model.train()
            for number in progress:
                if should_stop():
                    reason='manual_stop';break
                begin = time.monotonic()
                selected=local_indices(order,training['global_batch_size'],number,rank(),world())
                batch=Batch.from_data_list([train[i] for i in selected]).to(device)
                measured=train_step(wrapper,optimizer,batch,scales,settings,state['updates'],state['lr_factor'],device)
                latest_terms=measured
                state['updates']+=1;state['batch']=number+1
                for i,k in enumerate(COMPONENTS):
                    state['epoch_sums'][i]+=measured['original_unit_MSE'][k]*measured['elements'][k]
                    state['epoch_counts'][i]+=measured['elements'][k]
                state['epoch_records']+=measured['records']
                measured.update(epoch=state['epoch']+1,batch=state['batch'],successful_updates=state['updates'],
                    seconds=time.monotonic()-begin,utc=now())
                if rank()==0:
                    append_json(output/'metrics.jsonl',measured)
                    progress.set_postfix(loss=f"{measured['total_loss']:.5g}",
                        **{k:f"{measured['normalized'][k]:.4g}" for k in COMPONENTS},
                        **{f'raw_{k}':f"{measured['original_unit_MSE'][k]:.4g}" for k in COMPONENTS},
                        update=state['updates'])
                if state['updates'] % training['save_interval']==0 or state['updates']==1:
                    save('checkpoint_last.pt')
                if args.stop_after and state['updates']-start_updates >= args.stop_after:
                    reason='bounded_stop';break
            progress.close()
            if reason in {'manual_stop','bounded_stop'}:
                break
            validation=evaluate(model,valid,scales,device,training['validation_batch_size_per_rank'])
            latest_terms=validation
            improved=state['best_loss'] is None or validation['total_loss'] < state['best_loss']-training['min_delta']
            epoch_number=state['epoch']+1
            train_summary=metrics(state['epoch_sums'],state['epoch_counts'],scales,state['epoch_records'])
            assert train_summary['records']==len(train)
            state.update(epoch=epoch_number,batch=0,epoch_sums=[0.,0.,0.],epoch_counts=[0,0,0],epoch_records=0)
            if improved:
                state.update(best_loss=validation['total_loss'],best_epoch=epoch_number,stale=0,lr_stale=0)
            else:
                state['stale']+=1;state['lr_stale']+=1
                if state['lr_stale']>=training['plateau_patience']:
                    state['lr_factor']=max(training['minimum_lr_factor'],state['lr_factor']*.5)
                    state['lr_stale']=0
            if rank()==0:
                record=dict(epoch=epoch_number,successful_updates=state['updates'],train=train_summary,
                    validation=validation,state=copy.deepcopy(state),utc=now())
                append_json(output/'epoch_metrics.jsonl',record)
                tqdm.write(f"Validation epoch={epoch_number} update={state['updates']}: "
                    f"total_loss={validation['total_loss']:.7g}, original_MSE={validation['original_unit_MSE']}")
                if training['validation_spectrum_probe']:
                    diagnostic=spectrum_probe(model,valid,device,training['validation_spectrum_probe'])
                    atomic_json(output/f'validation_spectrum_epoch_{epoch_number:03d}.json',diagnostic)
                    tqdm.write(f"Validation spectra: {diagnostic['mean_all_records']}, "
                        f"valid={diagnostic['predicted_valid']}/{diagnostic['denominator']}")
            # Other ranks wait; no DDP forward is used by the rank-zero diagnostic.
            if dist.is_initialized():
                dist.barrier()
            if improved:
                save('checkpoint_best.pt')
            save('checkpoint_last.pt')
            if state['stale']>=training['early_stop_patience']:
                reason='early_stop';break
            if should_stop():
                reason='manual_stop';break
        save('checkpoint_last.pt')
        if rank()==0:
            atomic_json(output/'summary.json',dict(format=FORMAT,reason=reason,state=state,
                bounded=bounded,finished_utc=now(),test_read=False,
                checkpoint_best=str(output/'checkpoint_best.pt'),checkpoint_last=str(output/'checkpoint_last.pt')))
    except BaseException as error:
        if rank()==0:
            atomic_json(output/'failure.json',dict(utc=now(),type=type(error).__name__,message=str(error),
                state=state,traceback=traceback.format_exc(),last_known_checkpoint_preserved=True))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/raman_tensor_full_v1.yaml')
    parser.add_argument('--output',required=True)
    parser.add_argument('--resume')
    parser.add_argument('--resume-sha256')
    parser.add_argument('--train-limit',type=int,default=0)
    parser.add_argument('--val-limit',type=int,default=0)
    parser.add_argument('--stop-after',type=int,default=0)
    args=parser.parse_args()
    with torch.jit.optimized_execution(False):
        run(args)


if __name__=='__main__':
    main()
