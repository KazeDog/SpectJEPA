"""Matched SECS pair finetuning with full logical-batch negatives and score fusion inputs."""
import argparse
from contextlib import contextmanager
import datetime
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

from spect_vae.dual_jepa.data import sha256
from spect_vae.dual_jepa.ir_retrieval import Collator, checked, retrieval_metrics, symmetric_loss
from spect_vae.dual_jepa.retrieval_cache import cached_pair_backward, snapshot_buffers, restore_buffers
from spect_vae.dual_jepa.secs_spectra_data import FORMAT, MODALITIES, SpectrumDataset, validate_input_provenance
from spect_vae.dual_jepa.secs_spectra_model import SpectrumRetrievalModel
from train_secs_ir_retrieval import atomic_json, move, restore, rng, save, state_hash


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def parameter_hashes(model):
    parameters = dict(model.named_parameters())
    return {name: state_hash({key: value for key, value in parameters.items()
            if key.startswith(prefixes)}) for name, prefixes in (
                ('molecule', ('molecule.',)), ('spectrum', ('spectrum.',)),
                ('heads', ('molecule_head.', 'spectrum_head.')))}


def validate_pretraining_source_binding(config, provenance, checkpoint):
    """Bind the selected weights to their explicit strict pretraining inputs."""
    index = config.get('jepa_input_index', 'secs_unimol_dreams_v1_20261007/unimol_inputs')
    source_inputs = Path(config['data_root']) / index / 'provenance.json'
    source_hash = sha256(source_inputs)
    source = json.loads(source_inputs.read_text())
    if (source_hash != checkpoint['data_sha256']
            or provenance['pretraining_index_sha256'] != source['source_index_sha256']):
        raise ValueError('Pretraining source pool differs from the identity audit')
    return dict(input_index=str(source_inputs.parent), input_provenance_sha256=source_hash,
                source_index_sha256=source['source_index_sha256'])


@contextmanager
def evaluation_state(model, seed, rank, world):
    saved_rng, buffers = rng(), snapshot_buffers(model)
    modes = [(module, module.training) for module in model.modules()]
    try:
        if world > 1:
            for module in model.modules():
                for name, buffer in list(module._buffers.items()):
                    if buffer is not None:
                        value = buffer.contiguous().clone()
                        dist.broadcast(value, 0)
                        module._buffers[name] = value
        seed_all(seed + rank)
        model.eval()
        yield
    finally:
        restore_buffers(model, buffers)
        restore(saved_rng)
        for module, mode in modes:
            module.training = mode


@torch.no_grad()
def evaluate(model, dataset, collate, training, device, rank, world, seed, output=None):
    with evaluation_state(model, seed, rank, world):
        subset = Subset(dataset, range(rank, len(dataset), world))
        loader = DataLoader(subset, batch_size=training['evaluation_batch_size'], shuffle=False,
            collate_fn=collate, num_workers=training['workers'], pin_memory=True,
            generator=torch.Generator().manual_seed(0))
        ids, molecules, spectra = [], [], []
        precision = training['test_precision'] if dataset.split == 'test' else training['validation_precision']
        for inputs, values, indices in tqdm(loader, desc=f'{dataset.split} encode', disable=rank != 0):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                m, s = model(move(inputs, device), values.to(device, non_blocking=True))
            ids.append(indices.numpy())
            molecules.append(m.float().cpu().numpy())
            spectra.append(s.float().cpu().numpy())
        local = (np.concatenate(ids), np.concatenate(molecules), np.concatenate(spectra))
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]
        result, ranks = None, None
        if rank == 0:
            indices = np.concatenate([part[0] for part in gathered])
            order = np.argsort(indices)
            if not np.array_equal(indices[order], np.arange(len(dataset))):
                raise ValueError('Evaluation row membership or order differs')
            m = np.concatenate([part[1] for part in gathered])[order]
            s = np.concatenate([part[2] for part in gathered])[order]
            if not np.isfinite(m).all() or not np.isfinite(s).all():
                raise ValueError('Nonfinite evaluation embedding')
            m_tensor, s_tensor = torch.from_numpy(m), torch.from_numpy(s)
            losses, weights = [], []
            for start in range(0, len(dataset), training['global_batch']):
                end = min(start + training['global_batch'], len(dataset))
                losses.append(float(symmetric_loss(m_tensor[start:end].to(device),
                    s_tensor[start:end].to(device), training['temperature'])))
                weights.append(end - start)
            result, ranks = retrieval_metrics(m_tensor, s_tensor, dataset.frame, device)
            result.update(loss=float(np.average(losses, weights=weights)),
                direction=dataset.modality + '_to_structure', precision=precision,
                evaluation_seed=seed, embedding_width=m.shape[1])
            if output is not None:
                np.save(output / 'test_molecule.npy', m, allow_pickle=False)
                np.save(output / 'test_spectrum.npy', s, allow_pickle=False)
                dataset.frame[['record_id', 'smiles', 'inchikey14']].to_parquet(output / 'test_rows.parquet', index=False)
                np.savez(output / 'test_ranks.npz', **ranks)
        objects = [result]
        if world > 1:
            dist.broadcast_object_list(objects, src=0)
        return objects[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/secs_spectra_retrieval.yaml')
    parser.add_argument('--group', choices=['jepa', 'secs'], required=True)
    parser.add_argument('--modality', choices=MODALITIES, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume')
    parser.add_argument('--stop-after', type=int, default=0)
    parser.add_argument('--train-limit', type=int, default=0)
    parser.add_argument('--evaluation-limit', type=int, default=0)
    parser.add_argument('--check-epochs', type=int, default=0)
    parser.add_argument('--validate-on-bound', action='store_true')
    args = parser.parse_args()
    if any(value < 0 for value in (args.stop_after, args.train_limit, args.evaluation_limit, args.check_epochs)):
        raise ValueError('Negative bounded-check argument')
    config = yaml.safe_load(Path(args.config).read_text())
    if config['format'] != FORMAT:
        raise ValueError('Wrong retrieval protocol')
    training = dict(config['training'])
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=60))
    bounded = bool(args.stop_after or args.train_limit or args.evaluation_limit or args.check_epochs)
    if world != training['world_size'] or training['batch_per_rank'] * world != training['global_batch']:
        raise ValueError('GPU layout or logical negative batch differs from pinned config')
    if args.check_epochs:
        training['max_epochs'] = args.check_epochs
    out = Path(args.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    data = Path(config['data_root']) / config['input_index']
    provenance = json.loads((data / 'provenance.json').read_text())
    data_hash = sha256(data / 'provenance.json')
    validate_input_provenance(config, provenance, group=args.group, modality=args.modality)
    if (any(provenance['pretraining_eval_overlap'].values())
            or (provenance.get('bounded_preparation', False) and not bounded)):
        raise ValueError('Data protocol or protected identity audit differs')
    if rank == 0:
        for name, expected in provenance['artifacts'].items():
            checked(data / name, expected)
    if world > 1:
        dist.barrier()
    seed_all(args.seed)
    model = SpectrumRetrievalModel(config, args.group, args.modality, initialize=not bool(args.resume)).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    initialization = model.transfer_provenance
    head_hash = state_hash({k: value for k, value in model.state_dict().items() if '_head.' in k})
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['learning_rate'], weight_decay=training['weight_decay'])
    start_epoch, start_batch, step, best, bad, loss_sum, loss_count = 0, 0, 0, None, 0, 0., 0
    seed_all(args.seed + rank + 1)
    if args.resume:
        old = torch.load(args.resume, map_location='cpu', weights_only=False)
        for key, value in [('config', config), ('training', training), ('data_sha256', data_hash),
                ('group', args.group), ('modality', args.modality), ('seed', args.seed), ('world_size', world)]:
            if old[key] != value:
                raise ValueError('Resume differs: ' + key)
        if old['bounded'] and not bounded:
            raise ValueError('Bounded check cannot become formal training')
        model.load_state_dict(old['model'], strict=True)
        restore_buffers(model, old['buffers_by_rank'][rank], device=device)
        optimizer.load_state_dict(old['optimizer'])
        start_epoch, start_batch = old['cursor']
        step, best, bad = old['step'], old['best'], old['bad_epochs']
        loss_sum, loss_count = old['epoch_loss_sum'], old['epoch_loss_count']
        initialization, head_hash = old['initialization'], old['head_initial_sha256']
        restore(old['rng_by_rank'][rank])
        prior = Path(args.resume).parent / 'checkpoint_best.pt'
        if best is not None and not prior.is_file():
            raise ValueError('Resume has validation-best metadata but its checkpoint_best.pt is missing')
        if best is not None:
            prior_state = torch.load(prior, map_location='cpu', mmap=True, weights_only=False)
            for key in ('config', 'training', 'data_sha256', 'group', 'modality', 'seed', 'world_size', 'best'):
                if prior_state[key] != old[key]:
                    raise ValueError('Resume best checkpoint has a different binding: ' + key)
            if prior_state['step'] != best['step']:
                raise ValueError('Resume best checkpoint has a different selected update')
            del prior_state
        if rank == 0 and prior.exists():
            shutil.copy2(prior, out / 'checkpoint_best.pt')
        del old
    pretraining_source_binding = None
    if args.group == 'jepa':
        source = torch.load(config['jepa_checkpoint'], map_location='cpu', mmap=True, weights_only=False)
        pretraining_source_binding = validate_pretraining_source_binding(config, provenance, source)
        del source
    collate = Collator(config, args.group)
    train = SpectrumDataset(config, 'train', args.group, args.modality, limit=args.train_limit)
    valid = SpectrumDataset(config, 'val', args.group, args.modality, limit=args.evaluation_limit)
    initial_parameter_sha256 = parameter_hashes(model) if bounded else None
    binding = dict(config=config, training=training, group=args.group, modality=args.modality, seed=args.seed,
        world_size=world, data_sha256=data_hash, bounded=bounded, resume=args.resume,
        initialization=initialization, head_initial_sha256=head_hash,
        pretraining_source_binding=pretraining_source_binding,
        parameters=sum(p.numel() for p in model.parameters()), started_unix=time.time(),
        initial_parameter_sha256=initial_parameter_sha256,
        train_records=len(train), validation_records=len(valid), test_selection=False,
        objective='symmetric InfoNCE with full global512 negatives; microbatch gradient replay',
        validation_selection='fixed-seed validation symmetric InfoNCE; patience3',
        code_sha256={name: sha256(name) for name in [__file__,
            'src/spect_vae/dual_jepa/secs_spectra_data.py', 'src/spect_vae/dual_jepa/secs_spectra_model.py',
            'src/spect_vae/dual_jepa/retrieval_cache.py']})
    if rank == 0:
        atomic_json(out / 'run_config.json', binding)
    wrapped = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model

    def checkpoint(cursor, names):
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, dict(rng=rng(), buffers=cpu_tree(snapshot_buffers(model))))
        else:
            states = [dict(rng=rng(), buffers=cpu_tree(snapshot_buffers(model)))]
        if rank == 0:
            payload = dict(model=model.state_dict(), buffers_by_rank=[part['buffers'] for part in states], optimizer=optimizer.state_dict(),
                config=config, training=training, data_sha256=data_hash, group=args.group, modality=args.modality,
                seed=args.seed, world_size=world, bounded=bounded, cursor=cursor, step=step, best=best,
                bad_epochs=bad, rng_by_rank=[part['rng'] for part in states], epoch_loss_sum=loss_sum, epoch_loss_count=loss_count,
                initialization=initialization, head_initial_sha256=head_hash)
            for name in names:
                save(out / name, payload)
            print(json.dumps(dict(checkpoint=names, step=step, epoch=cursor[0]+1,
                best=best, total_loss=loss_sum/loss_count if loss_count else None)), flush=True)
        if world > 1:
            dist.barrier()

    stop_at = step + args.stop_after if args.stop_after else float('inf')
    completed_epochs = start_epoch
    epoch_limit = training['max_epochs'] if bad < training['patience'] else start_epoch
    for epoch in range(start_epoch, epoch_limit):
        completed_epochs = epoch + 1
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        global_batch, per_rank = training['global_batch'], training['batch_per_rank']
        n_batches = len(order) // global_batch
        if not n_batches:
            raise ValueError('Training subset smaller than one logical global batch')
        offset = start_batch if epoch == start_epoch else 0
        batches = [order[i*global_batch+rank*per_rank:i*global_batch+(rank+1)*per_rank] for i in range(offset, n_batches)]
        loader = DataLoader(train, batch_sampler=batches, collate_fn=collate, num_workers=training['workers'],
            pin_memory=True, generator=torch.Generator().manual_seed(args.seed+epoch+1000))
        wrapped.train()
        with tqdm(total=n_batches, initial=offset, desc=f'{args.group}/{args.modality} epoch{epoch+1}', disable=rank != 0) as bar:
            for batch_no, (inputs, values, _) in enumerate(loader, start=offset):
                stop = torch.tensor(int((out/'STOP').exists()), device=device)
                if world > 1:
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if stop.item():
                    checkpoint((epoch, batch_no), ['checkpoint_last.pt'])
                    if rank == 0:
                        atomic_json(out/'training_summary.json', dict(reason='manual_stop', step=step, epoch=epoch+1))
                    if world > 1:
                        dist.destroy_process_group()
                    return
                optimizer.zero_grad(set_to_none=True)
                loss = cached_pair_backward(wrapped, move(inputs, device), values.to(device, non_blocking=True),
                    training['microbatch_size'], training['temperature'], amp=training['precision']=='bf16')
                if step == 0:
                    unused = [name for name, parameter in model.named_parameters()
                              if parameter.requires_grad and parameter.grad is None]
                    if unused:
                        raise RuntimeError('Trainable parameters missing gradients: ' + ', '.join(unused))
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                step += 1
                loss_sum += float(loss)
                loss_count += 1
                if rank == 0:
                    row = dict(epoch=epoch+1, epoch_step=batch_no+1, step=step, loss=float(loss),
                        contrastive_loss=float(loss), gradient_norm=float(norm), global_negatives=global_batch,
                        microbatch_size=training['microbatch_size'], lr=training['learning_rate'],
                        max_cuda_memory_bytes=torch.cuda.max_memory_allocated(device))
                    with (out/'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(row)+'\n')
                    bar.update()
                    bar.set_postfix(loss=f'{float(loss):.5f}', contrastive=f'{float(loss):.5f}', step=step)
                if step >= stop_at:
                    if args.validate_on_bound:
                        result = evaluate(model, valid, collate, training, device, rank, world, args.seed+10000)
                        if rank == 0:
                            atomic_json(out/'bounded_validation.json', result)
                    checkpoint((epoch, batch_no+1), ['checkpoint_last.pt'])
                    if rank == 0:
                        atomic_json(out/'training_summary.json', dict(reason='bounded_check', step=step, epoch=epoch+1,
                            final_parameter_sha256=parameter_hashes(model),
                            max_cuda_memory_bytes=torch.cuda.max_memory_allocated(device)))
                    if world > 1:
                        dist.destroy_process_group()
                    return
                if step % training['checkpoint_interval'] == 0:
                    checkpoint((epoch, batch_no+1), ['checkpoint_last.pt'])
        result = evaluate(model, valid, collate, training, device, rank, world, args.seed+10000)
        improved = best is None or result['loss'] < best['loss']
        bad = 0 if improved else bad + 1
        if improved:
            best = dict(epoch=epoch+1, step=step, loss=result['loss'], metrics=result)
        mean_loss = loss_sum/loss_count
        if rank == 0:
            with (out/'monitor.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(epoch=epoch+1, step=step, train_loss=mean_loss,
                    validation=result, bad_epochs=bad))+'\n')
        loss_sum, loss_count = 0., 0
        checkpoint((epoch+1, 0), ['checkpoint_last.pt'] + (['checkpoint_best.pt'] if improved else []))
        if bad >= training['patience']:
            break
    state = torch.load(out/'checkpoint_best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    restore_buffers(model, state['buffers_by_rank'][rank], device=device)
    del state
    test = SpectrumDataset(config, 'test', args.group, args.modality, limit=args.evaluation_limit)
    result = evaluate(model, test, collate, training, device, rank, world, args.seed+20000, output=out)
    if rank == 0:
        atomic_json(out/'test_report.json', dict(metrics=result, best=best, provenance=binding,
            selected_on='validation only', checkpoint_sha256=sha256(out/'checkpoint_best.pt'),
            inference_artifacts={name: sha256(out/name) for name in
                ['test_molecule.npy', 'test_spectrum.npy', 'test_rows.parquet', 'test_ranks.npz']}))
        atomic_json(out/'training_summary.json', dict(reason='early_stopping' if bad >= training['patience'] else 'budget_complete',
            epoch=completed_epochs, step=step, best=best, ended_unix=time.time(), test=result))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
