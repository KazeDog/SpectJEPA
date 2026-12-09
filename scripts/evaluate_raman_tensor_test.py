#!/usr/bin/env python3
"""Evaluate a frozen validation-best Raman tensor checkpoint without training.

Uses the trainer's full-CSV synthesis, no-JIT execution and failure accounting.
The test set is never used for checkpoint selection or physical calibration.
"""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
import torch
from torch_geometric.data import Batch
from tqdm.auto import tqdm

from spect_vae.dual_jepa.detanet_aligned_training import (
    configure_execution_policy, now, resolve_path, sha256)
from spect_vae.dual_jepa.detanet_raman_protocol import AXIS_START, AXIS_STOP, BINS
from spect_vae.dual_jepa.optical_data import parse_source_csv
from spect_vae.dual_jepa.raman_physical_data import RamanPhysicalDataset
from spect_vae.dual_jepa.raman_physical_synthesis import (
    RamanSynthesisError, simulate_raman, spectrum_metrics, synthesis_provenance)
from spect_vae.dual_jepa.raman_tensor_models import RamanTensorModel
from spect_vae.dual_jepa.raman_tensor_training import COMPONENTS, metrics


KEYS = ('cosine', 'mae', 'mse', 'spearman')


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


@torch.no_grad()
def evaluate_split(model, dataset, scales, device, output, count):
    output.mkdir(exist_ok=False)
    predicted = np.lib.format.open_memmap(output / 'prediction.npy', mode='w+',
                                         dtype=np.float64, shape=(count, BINS))
    targets = np.lib.format.open_memmap(output / 'target.npy', mode='w+',
                                       dtype=np.float64, shape=(count, BINS))
    np.save(output / 'axis_cm1.npy', np.linspace(AXIS_START, AXIS_STOP, BINS))
    rows = []
    sums, elements = np.zeros(3), np.zeros(3, dtype=np.int64)
    archive = dataset.provenance['references']['source_csv_archive']['path']
    started = time.monotonic()
    with zipfile.ZipFile(archive) as source, (output / 'rows.jsonl').open('x') as handle:
        for index in tqdm(range(count), desc=f'Raman {output.name}', mininterval=5):
            record = dataset[index]
            batch = Batch.from_data_list([record]).to(device)
            value = model(batch)
            for j, key in enumerate(COMPONENTS):
                difference = value[key].double() - getattr(batch, key).double()
                if not torch.isfinite(difference).all():
                    raise FloatingPointError(f'Nonfinite {key} at row {index}')
                sums[j] += float(difference.square().sum())
                elements[j] += difference.numel()
            n = len(record.z)
            edge = (~torch.eye(n, dtype=torch.bool, device=device)).nonzero().T
            complete = batch.clone()
            complete.edge_index = edge
            ids = torch.arange(n, device=device)
            h = value['full_hessian'][0].reshape(n, 3, n, 3)
            row = dict(id=str(record.record_id), split=output.name, index=index,
                       predicted_valid=False, target_valid=False)
            prediction, target = None, None
            try:
                prediction, diag = simulate_raman(h[ids, :, ids, :], h[edge[1], :, edge[0], :],
                                                  value['depolar'], complete)
                row.update(predicted_valid=True, prediction_diagnostics=diag)
            except RamanSynthesisError as error:
                row['prediction_error'] = str(error)
            item = dataset._metadata[index]
            info = source.getinfo(item['source_zip_member'])
            if info.CRC != int(item['source_crc32']):
                raise ValueError('Source ZIP CRC changed')
            raw, z, pos = parse_source_csv(source.read(info).decode())
            np.testing.assert_array_equal(z, record.z.numpy())
            np.testing.assert_array_equal(pos.astype(np.float32), record.pos.numpy())
            reference = torch.as_tensor(np.asarray(raw[10+3*n:10+6*n], np.float64),
                                        device=device).reshape(n, 3, n, 3)
            try:
                target, diag = simulate_raman(reference[ids, :, ids, :],
                    reference[edge[1], :, edge[0], :], batch.depolar, complete)
                row.update(target_valid=True, target_diagnostics=diag)
                row['scores'] = spectrum_metrics(
                    None if prediction is None else prediction.cpu().numpy(), target.cpu().numpy())
            except RamanSynthesisError as error:
                row['target_error'] = str(error)
            row.update(source_member=item['source_zip_member'], source_crc32=int(info.CRC),
                       official_dataset_index=int(item['official_dataset_index']))
            predicted[index] = 0. if prediction is None else prediction.cpu().numpy()
            targets[index] = 0. if target is None else target.cpu().numpy()
            rows.append(row)
            handle.write(json.dumps(row, allow_nan=False) + '\n')
            if (index + 1) % 100 == 0 or index + 1 == count:
                predicted.flush()
                targets.flush()
                handle.flush()
                write(output / 'progress.json', dict(completed=index+1, total=count,
                      elapsed_seconds=time.monotonic()-started))
    predicted.flush()
    targets.flush()
    np.save(output / 'ids.npy', np.asarray([r['id'] for r in rows]))
    with (output / 'scores.csv').open('x') as handle:
        columns = ['index', 'id', 'predicted_valid', 'target_valid', *KEYS]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in columns[:4]}, **row.get('scores', {})})
    result = dict(denominator=count, predicted_valid=sum(r['predicted_valid'] for r in rows),
        target_valid=sum(r['target_valid'] for r in rows),
        mean_all_records={k: sum(r.get('scores', {}).get(k, 0.) for r in rows)/count for k in KEYS},
        mean_reference_valid={k: float(np.mean([r['scores'][k] for r in rows if r['target_valid']]))
                              for k in KEYS} if any(r['target_valid'] for r in rows) else None,
        minimum_cosine=min(r.get('scores', {}).get('cosine', 0.) for r in rows),
        maximum_cosine=max(r.get('scores', {}).get('cosine', 0.) for r in rows),
        physical=metrics(sums.tolist(), elements.tolist(), scales, count),
        elapsed_seconds=time.monotonic()-started,
        aggregation='equal_mean_of_per_molecule_scores; physical_MSE_element_weighted',
        invalid_policy='all records retained; failed prediction is zero spectrum; undefined reference scores zero; validity counts mandatory',
        artifacts={p.name: dict(sha256=sha256(p), bytes=p.stat().st_size)
                   for p in sorted(output.iterdir()) if p.is_file()})
    write(output / 'summary.json', result)
    return result, rows


def run(args):
    output, source_run = Path(args.output).resolve(), Path(args.source_run).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('protocol.json', 'report.json', 'test', 'validation_check')):
        raise ValueError('Each evaluation requires a fresh output directory')
    frozen = Path(args.checkpoint).resolve()
    checkpoint_sha = sha256(frozen)
    root = Path(__file__).resolve().parents[1]
    if checkpoint_sha != args.checkpoint_sha256:
        raise ValueError('Checkpoint digest differs')
    saved = torch.load(frozen, map_location='cpu', weights_only=False, mmap=True)
    if saved['format'] != 'raman_tensor_full_checkpoint_v1' or saved['bounded']:
        raise ValueError('Expected formal Raman tensor checkpoint')
    state, binding = saved['state'].copy(), saved['binding']
    if state['epoch'] != state['best_epoch'] or state['updates'] != state['best_epoch'] * 1805:
        raise ValueError('This is not the full-validation-selected epoch checkpoint')
    for name, expected in binding['source_files'].items():
        if sha256(root / name) != expected:
            raise ValueError('Bound training source changed: ' + name)
    config = binding['config']
    validation_root = resolve_path(config['data_root'])
    if sha256(validation_root / 'provenance.json') != config['data_provenance_sha256']:
        raise ValueError('Bound validation data changed')
    synthesis = synthesis_provenance()
    protocol = dict(scope='full_held_out_test_of_fixed_validation_best', created_utc=now(),
        checkpoint_path=str(frozen), checkpoint_sha256=checkpoint_sha, checkpoint_state=state,
        source_run=str(source_run), source_binding=binding,
        initialization=json.loads((source_run / 'run_config.json').read_text())['source'],
        selection='minimum complete 6336-molecule validation normalized physical MSE; no test selection',
        test_root=str(Path(args.test_root).resolve()), expected_test_records=6502,
        primary_metrics=list(KEYS), aggregation='equal_mean_of_per_molecule_scores',
        invalid_policy='all 6502 records retained; failed prediction zero; undefined reference receives zero; report validity counts',
        reference='full_original_QM9S_CSV_Hessian_and_raw_depolar_same_synthesis_protocol',
        synthesis=synthesis, calibration='unchanged training-only output units and full-train RMS',
        execution=dict(device=args.device, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       network_dtype='float32', synthesis_dtype='float64',
                       jit_optimized_execution=False, deterministic=True, cpu_threads=2),
        validation_parity=dict(records=64, identities_and_validity_must_match=True,
                               strict_report_threshold=1e-6, abort_threshold=1e-4,
                               reason='same trainer path; tolerate small independent GPU float32 differences'),
        optimizer_updates=0, evaluator_sha256=sha256(Path(__file__)))
    write(output / 'protocol.json', protocol)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    configure_execution_policy(device, deterministic=True)
    model = RamanTensorModel(saved['units'], seed=config['seed'])
    model.load_state_dict(saved['model'], strict=True)
    scales = saved['scales']
    del saved
    gc.collect()
    model.to(device).eval()
    valid = RamanPhysicalDataset(validation_root, 'val')
    if len(valid) != 6336 or valid.bounded:
        raise ValueError('Validation dataset mismatch')
    print('Frozen best:', state, checkpoint_sha, flush=True)
    expected = json.loads((source_run / f"validation_spectrum_epoch_{state['best_epoch']:03d}.json").read_text())
    validation, rows = evaluate_split(model, valid, scales, device, output / 'validation_check', 64)
    errors = {k: 0. for k in KEYS}
    for actual, original in zip(rows, expected['rows'], strict=True):
        if any(actual[k] != original[k] for k in ('id', 'predicted_valid', 'target_valid')):
            raise ValueError('Validation diagnostic identity or validity mismatch')
        for key in KEYS:
            errors[key] = max(errors[key], abs(actual.get('scores', {}).get(key, 0.) -
                                              original.get('scores', {}).get(key, 0.)))
    parity = dict(max_abs_error_by_metric=errors, max_abs_error=max(errors.values()),
                  strict_1e_6_passed=max(errors.values()) < 1e-6,
                  predeclared_1e_4_passed=max(errors.values()) < 1e-4,
                  identity_and_validity_match=True, training_reference=expected)
    write(output / 'validation_parity.json', parity)
    if not parity['predeclared_1e_4_passed']:
        raise ValueError('Validation reproduction failed; test not evaluated')
    print('Validation parity:', errors, flush=True)
    test = RamanPhysicalDataset(args.test_root, 'test')
    if len(test) != 6502 or test.bounded:
        raise ValueError('Full test must contain exactly 6502 unchanged records')
    if test.provenance['parent_provenance_sha256'] != valid.provenance['parent_provenance_sha256']:
        raise ValueError('Test and training use different parent split assignments')
    if test.provenance['pretraining_overlap']['eval_overlap_count'] != 0:
        raise ValueError('Local JEPA pretraining overlap')
    result, rows = evaluate_split(model, test, scales, device, output / 'test', len(test))
    if len({r['id'] for r in rows}) != len(test):
        raise ValueError('Repeated test identity')
    if sha256(frozen) != checkpoint_sha:
        raise ValueError('Frozen checkpoint changed during evaluation')
    report = dict(completed=True, completed_utc=now(), protocol=protocol,
                  test=result, validation_check=validation, validation_parity=parity,
                  test_data_provenance_sha256=sha256(Path(args.test_root) / 'provenance.json'),
                  test_data_provenance=test.provenance, source_checkpoint_unchanged=True,
                  optimizer_updates=0, official_external_pretraining_overlap='not_audited')
    write(output / 'report.json', report)
    print(json.dumps({'completed': True, 'checkpoint_state': state, 'test': result}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--test-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    try:
        with torch.jit.optimized_execution(False):
            run(args)
    except BaseException:
        output = Path(args.output)
        if output.is_dir():
            failure = output / f'failure_{time.time_ns()}.json'
            write(failure, dict(completed=False, time=now(), traceback=traceback.format_exc()))
        raise
