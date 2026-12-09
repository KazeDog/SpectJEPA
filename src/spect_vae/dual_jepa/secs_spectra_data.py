"""Immutable raw SECS spectra for clean single/multiple-spectrum retrieval.

This module stores input arrays and sparse HSQC observations, never embeddings.
All molecule assignments and candidate rows come from the existing IR index.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from .data import sha256
from .preprocessing import rasterize_hsqc_peaks
from .secs_paired import hsqc_quality
from .unimol_secs import conformer_input


FORMAT = 'secs_spectra_clean_retrieval_v1'
BINARY_FORMAT = 'secs_cnmr_shift_binary_v1'
BINARY_REPRESENTATION = 'secs_shift_binary512_v1'
MODALITIES = ('ir', 'h_nmr', 'c_nmr', 'hsqc')
HSQC_FIELDS = ('1H_centroid', '1H_min', '1H_max',
               '13C_centroid', '13C_min', '13C_max', 'nH')
SPLITS = ('train', 'val', 'test')
AUTHOR_HSQC_HELPER_SHA256 = '5a13af8044bdf628b8196872553aee1117324b0005fca04a5978457f72191095'


def validate_input_provenance(config, provenance, *, group=None, modality=None):
    """Bind an explicitly selected input representation without changing v2.

    Binary512 and the old continuous2048 have identical encoder parameter
    shapes. A state_dict shape check cannot protect this semantic boundary.
    """
    representation = config.get('c_nmr_representation')
    if representation is None:
        if provenance.get('format') != FORMAT:
            raise ValueError('New carbon inputs require an explicit representation')
        return
    if representation != BINARY_REPRESENTATION:
        raise ValueError('Unknown carbon input representation')
    if (provenance.get('format') != BINARY_FORMAT
            or provenance.get('status') != 'certified'
            or provenance.get('c_nmr_representation') != representation):
        raise ValueError('Binary carbon input revision is not certified or differs')
    profile = config.get('availability_profile', 'common_legacy')
    if profile not in ('common_legacy', 'shift_complete'):
        raise ValueError('Declare common_legacy or shift_complete availability')
    spec = provenance.get('c_nmr_spec', {})
    if (spec.get('representation') != representation
            or spec.get('input', {}).get('input_length') != 512):
        raise ValueError('Binary carbon provenance lacks the exact 512 input specification')
    if group == 'jepa' and modality == 'c_nmr':
        import yaml
        source = yaml.safe_load(Path(config['jepa_config']).read_text())
        if source['model']['modalities']['c_nmr'] != spec:
            raise ValueError('JEPA architecture carbon specification differs from binary data')


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def _absolute(root, path):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def _numeric(value, expected=None):
    """Reject malformed raw input before any normalizer can repair it."""
    if isinstance(value, pa.Scalar):
        if not value.is_valid:
            raise ValueError('Missing raw spectral observation')
        if not (pa.types.is_list(value.type) or pa.types.is_large_list(value.type)):
            raise ValueError('Raw spectral observation is not a numeric list')
        value = value.values.to_numpy(zero_copy_only=False)
    array = np.asarray(value)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.number):
        raise ValueError('Invalid raw numeric spectrum')
    if expected is not None and array.shape != (expected,):
        raise ValueError(f'Expected {expected} raw points, got {array.shape}')
    if not np.isfinite(array).all() or (np.abs(array) > np.finfo(np.float32).max).any():
        raise ValueError('Nonfinite raw value or float32 overflow')
    return array


def carbon_shift_bins(shifts):
    """Pinned SECS cNmrDataset mapping, including Python negative indexing.

    The author computes int(shift / 300 * 512), with no clipping or use of the
    configured min_value. A shift outside the legal Python index range fails.
    """
    shifts = _numeric(shifts)
    indices = np.trunc(shifts / 300.0 * 512).astype(np.int64)
    if ((indices < -512) | (indices >= 512)).any():
        raise ValueError('Carbon chemical shift maps outside official 512 bins')
    result = np.zeros(512, dtype=np.uint8)
    result[indices] = 1
    return result


def downstream_hsqc_quality(peaks):
    """Allow the deterministic rasterizer's declared boundary clipping only.

    Pretraining keeps its stricter physical-axis exclusion unchanged.  The
    author's downstream helper and our fixed rasterizer both clip centroids to
    the image boundary, so finite, otherwise valid negative carbon shifts are
    real observations.  Check every peak after an axis violation: the strict
    helper returns at its first failure and might otherwise hide a later NaN.
    """
    reason, zero = hsqc_quality(peaks)
    if reason != 'centroid_outside_physical_axis':
        return reason, zero
    for peak in peaks:
        reason, _ = hsqc_quality([peak])
        if reason and reason != 'centroid_outside_physical_axis':
            return reason, False
    return '', False


def _completed_stage(log_text, label, count):
    count = int(count)
    lines = re.split(r'[\r\n]', log_text)
    pattern = re.compile(r'^' + re.escape(label) + r':.*100%.*\b' + str(count) + '/' + str(count) + r'\b')
    matched = [line for line in lines if pattern.search(line)]
    if not matched:
        raise ValueError(f'Reuse log does not certify complete {label}: {count}/{count}')
    return dict(expected_items=count, completed_items=count, completion_line=matched[-1])


def _finite_chunks(array, chunk_rows=1024):
    return all(np.isfinite(array[start:start+chunk_rows]).all()
               for start in range(0, len(array), chunk_rows))


def _raw_locators(data_root, profile):
    folder = Path(data_root) / 'paper_splits_v1_20261004/secs' / profile
    protocol = json.loads((folder / 'protocol.json').read_text())
    frames = []
    for split in SPLITS:
        path = folder / f'{split}.parquet'
        if sha256(path) != protocol['artifacts'][path.name]:
            raise ValueError(f'Changed reference manifest: {path}')
        frames.append(pd.read_parquet(path, columns=['smiles', 'source_file', 'row_group', 'row_offset']))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(['source_file', 'row_group', 'row_offset'], kind='stable').reset_index(drop=True)
    return frame, protocol, str(folder / 'protocol.json')


def prepare_index(data_root, ir_index, output, *, train_limit=0, evaluation_limit=0,
                  reuse_inputs=None, reuse_log=None):
    """Build a new compact input index; existing sources are strictly read-only."""
    from tqdm import tqdm

    if type(train_limit) is not int or type(evaluation_limit) is not int or min(train_limit, evaluation_limit) < 0:
        raise ValueError('Preparation limits must be nonnegative integers')
    if bool(reuse_inputs) != bool(reuse_log):
        raise ValueError('Raw input reuse requires both --reuse-inputs and --reuse-log')
    bounded = bool(train_limit or evaluation_limit)
    data_root = Path(data_root).resolve()
    ir_root = _absolute(data_root, ir_index).resolve()
    output = Path(output).resolve()
    reuse_root = Path(reuse_inputs).resolve() if reuse_inputs else None
    if reuse_root == output:
        raise ValueError('Raw input reuse must create a NEW output directory')
    output.mkdir(parents=True, exist_ok=False)
    reuse, reuse_log_text, reused_selected = None, None, None
    if reuse_root is not None:
        log_path = Path(reuse_log).resolve()
        reuse_log_text = log_path.read_text()
        for name in ('carbon_duplicates.json','carbon_selected_locators.parquet'):
            if not (reuse_root/name).is_file():
                raise ValueError('Reuse input stage is missing its final C audit: ' + name)
        reused_selected_frame = pd.read_parquet(reuse_root/'carbon_selected_locators.parquet')
        if not reused_selected_frame.smiles.is_unique:
            raise ValueError('Reuse C selected locators have duplicate exact SMILES')
        reused_selected = {row.smiles:(str(row.source_file),int(row.row_group),int(row.row_offset))
                           for row in reused_selected_frame.itertuples()}
        reuse = dict(format='secs_raw_input_stage_reuse_v1', parent=str(reuse_root),
            log_path=str(log_path), log_sha256=sha256(log_path),
            parent_had_final_provenance=(reuse_root/'provenance.json').exists(),
            policy='Hardlink H/C inputs read-only; verify all raw retained rows and selected C locators elementwise, not a sample',
            complete_stages={}, linked_arrays={}, raw_equality_counts={s:dict(h_nmr=0,c_nmr_secs=0,c_nmr=0) for s in SPLITS},
            parent_audit_sha256={name:sha256(reuse_root/name) for name in ('carbon_duplicates.json','carbon_selected_locators.parquet')})
        (output/'reused_preparation_log.txt').write_text(reuse_log_text)
    ir_provenance_path = ir_root / 'provenance.json'
    ir_provenance = json.loads(ir_provenance_path.read_text())
    if ir_provenance.get('format') != 'secs_ir_clean_retrieval_v1':
        raise ValueError('Expected the certified clean IR retrieval index')
    frames, locations, available, arrays = {}, {}, {}, {}
    original_counts = {}
    artifacts, source_hashes, checks = {}, dict(ir_provenance['source_hashes']), {}
    zero_counts = Counter()
    for split in SPLITS:
        for name in (f'{split}.parquet', f'{split}_ir.npy'):
            if sha256(ir_root / name) != ir_provenance['artifacts'][name]:
                raise ValueError(f'Existing IR artifact changed: {name}')
        frames[split] = pd.read_parquet(ir_root / f'{split}.parquet')
        original_counts[split] = len(frames[split])
        if original_counts[split] != ir_provenance['counts'][split]:
            raise ValueError('Original IR metadata count differs from its provenance')
        prefix_limit = train_limit if split == 'train' else evaluation_limit
        if prefix_limit:
            frames[split] = frames[split].iloc[:prefix_limit].copy()
        if not frames[split].smiles.is_unique:
            raise ValueError('The retained IR split must have unique exact SMILES')
        n = len(frames[split]); available[split] = np.zeros((n, 4), dtype=np.bool_)
        available[split][:, 0] = True
        ir = np.load(ir_root / f'{split}_ir.npy', mmap_mode='r')
        if ir.shape != (original_counts[split], 1600) or not np.isfinite(ir[:n]).all():
            raise ValueError('Invalid referenced IR inputs')
        for row, smiles in enumerate(frames[split].smiles):
            if smiles in locations:
                raise ValueError('Exact SMILES crosses a certified split')
            locations[smiles] = (split, row)
        arrays[split] = {}
        for name, width, dtype in (('h_nmr',10000,np.float32),('c_nmr',2048,np.float32),('c_nmr_secs',512,np.uint8)):
            target = output/f'{split}_{name}.npy'
            if reuse is not None:
                parent = reuse_root/target.name
                array = np.load(parent,mmap_mode='r',allow_pickle=False)
                if array.shape != (n,width) or array.dtype != np.dtype(dtype) or not _finite_chunks(array):
                    raise ValueError('Invalid shape/dtype/nonfinite parent array: ' + str(parent))
                parent_sha = sha256(parent)
                os.link(parent,target)
                if (target.stat().st_ino,target.stat().st_dev) != (parent.stat().st_ino,parent.stat().st_dev):
                    raise ValueError('Input reuse did not produce a hardlink')
                arrays[split][name] = np.load(target,mmap_mode='r',allow_pickle=False)
                reuse['linked_arrays'][target.name] = dict(parent=str(parent),sha256=parent_sha,shape=list(array.shape),
                    dtype=str(array.dtype),bytes=parent.stat().st_size,full_finite_check=True,read_only_mapping=True)
            else:
                arrays[split][name] = np.lib.format.open_memmap(target,mode='w+',dtype=dtype,shape=(n,width))
                # Real zero observations remain distinct from unavailable rows.
                arrays[split][name][:] = 0
        if reuse is not None:
            label=f'{split} H/SECS-C'
            reuse['complete_stages'][label]=_completed_stage(reuse_log_text,label,frames[split].source_file.nunique())
    del ir
    checked_sources = set()

    def verify_source(path, expected):
        path = str(path)
        if path in source_hashes and source_hashes[path] != expected:
            raise ValueError(f'Conflicting source provenance: {path}')
        source_hashes[path] = expected
        if path not in checked_sources:
            if sha256(path) != expected:
                raise ValueError(f'Raw source changed: {path}')
            checked_sources.add(path)

    for split, frame in frames.items():
        for path, selected in tqdm(list(frame.groupby('source_file', sort=False)), desc=f'{split} H/SECS-C'):
            verify_source(path, ir_provenance['source_hashes'][path])
            pf = pq.ParquetFile(path)
            for rg, rows in selected.groupby('row_group', sort=False):
                table = pf.read_row_group(int(rg), columns=['smiles', 'h_nmr', 'c_nmr'])
                for position, offset, smiles in zip(rows.index, rows.row_offset, rows.smiles):
                    offset = int(offset)
                    if table['smiles'][offset].as_py() != smiles:
                        raise ValueError('H/C raw source identity mismatch')
                    h = _numeric(table['h_nmr'][offset], 10000)
                    c = carbon_shift_bins(table['c_nmr'][offset])
                    if reuse is not None:
                        if not np.array_equal(arrays[split]['h_nmr'][position],h.astype(np.float32)):
                            raise ValueError(f'Reused H input differs from raw row: {split}/{position}/{smiles}')
                        if not np.array_equal(arrays[split]['c_nmr_secs'][position],c):
                            raise ValueError(f'Reused SECS C input differs from raw shifts: {split}/{position}/{smiles}')
                        reuse['raw_equality_counts'][split]['h_nmr'] += 1
                        reuse['raw_equality_counts'][split]['c_nmr_secs'] += 1
                    else:
                        arrays[split]['h_nmr'][position] = h
                        arrays[split]['c_nmr_secs'][position] = c
                    available[split][position, 1] = True
                    zero_counts[f'{split}/h_nmr'] += not np.any(h)
                    zero_counts[f'{split}/c_nmr_secs'] += not np.any(c)
    raw_carbon, carbon_protocol, carbon_protocol_path = _raw_locators(data_root, 'simulated_raw-cnmr')
    raw_carbon = raw_carbon[raw_carbon.smiles.isin(locations)].copy()
    if reuse is not None:
        reuse['complete_stages']['JEPA C vectors']=_completed_stage(reuse_log_text,'JEPA C vectors',raw_carbon.source_file.nunique())
    duplicate_sizes = raw_carbon.groupby('smiles', sort=False).size()
    duplicate_names = set(duplicate_sizes[duplicate_sizes > 1].index)
    duplicate_reference, duplicate_reports = {}, {}
    pretraining_index = data_root / 'secs_unimol_dreams_v1_20261007/paired_index/index.sqlite'
    if sha256(pretraining_index) != ir_provenance['pretraining_index_sha256']:
        raise ValueError('Pretraining index differs from the IR exclusion audit')
    with sqlite3.connect(f'file:{pretraining_index}?mode=ro', uri=True) as db:
        preferred = {smiles: (str(data_root/'secs'/path), int(rg), int(offset))
                     for smiles, path, rg, offset in db.execute(
                         'SELECT m.smiles,s.path,o.row_group,o.row_offset FROM observations o '
                         'JOIN molecules m ON m.id=o.id JOIN sources s ON s.number=o.source WHERE o.modality="c_nmr"')}
    selected_carbon = {}; preferred_used = 0
    for path, selected in tqdm(list(raw_carbon.groupby('source_file', sort=False)), desc='JEPA C vectors'):
        verify_source(path, carbon_protocol['source_hashes'][path])
        pf = pq.ParquetFile(path)
        for rg, rows in selected.groupby('row_group', sort=False):
            table = pf.read_row_group(int(rg), columns=['smiles', 'c_nmr'])
            for row in rows.itertuples():
                offset = int(row.row_offset); smiles = row.smiles
                if table['smiles'][offset].as_py() != smiles:
                    raise ValueError('Raw C identity mismatch')
                values = _numeric(table['c_nmr'][offset], 2048)
                locator = (str(path), int(rg), offset)
                if reuse is not None and locator == reused_selected.get(smiles):
                    split, position = locations[smiles]
                    if not np.array_equal(arrays[split]['c_nmr'][position],values.astype(np.float32)):
                        raise ValueError(f'Reused JEPA C input differs from selected raw row: {split}/{position}/{smiles}')
                    reuse['raw_equality_counts'][split]['c_nmr'] += 1
                if smiles in duplicate_names:
                    if smiles not in duplicate_reference:
                        duplicate_reference[smiles] = values.astype(np.float64, copy=True)
                        duplicate_reports[smiles] = dict(observations=0, conflicting_observations=0, max_absolute_difference=0.0)
                    report = duplicate_reports[smiles]; report['observations'] += 1
                    delta = float(np.max(np.abs(values - duplicate_reference[smiles])))
                    report['max_absolute_difference'] = max(report['max_absolute_difference'], delta)
                    report['conflicting_observations'] += int(delta != 0)
                take = smiles not in selected_carbon or locator == preferred.get(smiles)
                if take:
                    split, position = locations[smiles]
                    if reuse is None:
                        arrays[split]['c_nmr'][position] = values
                    available[split][position, 2] = True
                    selected_carbon[smiles] = locator
    for smiles, locator in selected_carbon.items():
        if locator == preferred.get(smiles): preferred_used += 1
    if reuse is not None and selected_carbon != reused_selected:
        raise ValueError('Rebuilt exact C selected-source mapping differs from the reused completed stage')
    for split in SPLITS:
        valid_rows = available[split][:, 2]
        if reuse is not None:
            expected=dict(h_nmr=len(frames[split]),c_nmr_secs=len(frames[split]),c_nmr=int(valid_rows.sum()))
            if reuse['raw_equality_counts'][split] != expected:
                raise ValueError('Reused input full raw-row comparison is incomplete: ' + split)
            if np.any(arrays[split]['c_nmr'][~valid_rows]):
                raise ValueError('Unavailable reused C rows are not the original explicit placeholder zeros')
        zero_counts[f'{split}/c_nmr'] = int(np.sum(~np.any(arrays[split]['c_nmr'][valid_rows], axis=1)))
    _write(output/'carbon_duplicates.json', dict(policy='Prefer existing certified pretraining locator; otherwise lexicographic source/row-group/offset first',
        duplicate_smiles=len(duplicate_reports), preferred_pretraining_locators_used=preferred_used,
        conflicting_smiles=sum(v['conflicting_observations'] > 0 for v in duplicate_reports.values()), records=duplicate_reports))
    chosen = pd.DataFrame([dict(smiles=s, source_file=l[0], row_group=l[1], row_offset=l[2]) for s,l in selected_carbon.items()])
    chosen.to_parquet(output/'carbon_selected_locators.parquet', index=False)
    if reuse is not None:
        if json.loads((reuse_root/'carbon_duplicates.json').read_text()) != json.loads((output/'carbon_duplicates.json').read_text()):
            raise ValueError('Recomputed C duplicate/conflict audit differs from reused stage')
        reuse['carbon_selected_mapping_rebuilt_identically'] = True
        reuse['carbon_duplicate_report_rebuilt_identically'] = True
        _write(output/'resume_provenance.json',dict(**reuse,status='H_C_full_raw_revalidation_pass'))
    del raw_carbon, preferred, selected_carbon, duplicate_reference

    raw_hsqc, hsqc_protocol, hsqc_protocol_path = _raw_locators(data_root, 'simulated_hsqc')
    raw_hsqc = raw_hsqc[raw_hsqc.smiles.isin(locations)].copy()
    if not raw_hsqc.smiles.is_unique:
        raise ValueError('Unexpected duplicate raw HSQC exact SMILES')
    counts = {s: np.zeros(len(frames[s]), dtype=np.int64) for s in SPLITS}
    axis_counts = {s:dict(molecules=0,peaks=0,observed_empty=0,observed_rows=0) for s in SPLITS}
    axis_rows = []
    # Two passes keep only one sparse row group in memory; no dense disk copy.
    for path, selected in tqdm(list(raw_hsqc.groupby('source_file', sort=False)), desc='HSQC audit/count'):
        verify_source(path, hsqc_protocol['source_hashes'][path]); pf = pq.ParquetFile(path)
        for rg, rows in selected.groupby('row_group', sort=False):
            table = pf.read_row_group(int(rg), columns=['smiles','hsqc'])
            for row in rows.itertuples():
                offset = int(row.row_offset); smiles = row.smiles
                if table['smiles'][offset].as_py() != smiles: raise ValueError('HSQC raw identity mismatch')
                peaks = table['hsqc'][offset].as_py(); reason, zero = downstream_hsqc_quality(peaks)
                if reason: raise ValueError(f'Invalid raw HSQC {smiles}: {reason}')
                split, position = locations[smiles]; counts[split][position] = len(peaks)
                available[split][position, 3] = True; zero_counts[f'{split}/hsqc'] += zero
                clipped = [peak for peak in peaks if not (-2. <= float(peak['1H_centroid']) <= 10.
                           and 0. <= float(peak['13C_centroid']) <= 300.)]
                axis_counts[split]['observed_rows'] += 1
                axis_counts[split]['observed_empty'] += int(zero)
                if clipped:
                    axis_counts[split]['molecules'] += 1; axis_counts[split]['peaks'] += len(clipped)
                    axis_rows.append(dict(split=split,smiles=smiles,record_id=frames[split].iloc[position].record_id,
                        source_file=str(path),row_group=int(rg),row_offset=offset,clipped_peaks=clipped,
                        policy='Retain finite peak and clip its center to the fixed image boundary; not missing or discarded'))

    axis_audit=dict(policy='finite_valid_peak_boundary_clip_v1',
        strict_pretraining_quality_unchanged=True, h_range=[-2.,10.],c_range=[0.,300.],
        handling='Both published generate_hsqc_matrix and existing deterministic rasterize_hsqc_peaks use np.clip on centroid pixel positions; preserve peaks and original fields',
        counts=axis_counts,records=axis_rows,observed_empty_is_available=True,
        invalid_numeric_bounds_or_intensity='raise; never convert to missing/zero',
        evaluation_rows_discarded=0)
    _write(output/'hsqc_axis_clipping.json',axis_audit)
    offsets = {}; peaks_output = {}
    for split in SPLITS:
        offsets[split] = np.r_[np.int64(0), np.cumsum(counts[split], dtype=np.int64)]
        np.save(output/f'{split}_hsqc_offsets.npy', offsets[split], allow_pickle=False)
        peaks_output[split] = np.lib.format.open_memmap(output/f'{split}_hsqc_peaks.npy',mode='w+',
            dtype=np.float64, shape=(int(offsets[split][-1]), len(HSQC_FIELDS)))
    for path, selected in tqdm(list(raw_hsqc.groupby('source_file', sort=False)), desc='HSQC sparse inputs'):
        pf = pq.ParquetFile(path)
        for rg, rows in selected.groupby('row_group', sort=False):
            table = pf.read_row_group(int(rg), columns=['hsqc'])
            for row in rows.itertuples():
                split, position = locations[row.smiles]
                start, end = offsets[split][position:position+2]
                peaks = table['hsqc'][int(row.row_offset)].as_py()
                if peaks: peaks_output[split][start:end] = [[p[k] for k in HSQC_FIELDS] for p in peaks]
    for split in SPLITS:
        if reuse is None:
            for array in arrays[split].values(): array.flush()
        peaks_output[split].flush()
        np.save(output/f'{split}_availability.npy', available[split], allow_pickle=False)
        if split != 'train' and not available[split].all():
            raise ValueError(f'Incomplete public {split} spectral coverage')
        missing = frames[split][~available[split].all(axis=1)].copy()
        for i, name in enumerate(MODALITIES): missing[f'available_{name}'] = available[split][~available[split].all(axis=1), i]
        missing.to_parquet(output/f'{split}_missing_inputs.parquet', index=False)
        checks[split] = dict(rows=len(frames[split]), available={m:int(available[split][:,i].sum()) for i,m in enumerate(MODALITIES)},
            all_four_available=int(available[split].all(axis=1).sum()), candidates=len(frames[split]))
    for path in sorted(output.iterdir()): artifacts[path.name] = sha256(path)
    if reuse is not None:
        for name, receipt in reuse['linked_arrays'].items():
            if artifacts[name] != receipt['sha256'] or sha256(receipt['parent']) != receipt['sha256']:
                raise ValueError('Read-only reused array changed during preparation: ' + name)
        if sha256(reuse['log_path']) != reuse['log_sha256']:
            raise ValueError('Completed reuse stage log changed during preparation')
        for name, expected in reuse['parent_audit_sha256'].items():
            if sha256(reuse_root/name) != expected:
                raise ValueError('Original C audit changed during preparation: ' + name)
        reuse['status']='complete_full_raw_revalidation_and_parent_SHA_pass'
        reuse['original_split_provenance_sha256']=sha256(ir_provenance_path)
        reuse['source_hashes']=source_hashes
        _write(output/'resume_provenance.json',reuse)
        artifacts['resume_provenance.json']=sha256(output/'resume_provenance.json')
    _write(output/'provenance.json', dict(format=FORMAT, ir_index=str(ir_root), ir_provenance_sha256=sha256(ir_provenance_path),
        ir_artifacts=ir_provenance['artifacts'], conformers='Referenced existing IR conformers.sqlite; no copies or recomputation',
        counts=checks, original_counts=original_counts, bounded_preparation=bounded,
        preparation_limits=dict(train=train_limit,evaluation=evaluation_limit),
        preparation_scope='First retained clean rows only; bounded diagnostic inputs are not a performance benchmark' if bounded else 'Complete retained clean IR rows',
        availability_columns=list(MODALITIES), hsqc_fields=list(HSQC_FIELDS),
        zero_signal_observations=dict(zero_counts), source_hashes=source_hashes,
        pretraining_index_sha256=ir_provenance['pretraining_index_sha256'],
        pretraining_eval_overlap=ir_provenance['pretraining_eval_overlap'],
        reference_protocols={carbon_protocol_path:sha256(carbon_protocol_path), hsqc_protocol_path:sha256(hsqc_protocol_path)},
        split_policy='Use unchanged clean IR assignments; raw-C/HSQC join exact SMILES across source partitions; keep all validation/test candidates',
        missing_policy='Filter unavailable train rows per requested modality identically in both arms; unavailable is distinct from observed zero',
        c_nmr_policy='JEPA uses raw-cnmr 2048 continuous vector; SECS uses source data/c_nmr shift list with int(shift/300*512) binary mapping',
        hsqc_policy='Float64 seven-field sparse peaks; deterministic existing rasterize_hsqc_peaks(resolution=512,augment=False); finite valid off-axis centroids clipped to image boundary as in author helper, never removed',
        axis_clipping_counts=axis_counts,hsqc_axis_audit_sha256=artifacts['hsqc_axis_clipping.json'],
        raw_input_stage_reuse=None if reuse is None else dict(parent=str(reuse_root),
            audit_sha256=artifacts['resume_provenance.json'],validation='complete raw-row equality, source/split SHA, C choice/duplicates, complete log stages, full array finite/shape/SHA',
            parent_arrays_written=False,storage='same-filesystem hardlinks mapped read-only'),
        learned_embedding_cache=False, artifacts=artifacts))
    print(json.dumps(dict(output=str(output),counts=checks,status='complete'), indent=2), flush=True)


class SpectrumDataset(Dataset):
    """Return structure input, unnormalized raw spectral input, retained row ID."""
    def __init__(self, config, split, group, modality, limit=0):
        if split not in SPLITS or modality not in MODALITIES: raise ValueError((split,modality))
        if group not in ('secs','official','unimol','jepa'): raise ValueError(group)
        self.root = _absolute(config['data_root'],config['input_index'])
        self.provenance = json.loads((self.root/'provenance.json').read_text())
        validate_input_provenance(config, self.provenance, group=group, modality=modality)
        self.ir_root = Path(self.provenance['ir_index'])
        configured_ir = _absolute(config['data_root'],config.get('ir_index',self.ir_root)).resolve()
        if configured_ir != self.ir_root.resolve(): raise ValueError('Configured IR index differs from prepared provenance')
        self.split,self.group,self.modality = split,group,modality
        if sha256(self.ir_root/'provenance.json') != self.provenance['ir_provenance_sha256']:
            raise ValueError('Original IR provenance changed')
        metadata_path=self.ir_root/f'{split}.parquet'
        if sha256(metadata_path) != self.provenance['ir_artifacts'][metadata_path.name]:
            raise ValueError('Original IR split metadata changed')
        self.frame = pd.read_parquet(metadata_path)
        original_count=self.provenance.get('original_counts',{}).get(split,len(self.frame))
        prepared_count=int(self.provenance['counts'][split]['rows'])
        if len(self.frame) != original_count or not 0 < prepared_count <= original_count:
            raise ValueError('Prepared input counts differ from original IR rows')
        if prepared_count != original_count and not self.provenance.get('bounded_preparation',False):
            raise ValueError('Truncated input index is not declared bounded')
        self.frame=self.frame.iloc[:prepared_count].copy()
        if config.get('c_nmr_representation') == BINARY_REPRESENTATION:
            suffix = 'common' if config.get('availability_profile', 'common_legacy') == 'common_legacy' else 'shift'
            availability_path = self.root/f'{split}_availability_{suffix}.npy'
        else:
            availability_path = self.root/f'{split}_availability.npy'
        availability = np.load(availability_path,mmap_mode='r')
        if availability.shape != (prepared_count,len(MODALITIES)):
            raise ValueError('Availability mask shape differs from prepared input rows')
        valid = np.asarray(availability[:,MODALITIES.index(modality)])
        if split != 'train' and not valid.all(): raise ValueError('Incomplete held-out inputs')
        self.positions = np.flatnonzero(valid)
        if limit: self.positions = self.positions[:limit]
        self.frame = self.frame.iloc[self.positions].reset_index(drop=True)
        if modality == 'ir': self.values=np.load(self.ir_root/f'{split}_ir.npy',mmap_mode='r')
        elif modality == 'hsqc':
            self.offsets=np.load(self.root/f'{split}_hsqc_offsets.npy',mmap_mode='r')
            self.values=np.load(self.root/f'{split}_hsqc_peaks.npy',mmap_mode='r')
        else:
            if modality == 'c_nmr' and config.get('c_nmr_representation') == BINARY_REPRESENTATION:
                suffix = 'c_nmr_binary'
            else:
                suffix = 'c_nmr_secs' if modality=='c_nmr' and group in ('secs','official') else modality
            self.values=np.load(self.root/f'{split}_{suffix}.npy',mmap_mode='r')
            if modality == 'c_nmr' and config.get('c_nmr_representation') == BINARY_REPRESENTATION:
                if self.values.shape != (prepared_count, 512) or self.values.dtype != np.uint8:
                    raise ValueError('Certified carbon binary array shape/dtype differs')
        self.connection=None; self.pid=None

    def __len__(self): return len(self.frame)

    def __getstate__(self):
        state=self.__dict__.copy(); state.update(connection=None,pid=None); return state

    def __getitem__(self,index):
        row=self.frame.iloc[index]; mol=row.smiles; position=int(self.positions[index])
        if self.group in ('unimol','jepa'):
            if self.pid != os.getpid():
                if self.connection is not None: self.connection.close()
                self.connection=sqlite3.connect(f'file:{self.ir_root}/conformers.sqlite?mode=ro',uri=True)
                self.pid=os.getpid()
            found=self.connection.execute('SELECT payload FROM conformers WHERE smiles=?',(mol,)).fetchone()
            if found is None: raise ValueError(f'Missing structure input: {row.record_id}')
            mol=conformer_input(found[0])
        if self.modality=='hsqc':
            start,end=self.offsets[position:position+2]
            peaks=[dict(zip(HSQC_FIELDS,p)) for p in self.values[start:end]]
            values=rasterize_hsqc_peaks(peaks,resolution=512,augment=False)
        else: values=np.asarray(self.values[position],dtype=np.float32).copy()
        if not np.isfinite(values).all(): raise ValueError('Prepared spectral input became nonfinite')
        return mol,values,index
