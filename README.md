# Unifying molecular spectrum simulation and structure elucidation in a predictive latent space

![SpectJEPA model architecture (Figure 1)](assets/figure1.png)

Minimal implementation of **SpectJEPA** accompanying the paper.

SpectJEPA is a bidirectional molecular–spectral foundation model based on a
dual-task **J**oint **E**mbedding **P**redictive **A**rchitecture. SpectJEPA
co-grounds 3D molecular conformations and heterogeneous analytical
spectroscopies (tandem MS/MS, infrared, ¹H NMR, ¹³C NMR and 2D ¹H–¹³C HSQC)
within a shared 512-dimensional predictive latent space without raw waveform
reconstruction or negative pairs, combining amplitude-budgeted peak-cluster
intra-modal latent prediction (Task A) with three-state missingness-aware
cross-modal latent regression and Sketch-based Isotropic Gaussian
Regularization (Task B). The resulting representations unify millisecond
forward spectrum simulation across seven analytical modalities with inverse
structure retrieval, closed-loop forward physical verification, library-free
*de novo* molecular evolution and automated spectral repository auditing.

This package includes six-modality dual-task pretraining, forward spectrum
simulation heads (including gauge-stabilized E(3)-equivariant Hessian and
polarizability-derivative Raman normal-mode synthesis), single- and
15-combination multimodal structure retrieval, closed-loop GraphGA *de novo*
elucidation and zero-shot 3D atom-to-peak counterfactual attribution.

The public model name is SpectJEPA and the installation distribution is
`spect_jepa`. The Python namespace `spect_vae.dual_jepa`, the
`SPECT_DATA_ROOT` and `SECS_ROOT` environment variables and the existing
configuration format identifiers are retained for compatibility with the
original implementation and stored checkpoints. Commands below use these
unchanged technical names. Model architecture, training objectives and
numerical hyperparameters are unchanged by the naming update.

## Installation

Use Python 3.12 (or >= 3.10) on Linux. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

The package declares the dependency versions used for verification, including
PyTorch 2.8.0, RDKit 2024.09.4 and `e3nn==0.4.4`. PyTorch selects CPU execution
when CUDA is unavailable; the full pretraining and benchmark configurations are
intended for CUDA GPUs.

Check the installation without downloading any datasets:

```bash
python scripts/smoke_spectjepa.py
```

This runs amplitude-budgeted peak-cluster masking, one optimizer step and EMA
teacher update of the six-modality `DualJEPA` model (exercising Task A, Task B
with observed, hidden and missing modality states, `SIGReg` and conditional
MS/MS forward decoding), 64-bit E(3)-equivariant Raman normal-mode
diagonalization, zero-shot 3D atom-to-peak counterfactual attribution and
closed-loop GraphGA molecular evolution on synthetic examples using CPU. It
uses a compact 64-dimensional model to keep the check fast and self-contained.
Synthetic spectra in this check are arbitrary and carry no experimental
interpretation.

## Paths

Run the following in this directory, including when the package is installed as
a wheel. None of the commands depend on the authors' workstation paths.

```bash
export SPECT_DATA_ROOT="$PWD/data"
export SECS_ROOT="$PWD/data/secs"
export SPECTJEPA_CHECKPOINT="$PWD/results/pretrain_6mod/checkpoint_best.pt"
```

Data and pretrained weights are not bundled. Always specify a fresh `--output`
directory for each independent training or evaluation run.

## Full-model pretraining

Model and dual-task optimization parameters (15-layer 3D Uni-Mol conformation
encoder, 7-layer Fourier-peak MS/MS transformer, modality-native IR, ¹H NMR,
¹³C NMR and 2D HSQC encoders, 50% visible signal-energy peak-cluster masking,
four-block three-state Cross-Modal Transformer and 1,024-slice `SIGReg`) are
defined in [configs/pretrain_spectjepa_6mod.yaml](configs/pretrain_spectjepa_6mod.yaml).

Single-process execution:

```bash
python scripts/train_dual_jepa.py \
  --config configs/pretrain_spectjepa_6mod.yaml \
  --output results/pretrain_6mod
```

Multi-GPU distributed execution (four GPUs with `batch_size: 32` per rank for a
global batch size of 128 molecules):

```bash
torchrun --standalone --nproc_per_node=4 scripts/train_dual_jepa.py \
  --config configs/pretrain_spectjepa_6mod.yaml \
  --output results/pretrain_6mod
```

## Forward spectrum simulation

Forward heads attach to the pretrained 3D molecular backbone and select
checkpoints strictly on validation loss:

1. **Vibrational and NMR direct heads (IR, ¹H NMR, ¹³C NMR and 2D HSQC)** —
   parameters in [configs/forward_ir_nmr_hsqc.yaml](configs/forward_ir_nmr_hsqc.yaml):

   ```bash
   python scripts/train_forward_spectra.py \
     --config configs/forward_ir_nmr_hsqc.yaml \
     --output results/forward_ir_nmr_hsqc
   ```

2. **Unseen-regime UV–Vis electronic absorption** — parameters in
   [configs/forward_uv_vis_qm9s.yaml](configs/forward_uv_vis_qm9s.yaml):

   ```bash
   python scripts/train_detanet_aligned_uv.py \
     --config configs/forward_uv_vis_qm9s.yaml \
     --output results/forward_uv_vis
   ```

3. **Gauge-stabilized E(3)-equivariant Hessian and Raman normal-mode synthesis** —
   parameters in [configs/forward_raman_e3_tensor.yaml](configs/forward_raman_e3_tensor.yaml):

   ```bash
   python scripts/train_raman_tensor.py \
     --config configs/forward_raman_e3_tensor.yaml \
     --output results/forward_raman_e3
   python scripts/evaluate_raman_tensor_test.py --help
   ```

4. **Collision-energy-conditioned tandem MS/MS simulation** — parameters in
   [configs/forward_msms_nist.yaml](configs/forward_msms_nist.yaml):

   ```bash
   python scripts/train_dual_jepa.py \
     --config configs/forward_msms_nist.yaml \
     --output results/forward_msms
   python scripts/predict_dual_jepa_spectra.py --help
   ```

## Multimodal retrieval, closed-loop GraphGA and atom–peak attribution

1. **Unconstrained single- and 15-combination multimodal structure retrieval** —
   parameters in [configs/retrieval_ir_secs.yaml](configs/retrieval_ir_secs.yaml),
   [configs/retrieval_nmr_hsqc_secs.yaml](configs/retrieval_nmr_hsqc_secs.yaml)
   and [configs/retrieval_msms_canopus.yaml](configs/retrieval_msms_canopus.yaml):

   ```bash
   python scripts/train_secs_ir_retrieval.py \
     --config configs/retrieval_ir_secs.yaml \
     --output results/retrieval_ir
   python scripts/train_secs_spectra_retrieval.py \
     --config configs/retrieval_nmr_hsqc_secs.yaml \
     --output results/retrieval_nmr_hsqc
   python scripts/evaluate_secs_score_fusion_15combos.py --help
   ```

2. **Library-free closed-loop GraphGA *de novo* molecular elucidation** (evolves
   molecular topologies from distant seeds with on-the-fly RDKit `ETKDGv3` 3D
   conformers and forward ¹³C NMR verification):

   ```bash
   python scripts/run_closed_loop_graphga.py \
     --retriever-ckpt /path/to/cnmr_retriever.pt \
     --forward-ckpt /path/to/cnmr_forward.pt \
     --formula C14H11FN2 \
     --shifts-ppm 112.4 115.8 117.2 124.9 128.6 130.1 134.5 144.2 146.0 162.8 \
     --seeds "Fc1ccccc1" "c1ccc2ncccc2c1"
   ```

3. **Zero-shot single-molecule 3D atom-to-peak counterfactual attribution**:

   ```bash
   python scripts/run_atom_peak_attribution.py \
     --jepa-ckpt "$SPECTJEPA_CHECKPOINT" \
     --smiles "COc1cccc(C(=O)c2ccc(C)cc2)c1" \
     --shifts-ppm 21.6 55.4 114.2 119.1 122.8 129.0 130.3 135.1 139.0 143.2 159.6 196.3
   ```

These entrypoints and configurations provide runnable reference examples of the
core methodology rather than an exhaustive sweep over every benchmark variant
reported in the manuscript.

## Package layout

```text
assets/                     Framework architecture figure (Figure 1)
configs/                    Six-modality pretraining, forward simulation and retrieval configurations
scripts/                    Training, evaluation, closed-loop GraphGA, attribution and smoke entrypoints
src/spect_vae/dual_jepa/    Encoders, dual-task JEPA objective, SIGReg, E(3) Raman synthesis, retrieval and GraphGA
```

The source package contains no ablation queue launchers, figure-plotting
scripts, benchmark result tables, training logs, pretrained checkpoints or
manuscript files.
