#!/usr/bin/env python3
"""Self-contained minimal verification suite exercising all core methodological pillars of SpectJEPA.

Runs on CPU or GPU in <10 seconds with zero external datasets or network downloads:
  1. Six-modality DualJEPA backbone (3D Uni-Mol + DreaMS MS/MS + IR + 1H NMR + 13C NMR + 2D HSQC),
     amplitude-budgeted peak-cluster Task A (stop-grad EMA), three-state [Visible/Hidden/Missing]
     cross-modal Task B (un-detached online squared-L2 + MS instrument conditioning + SIGReg),
     optimizer step, and EMA update.
  2. Forward MS/MS generation head & gauge-stabilized E(3)-equivariant Hessian + polarizability-
     derivative Raman normal-mode eigensynthesis (verifying 100% real non-negative frequencies).
  3. Zero-shot 3D atom-to-peak counterfactual attribution via DualJEPA.predict_cross.
  4. Library-free closed-loop GraphGA chemical evolution operators & 3D conformer scoring.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

from types import SimpleNamespace
import warnings
import numpy as np
from rdkit import Chem
import torch

from spect_vae.dual_jepa.atom_peak_attribution import compute_atom_by_cnmr_peak_attribution
from spect_vae.dual_jepa.graph_ga import (
    FastConformerBank,
    run_closed_loop_graphga,
    shifts_to_bin512,
)
from spect_vae.dual_jepa.masking import sample_local_with_diagnostics, validate_local_mask_policy
from spect_vae.dual_jepa.model import DualJEPA
from spect_vae.dual_jepa.objective import Objective
from spect_vae.dual_jepa.raman_physical_synthesis import simulate_raman
from spect_vae.dual_jepa.raman_tensor_models import RamanTensorModel
from spect_vae.dual_jepa.secs_paired import MS_CONDITIONS, ms_condition_vector


def build_tiny_6mod_config() -> dict:
    return {
        "width": 32,
        "latent": 64,
        "heads": 4,
        "layers": 1,
        "local_layers": 1,
        "cross_layers": 2,
        "dropout": 0.0,
        "cross_conditioning": "ms_known_v1",
        "encoder_configs": {
            "molecule": {
                "kind": "unimol_v1",
                "width": 64,
                "layers": 2,
                "heads": 4,
                "ffn_dim": 128,
                "dropout": 0.0,
                "global_adapter": "mlp_v1",
            },
            "ms": {
                "kind": "dreams_pretrained_v1",
                "precision_policy": "local_fp32_v1",
                "width": 64,
                "layers": 2,
                "heads": 4,
                "ffn_dim": 256,
                "fourier_dim": 60,
                "peak_dim": 4,
                "fourier_hidden": 64,
                "fourier_depth": 2,
                "native_max_peaks": 16,
                "global_adapter": "mlp_v1",
            },
            "ir": {"kind": "secs_ir", "width": 32, "heads": 1, "layers": 4, "ir_channels": [16, 16, 32, 32], "ir_hidden": 64, "native_latent": 64},
            "h_nmr": {"kind": "secs_h_nmr", "width": 64, "heads": 4, "layers": 4, "channels": [16, 16, 32, 32, 64], "blocks": [1, 1, 1, 1], "native_latent": 64},
            "c_nmr": {"kind": "secs_c_nmr", "width": 32, "heads": 1, "layers": 2, "input_bins": 512, "native_latent": 64},
            "hsqc": {"kind": "secs_hsqc", "width": 64, "heads": 4, "layers": 4, "channels": [16, 16, 32, 32, 64], "blocks": [1, 1, 1, 1], "native_latent": 64},
        },
        "modalities": {
            "molecule": {"max_atoms": 64, "representation": "unimol_v1_no_h"},
            "ms": {"mz_scale": 1000.0, "max_peaks": 16},
            "ir": {"input": {"kind": "vector", "input_length": 1600}, "tokens": 100, "span": 16},
            "h_nmr": {"input": {"kind": "vector", "input_length": 512}, "tokens": 32, "span": 32},
            "c_nmr": {"input": {"kind": "vector", "input_length": 512}, "tokens": 128, "span": 2, "representation": "secs_shift_binary512_v1"},
            "hsqc": {"input": {"kind": "hsqc_peaks", "hsqc_resolution": 64}, "token_grid": 4, "patch": 16},
        },
        "generation": {
            "ms": {
                "shape": [1001],
                "axis": [0.0, 1000.0],
                "unit": "m/z",
                "normalization": "massformer_log10over3_l1",
                "loss": "massformer_cosine",
                "evaluation_normalization": "sqrt_max",
                "decoder": {
                    "kind": "massformer_neims_v1",
                    "width": 64,
                    "layers": 2,
                    "dropout": 0.1,
                    "precursor_offset": 0,
                    "output_normalization": "l1",
                },
            }
        },
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    # 1. Amplitude-budgeted peak-cluster masking verification (>=50% signal energy retained)
    sparse_c = np.zeros(512, dtype=np.float32)
    for b_idx in (40, 120, 210, 290, 340):
        sparse_c[b_idx] = 1.0
    policy = validate_local_mask_policy(
        "c_nmr",
        {
            "kind": "peak_cluster_budget_v1",
            "signal_threshold": 0.05,
            "group_gap_bins": 0,
            "protect_bins": 0,
            "jitter_bins": 1,
            "min_region_bins": 4,
            "min_visible_groups": 1,
            "min_visible_signal_fraction": 0.5,
            "max_attempts": 24,
        },
    )
    c_batch = torch.from_numpy(np.stack([sparse_c, np.roll(sparse_c, 8)]))[:, None, :]
    cmask, celig, cdiag = sample_local_with_diagnostics(
        "c_nmr",
        {"values": c_batch},
        0.30,
        {"input": {"kind": "vector", "input_length": 512}, "tokens": 128, "span": 2},
        policy=policy,
    )
    vis_frac = float(cdiag["visible_signal_fraction"][celig].min())
    assert bool(celig.all()) and vis_frac >= 0.5
    print(f"[1/5] Peak-cluster mask OK (min visible signal fraction = {vis_frac:.2f} >= 0.50)")

    # 2. Six-modality DualJEPA Task A + Task B + SIGReg + MS forward + EMA step
    mcfg = build_tiny_6mod_config()
    model = DualJEPA(mcfg).to(device)
    tcfg = {
        "a_weight": 0.3,
        "b_weight": 1.0,
        "reg_weight": 0.7,
        "sigreg_slices": 64,
        "sigreg_seed": 1234,
        "retrieval_weight": 0.0,
        "generation_weight": 1.0,
        "clean_encoder_mode": "eval_with_grad_v1",
        "context_weights": [1, 1, 0, 0],
        "local_mask_policies": {"c_nmr": policy},
    }
    objective = Objective(model, tcfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    conf_bank = FastConformerBank(workers=2)
    smis = ["COc1cccc(C(=O)c2ccc(C)cc2)c1", "Cc1ccc(C#N)cc1F"]
    conf_bank.ensure(smis)
    mol_batch = conf_bank.collate(smis)

    b = 2
    ms_cond = torch.from_numpy(np.repeat(ms_condition_vector(MS_CONDITIONS[1])[None, :], b, axis=0)).float()
    ms_cond[:, 0] = torch.tensor([227.1, 136.1], dtype=torch.float32)  # Known precursor m/z
    ms_cond[:, 1] = 1.0  # Precursor-known flag
    batch = {
        "inputs": {
            "molecule": mol_batch,
            "ms": {
                "mz": torch.tensor([[105.0, 135.0, 227.1, 0.0], [118.0, 136.1, 0.0, 0.0]], dtype=torch.float32),
                "intensity": torch.tensor([[0.6, 0.9, 1.1, 0.0], [0.8, 1.1, 0.0, 0.0]], dtype=torch.float32),
                "valid": torch.tensor([[True, True, True, False], [True, True, False, False]]),
                "conditions": ms_cond,
            },
            "ir": {"values": torch.rand(b, 1, 1600)},
            "h_nmr": {"values": torch.rand(1, 1, 512)},  # Only present for sample 0 (sample 1 is Missing [Ø])
            "c_nmr": {"values": c_batch},
            "hsqc": {"values": torch.rand(1, 1, 64, 64)},  # Only present for sample 0 (sample 1 is Missing [Ø])
        },
        "available": torch.tensor(
            [
                [True, True, True, True, True, True],
                [True, True, True, False, True, False],  # Exercises natively Missing [Ø] slots!
            ]
        ),
        "group_ids": torch.tensor([0, 1], dtype=torch.long),
        "conditions": {"ms": ms_cond},
        "targets": {"ms": torch.softmax(torch.randn(b, 128), dim=-1)},
        "target_available": {"ms": torch.tensor([True, True])},
    }
    opt.zero_grad()
    loss, metrics = objective(batch)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    opt.step()
    ema_before = next(model.teacher["molecule"].parameters()).detach().clone()
    model.update_teacher(0.99)
    ema_after = next(model.teacher["molecule"].parameters()).detach()
    assert not torch.allclose(ema_before, ema_after), "EMA teacher failed to update after optimizer step"
    print(f"[2/5] Six-modality DualJEPA Task A + Task B + SIGReg + MS forward + EMA step OK (loss = {float(loss.detach()):.4f})")

    # 3. E(3)-equivariant Hessian & polarizability-derivative Raman normal-mode eigensynthesis (FP64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.jit\._check")
        raman_model = RamanTensorModel(units={"hessian_scale": 1.0, "depolar_scale": 1.0}, seed=42).eval()
    z_nums = torch.tensor([6, 8, 1, 1], dtype=torch.long)  # Formaldehyde CH2O (3N-6 = 6 vibrational modes)
    coords = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.94, -0.54], [0.0, -0.94, -0.54]], dtype=torch.float32)
    pairs = (~torch.eye(4, dtype=torch.bool)).nonzero().T.long()
    geom_data = SimpleNamespace(z=z_nums, pos=coords, edge_index=pairs, batch=torch.zeros(4, dtype=torch.long), num_graphs=1)
    with torch.no_grad():
        rout = raman_model(geom_data)
        raman_spec, rdiag = simulate_raman(rout["Hi"], rout["Hij"], rout["depolar"], geom_data)
    assert torch.isfinite(raman_spec).all() and rdiag["invalid_modes"] == 0
    print(
        f"[3/5] E(3)-equivariant Raman normal-mode synthesis OK "
        f"(bins = {len(raman_spec)}, modes = {rdiag['modes']}, invalid_modes = {rdiag['invalid_modes']})"
    )

    # 4. Zero-shot single-molecule 3D atom-to-peak counterfactual attribution
    model.eval()
    mol0 = Chem.MolFromSmiles(smis[0])
    attr_res = compute_atom_by_cnmr_peak_attribution(
        model,
        mol0,
        conf_bank.cache[smis[0]],
        shifts_to_bin512([21.3, 55.4, 114.1, 129.8, 138.2, 159.6, 196.4]),
        device,
    )
    assert attr_res["attribution_matrix"].shape == (mol0.GetNumHeavyAtoms(), 7)
    print(f"[4/5] Zero-shot 3D atom-to-peak attribution OK (matrix = {attr_res['attribution_matrix'].shape})")

    # 5. Library-free closed-loop GraphGA molecular evolution
    obs_c = shifts_to_bin512([21.0, 115.2, 118.9, 132.4, 144.0, 162.8])
    ranked_ga = run_closed_loop_graphga(
        seed_smiles=["Cc1ccccc1", "Fc1ccccc1"],
        target_formula="C8H6FN",
        obs_cnmr_bin512=obs_c,
        inverse_scorer=lambda pool: np.linspace(0.7, 0.5, len(pool), dtype=np.float32),
        forward_predictor=lambda pool: np.tile(obs_c[None, :], (len(pool), 1)),
        generations=3,
        population_size=10,
        offspring_per_gen=16,
    )
    conf_bank.close()
    assert len(ranked_ga) > 0 and Chem.MolFromSmiles(ranked_ga[0]["smiles"]) is not None
    print(f"[5/5] Closed-loop GraphGA de novo evolution OK (top evolved SMILES = {ranked_ga[0]['smiles']})")
    print("ALL SPECTJEPA MINIMAL METHOD CHECKS PASSED.")


if __name__ == "__main__":
    main()
