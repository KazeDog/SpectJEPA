from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
import pandas as pd

SUPPORTED_SPECTRAL_INPUT_KINDS = {"vector", "hsqc_peaks"}

SUPPORTED_SPECTRAL_NORMALIZATIONS = {"none", "max", "minmax", "l2"}

@dataclass(frozen=True)
class SpectralInputConfig:
    modality: str
    column: str
    kind: str
    input_length: int = 0
    crop_start: int = 0
    crop_end: int = 0
    normalization: str = "max"
    hsqc_resolution: int = 512
    augment: bool = False
    shift_points: int = 0
    noise_std: float = 0.0
    intensity_scale_std: float = 0.0
    augmentation_probability: float = 1.0
    resolution_choices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        modality = self.modality.strip().lower()
        if not modality or not modality.isidentifier():
            raise ValueError("modality must be a non-empty Python identifier")
        object.__setattr__(self, "modality", modality)
        if self.kind not in SUPPORTED_SPECTRAL_INPUT_KINDS:
            raise ValueError(
                f"Unsupported input kind {self.kind!r}; "
                f"expected one of {sorted(SUPPORTED_SPECTRAL_INPUT_KINDS)}"
            )
        if self.normalization not in SUPPORTED_SPECTRAL_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported normalization {self.normalization!r}; "
                f"expected one of {sorted(SUPPORTED_SPECTRAL_NORMALIZATIONS)}"
            )
        if self.kind == "vector" and self.input_length <= 0:
            raise ValueError("Vector spectral inputs require input_length > 0")
        if self.kind == "hsqc_peaks" and self.hsqc_resolution <= 0:
            raise ValueError("HSQC inputs require hsqc_resolution > 0")
        if self.crop_end and self.crop_end <= self.crop_start:
            raise ValueError("crop_end must be greater than crop_start")
        if not 0.0 <= self.augmentation_probability <= 1.0:
            raise ValueError("augmentation_probability must lie in [0, 1]")
        if any(value <= 0 for value in self.resolution_choices):
            raise ValueError("resolution_choices must contain only positive values")

    @classmethod
    def from_mapping(
        cls,
        modality: str,
        values: Mapping[str, Any],
    ) -> SpectralInputConfig:
        payload = dict(values)
        payload["modality"] = modality
        if "resolution_choices" in payload:
            payload["resolution_choices"] = tuple(payload["resolution_choices"])
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class ManifestEntry:
    anchor_index: int
    split: str
    molecule_id: str

class MultispectralManifest:
    """In-memory exact-SMILES lookup for a prepared multispectral split."""

    def __init__(self, manifest_dir: str | Path) -> None:
        root = Path(manifest_dir)
        aliases_path = root / "aliases.parquet"
        molecules_path = root / "molecules.parquet"
        audit_path = root / "audit.json"
        if not aliases_path.exists() or not molecules_path.exists() or not audit_path.exists():
            raise FileNotFoundError(
                f"Multispectral manifest at {root} must contain aliases.parquet, "
                "molecules.parquet and audit.json"
            )
        aliases = pd.read_parquet(
            aliases_path,
            columns=["source_smiles", "anchor_index", "split", "molecule_id"],
        )
        self.aliases = {
            str(row.source_smiles): ManifestEntry(
                anchor_index=int(row.anchor_index),
                split=str(row.split),
                molecule_id=str(row.molecule_id),
            )
            for row in aliases.itertuples(index=False)
        }
        self.molecules = pd.read_parquet(molecules_path).sort_values("anchor_index")
        self.audit = json.loads(audit_path.read_text())
        self.root = root

    def lookup(self, source_smiles: str, split: str) -> ManifestEntry | None:
        entry = self.aliases.get(str(source_smiles))
        if entry is None or entry.split != split:
            return None
        return entry

    def split_molecules(self, split: str) -> pd.DataFrame:
        return self.molecules[self.molecules["split"].astype(str) == split].copy()

def prepare_spectral_input(
    value: Any,
    config: SpectralInputConfig,
    *,
    training: bool,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    if config.kind == "hsqc_peaks":
        matrix = rasterize_hsqc_peaks(
            value,
            resolution=config.hsqc_resolution,
            augment=training and config.augment,
            rng=rng,
        )
        matrix = normalize_spectrum(matrix, config.normalization)
        return matrix[None, ...].astype(np.float32, copy=False)

    spectrum = np.asarray(value, dtype=np.float32).reshape(-1)
    if config.crop_end:
        spectrum = spectrum[config.crop_start : config.crop_end]
    elif config.crop_start:
        spectrum = spectrum[config.crop_start :]
    if spectrum.size != config.input_length:
        raise ValueError(
            f"{config.modality} expected vector length {config.input_length}, "
            f"got {spectrum.size}"
        )
    spectrum = normalize_spectrum(spectrum, config.normalization)
    if (
        training
        and config.augment
        and rng.random() < config.augmentation_probability
    ):
        spectrum = augment_vector_spectrum(spectrum, config, rng)
        spectrum = normalize_spectrum(spectrum, config.normalization)
    return spectrum[None, :].astype(np.float32, copy=False)

def normalize_spectrum(values: np.ndarray, method: str) -> np.ndarray:
    values = np.nan_to_num(
        np.asarray(values, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if method == "none":
        return values
    if method == "max":
        scale = float(np.max(np.abs(values)))
        return values / scale if scale > 1e-8 else values
    if method == "minmax":
        low = float(values.min())
        high = float(values.max())
        return (values - low) / (high - low) if high - low > 1e-8 else values * 0.0
    if method == "l2":
        norm = float(np.linalg.norm(values.reshape(-1)))
        return values / norm if norm > 1e-8 else values
    raise ValueError(f"Unknown spectral normalization: {method}")

def augment_vector_spectrum(
    values: np.ndarray,
    config: SpectralInputConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    augmented = np.array(values, copy=True)
    if config.resolution_choices:
        target_resolution = min(
            int(rng.choice(config.resolution_choices)),
            augmented.size,
        )
        window_size = max(1, augmented.size // target_resolution)
        if window_size > 1:
            kernel = np.ones(window_size, dtype=np.float32) / window_size
            averaged = np.convolve(augmented, kernel, mode="valid")
            original_x = np.linspace(0.0, 1.0, augmented.size)
            averaged_x = np.linspace(0.0, 1.0, averaged.size)
            augmented = np.interp(
                original_x,
                averaged_x,
                averaged,
            ).astype(np.float32)
    if config.shift_points > 0:
        shift = int(rng.integers(-config.shift_points, config.shift_points + 1))
        if shift:
            augmented = np.roll(augmented, shift)
            if shift > 0:
                augmented[:shift] = 0.0
            else:
                augmented[shift:] = 0.0
    if config.intensity_scale_std > 0:
        scale = max(0.1, float(rng.normal(1.0, config.intensity_scale_std)))
        augmented *= scale
    if config.noise_std > 0:
        augmented += rng.normal(0.0, config.noise_std, augmented.shape).astype(np.float32)
    return augmented

def rasterize_hsqc_peaks(
    peaks: Sequence[Mapping[str, Any]],
    *,
    resolution: int = 512,
    h_range: tuple[float, float] = (-2.0, 10.0),
    c_range: tuple[float, float] = (0.0, 300.0),
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Rasterize sparse HSQC peaks with the same ranges used by SECS."""

    rng = rng or np.random.default_rng()
    image = np.zeros((resolution, resolution), dtype=np.float32)
    h_span = h_range[1] - h_range[0]
    c_span = c_range[1] - c_range[0]
    h_per_pixel = h_span / max(1, resolution - 1)
    c_per_pixel = c_span / max(1, resolution - 1)

    for peak in peaks:
        h_center = float(peak.get("1H_centroid", 0.0))
        c_center = float(peak.get("13C_centroid", 0.0))
        h_min = float(peak.get("1H_min", h_center))
        h_max = float(peak.get("1H_max", h_center))
        c_min = float(peak.get("13C_min", c_center))
        c_max = float(peak.get("13C_max", c_center))
        intensity = max(0.01, float(peak.get("nH", 1.0)))
        if augment:
            h_jitter = float(rng.normal(0.0, 0.02))
            c_jitter = float(rng.normal(0.0, 0.2))
            h_center += h_jitter
            h_min += h_jitter
            h_max += h_jitter
            c_center += c_jitter
            c_min += c_jitter
            c_max += c_jitter
            h_scale = float(rng.uniform(0.9, 1.1))
            c_scale = float(rng.uniform(0.9, 1.1))
            h_width = max(0.001, (h_max - h_min) * h_scale)
            c_width = max(0.01, (c_max - c_min) * c_scale)
            h_min, h_max = h_center - h_width / 2, h_center + h_width / 2
            c_min, c_max = c_center - c_width / 2, c_center + c_width / 2
            intensity *= float(rng.uniform(0.8, 1.2))

        center_x = np.clip(
            (h_range[1] - h_center) / h_span * (resolution - 1),
            0,
            resolution - 1,
        )
        center_y = np.clip(
            (c_range[1] - c_center) / c_span * (resolution - 1),
            0,
            resolution - 1,
        )
        sigma_x = max(1.0, abs(h_max - h_min) / 4.0 / h_per_pixel)
        sigma_y = max(1.0, abs(c_max - c_min) / 4.0 / c_per_pixel)
        radius_x = max(2, int(math.ceil(4.0 * sigma_x)))
        radius_y = max(2, int(math.ceil(4.0 * sigma_y)))
        x0 = max(0, int(math.floor(center_x)) - radius_x)
        x1 = min(resolution, int(math.floor(center_x)) + radius_x + 1)
        y0 = max(0, int(math.floor(center_y)) - radius_y)
        y1 = min(resolution, int(math.floor(center_y)) + radius_y + 1)
        x = np.arange(x0, x1, dtype=np.float32)[None, :]
        y = np.arange(y0, y1, dtype=np.float32)[:, None]
        contribution = intensity * np.exp(
            -(
                ((x - center_x) ** 2) / (2.0 * sigma_x**2)
                + ((y - center_y) ** 2) / (2.0 * sigma_y**2)
            )
        )
        image[y0:y1, x0:x1] += contribution.astype(np.float32)
    return image
