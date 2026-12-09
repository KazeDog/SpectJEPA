"""Physical Raman intensity synthesis protocol on the 500--4000 cm^-1 grid."""
from __future__ import annotations

import copy
import numpy as np

from .optical_data import (
    _raman_activities,
    author_lorentz_broadening,
    author_vibrational_modes,
    parse_source_csv,
)

FORMAT = "raman_physical_intensity_v1"
AXIS_START, AXIS_STOP, BINS = 500.0, 4000.0, 3501
FREQUENCY_SCALE = 0.965
LORENTZ_WIDTH = 12.0
TEMPERATURE_K = 298.0
LASER_WAVELENGTH_NM = 532.0

PHYSICAL_CONSTANTS = {
    "hp": 6.62606896 * 10e-34,
    "Kb": 1.380649 * 10e-23,
    "c": 299792458.0,
    "A_m": 1e-10,
    "cm_hz": 2.99792458e10,
}


def author_constants():
    return dict(PHYSICAL_CONSTANTS)


def label_spec():
    return {
        "format": FORMAT,
        "shape": [BINS],
        "axis": [AXIS_START, AXIS_STOP],
        "unit": "cm^-1",
        "frequency_scale": FREQUENCY_SCALE,
        "sigma_parameter": LORENTZ_WIDTH,
        "temperature_K": TEMPERATURE_K,
        "laser_wavelength_nm": LASER_WAVELENGTH_NM,
        "normalization": "per_spectrum_max_to_1",
        "calculation_dtype": "float64",
        "storage_dtype": "float32",
        "constants": author_constants(),
    }


def _input_modes(frequencies, activities):
    frequencies = np.asarray(frequencies, dtype=np.float64)
    activities = np.asarray(activities, dtype=np.float64)
    if frequencies.ndim != 1 or activities.shape != frequencies.shape or frequencies.size < 1:
        raise ValueError("raman_modes_shape_mismatch_or_empty")
    if not np.isfinite(frequencies).all() or not np.isfinite(activities).all():
        raise ValueError("raman_modes_nonfinite")
    if (frequencies <= 0).any() or (activities < 0).any() or float(activities.max()) <= 0:
        raise ValueError("raman_modes_nonpositive_frequency_or_invalid_activity")
    return frequencies, activities


def raman_intensity_from_modes(frequencies, activities):
    frequencies, activities = _input_modes(frequencies, activities)
    constants = author_constants()
    axis = np.linspace(AXIS_START, AXIS_STOP, BINS, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        broadened = author_lorentz_broadening(frequencies, activities, axis, LORENTZ_WIDTH)
        initial_frequency = constants["cm_hz"] / (LASER_WAVELENGTH_NM * 1e-7)
        axis_frequency = axis * constants["cm_hz"]
        activity_si = broadened * constants["A_m"] ** 4 / 45
        population = 1 / (1 - np.exp(-constants["hp"] * constants["c"] * axis_frequency / (constants["Kb"] * TEMPERATURE_K)))
        frequency_factor = (initial_frequency - axis_frequency) ** 4 / axis_frequency
        intensity = activity_si * frequency_factor * population
    if not np.isfinite(intensity).all() or (intensity < 0).any() or float(intensity.max()) <= 0:
        raise ValueError("raman_intensity_nonfinite_or_nonpositive")
    normalized = intensity / intensity.max()
    if not np.isfinite(normalized).all():
        raise ValueError("raman_normalized_intensity_nonfinite")
    return normalized


def labels_from_source_csv(text):
    try:
        rows, numbers, positions = parse_source_csv(text)
        frequencies, modes, diagnostics = author_vibrational_modes(rows, numbers, positions)
        activities = _raman_activities(rows, numbers, modes)
        target = raman_intensity_from_modes(frequencies, activities).astype(np.float32)
        source_metadata = {
            "source_qm9s_id": int(float(rows[0][0])),
            "source_qm9_id": int(float(rows[0][1])),
            "source_smiles": rows[0][2],
            "source_n_atoms": len(numbers),
        }
    except np.linalg.LinAlgError as error:
        raise ValueError("raman_source_eigensystem_failed") from error
    except (IndexError, TypeError, OverflowError) as error:
        raise ValueError("raman_source_csv_layout_or_numeric_error") from error
    if not np.isfinite(target).all() or target.shape != (BINS,):
        raise ValueError("raman_source_target_invalid")
    stored_positions = positions.astype(np.float32)
    if not np.isfinite(stored_positions).all():
        raise ValueError("raman_source_geometry_overflows_float32")
    return {
        "atomic_numbers": numbers,
        "positions": stored_positions,
        "targets": target,
        "metadata": {**source_metadata, **copy.deepcopy(diagnostics), "label_format": FORMAT, "frequency_scale_applied_once": FREQUENCY_SCALE},
    }
