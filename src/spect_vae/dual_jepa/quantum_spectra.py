"""QM9S source derivatives -> normalized spectra (no learned preprocessing).

Units follow the QM9S readme. IR: km/mol; Raman: activity A^4/amu, not
laser/temperature-dependent intensity. UV: oscillator strengths on an eV axis.
"""
import csv
import io
import numpy as np
from rdkit import Chem


def broaden(centers, strengths, spec, *, gaussian=False):
    grid = np.linspace(*spec["axis"], spec["shape"][0])
    fwhm = spec["fwhm"]
    delta = grid[:, None] - centers[None]
    if gaussian:
        sigma = fwhm / np.sqrt(8 * np.log(2))
        kernel = np.exp(-.5 * (delta / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    else:
        kernel = (fwhm / (2 * np.pi)) / (delta ** 2 + fwhm ** 2 / 4)
    return (kernel @ strengths).astype(np.float32)


def parse_qm9s(text, specs):
    rows = list(csv.reader(io.StringIO(text)))[1:]
    rows = [[x for x in row[1:] if x != ""] for row in rows]
    n = int(float(rows[0][3]))
    numbers = lambda i: np.asarray(rows[i], dtype=np.float64)
    geometry = np.stack([numbers(i) for i in range(10, 10 + n)])
    z, xyz = geometry[:, 0].astype(np.int64), geometry[:, 1:4].astype(np.float32)
    if len(rows) != 10 + 6 * n:
        raise ValueError("QM9S CSV row count differs from documented layout")
    values = {}
    if set(specs) & {"ir", "raman"}:
        hessian = np.stack([numbers(i) for i in range(10 + 3 * n, 10 + 6 * n)])
        mass = np.array([Chem.GetPeriodicTable().GetAtomicWeight(int(a)) for a in z])
        weights = np.repeat(mass ** -.5, 3)
        weighted = .5 * (hessian + hessian.T) * weights[:, None] * weights[None]
        eigen, modes = np.linalg.eigh(weighted)
        # Remove rigid translations/rotations by the smallest |eigenvalues|,
        # preserving genuine unstable vibrations for explicit rejection below.
        centered = xyz - np.average(xyz, axis=0, weights=mass)
        linear = np.linalg.matrix_rank(centered, tol=1e-4) <= 1
        rigid = 5 if linear else 6
        order = np.argsort(np.abs(eigen))[rigid:]
        eigen, modes = eigen[order], modes[:, order]
        signed_freq = np.sign(eigen) * np.sqrt(np.abs(eigen) * 1.602176634e-19 / (1e-20 * 1.66053906660e-27)) / (2 * np.pi * 2.99792458e10)
        if (signed_freq < -20).any():
            raise ValueError("QM9S unstable vibrational mode below -20 cm^-1")
        keep = signed_freq > 0
        freq = signed_freq[keep]
        displacement = (modes[:, keep].T * weights).reshape(-1, n, 3)
        if "ir" in specs:
            derivative = np.stack([numbers(i) for i in range(10 + n, 10 + 2 * n)]).reshape(n, 3, 3)
            dipole = np.einsum('mnc,ncd->md', displacement, derivative)
            strengths = (dipole ** 2).sum(1) * 42.2561
            values["ir"] = broaden(freq * specs["ir"].get("frequency_scale", .965), strengths, specs["ir"])
        if "raman" in specs:
            derivative = np.stack([numbers(i) for i in range(10 + 2 * n, 10 + 3 * n)]).reshape(n, 3, 6)
            a = np.einsum('mnc,ncd->md', displacement, derivative)
            xx, xy, yy, xz, yz, zz = a.T
            isotropic = (xx + yy + zz) / 3
            anisotropic = .5 * ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) + 3 * (xy**2 + xz**2 + yz**2)
            strengths = (45 * isotropic**2 + 7 * anisotropic) * .021958718449
            values["raman"] = broaden(freq * specs["raman"].get("frequency_scale", .965), strengths, specs["raman"])
    if "uv" in specs:
        energy, dipole = numbers(8), numbers(9).reshape(-1, 3)
        strengths = (2 / 3) * (energy / 27.211386245988) * ((dipole / 2.541746) ** 2).sum(1)
        values["uv"] = broaden(energy, strengths, specs["uv"], gaussian=True)
    return z, xyz, values
