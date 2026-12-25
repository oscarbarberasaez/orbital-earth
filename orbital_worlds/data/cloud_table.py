"""Builds the cloud reflectance table (orbital_worlds/cloud_table.npz) that the renderer's clouds
are shaded with (orbital_worlds.cloud_optics).

A plane-parallel, non-absorbing slab of liquid water droplets over a black surface, per camera
channel: Mie scattering by a gamma size distribution (effective radius `r_eff`, effective
variance `v_eff`), averaged over three wavelengths of each channel's band; its reflectance
rho = pi I / (mu0 F) solved with DISORT (Stamnes et al. 1988; PythonicDISORT, Ho 2024,
doi:10.21105/joss.06442: `nquad` streams, delta-M (Wiscombe 1977) with the Nakajima-Tanaka
1988 TMS correction of the single scattering, sec. 2.4, eq. 15, p. 56; PythonicDISORT's
`NT_cor` also applies their IMS correction, eq. 23, but to downward directions only, so not to
this reflectance) on a grid of optical depth, Sun and view zenith angles and relative azimuth.
Stored as two parts:

- the single scattering of the slab, in closed form at render time from the phase function
  (`phase`, 0.25 degrees): rho_1 = P(Theta) (1 - exp(-tau (1/mu0 + 1/mu))) / (4 (mu0 + mu));
- the rest, as the radiance pi I / F = mu0 (rho - rho_1) (`ms`), smooth in angle and finite
    at a grazing Sun: read by quadrilinear interpolation. The single scattering subtracted
  from DISORT's is the one of the Legendre series it was given (the same as its
  correction's), so the series' ringing does not leak into `ms`.

Plus the reflectance as VIIRS saw the clouds (`viirs`): at the Sun of each texel at the
satellite's 13:30 overpass, averaged over the scan's view angles (+-56.06 degrees from 834 km)
and over the relative azimuth, weighted by LUMA over the channels: the own reflectance of the
day's image inverted for tau.

Needs numpy, miepython (Mie; Prahl, doi:10.5281/zenodo.24570042) and PythonicDISORT (pip install
miepython PythonicDISORT); not the renderer. Run as a script:
python orbital_worlds/data/cloud_table.py [output.npz]
(~10 min on 16 cores, most of it the Mie sums). Self-contained (no import of the package:
the generator's environment need not have torch)."""

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# one BLAS thread per worker process (set before numpy loads; the workers import this module):
# many workers of many threads each run ~100 times slower
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

LUMA = (0.2126, 0.7152, 0.0722)  # _core.LUMA
# the camera channels' bands (radiometry: effective wavelengths ~620, 540 and 465 nm)
BANDS_UM = ((0.590, 0.620, 0.650), (0.510, 0.540, 0.570), (0.440, 0.465, 0.490))
R_EFF_UM, V_EFF = 10.0, 0.1  # typical of liquid water clouds (e.g. IPRT case A5, Emde 2015)
LOG2_TAU = (-4.0, 0.5, 27)  # first, step, count: tau 1/16 .. 512
MU0_MIN, MU_MIN = 0.02, 0.05  # clouds.MU_MIN, the march's view cosine floor
N_THETA0, N_THETA, N_PHI = 19, 19, 19
PHASE_STEP_DEG = 0.25
N_MOMENTS = 2000
NQUAD = 128
VIIRS_SCAN_DEG, VIIRS_ALT_KM = 56.06, 834.0
EARTH_KM = 6371.0


def water_index(lam_um):
    """Real refractive index of liquid water, 0.4-0.8 um (Hale and Querry 1973, Table I, p. 557,
    25 C; sampled every 50 nm but 750, within 0.0005 of the full table's 25 nm steps)."""
    lam = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]
    n = [1.339, 1.337, 1.335, 1.333, 1.332, 1.331, 1.331, 1.329]
    return float(np.interp(lam_um, lam, n))


def mie_phase(lam_um, mu, r_eff=R_EFF_UM, v_eff=V_EFF, n_r=None):
    """Phase function (mean 1 over the sphere) at cosines `mu` of droplets with a gamma size
    distribution n(r) ~ r^((1 - 3v)/v) exp(-r / (a v)) (Hansen and Travis 1974, eq. 2.56)."""
    import miepython

    n_r = n_r or int(os.environ.get("CLOUD_TABLE_RADII", 400))  # (fewer: a smoke test)
    r = np.linspace(0.25, r_eff * (1 + 12 * math.sqrt(v_eff)), n_r)
    nr = r ** ((1 - 3 * v_eff) / v_eff) * np.exp(-r / (r_eff * v_eff))
    m = complex(water_index(lam_um), -1e-9)
    acc, total = np.zeros(len(mu)), 0.0
    for ri, ni in zip(r, nr, strict=True):
        x = 2 * math.pi * ri / lam_um
        qext, qsca, _, _ = miepython.efficiencies_mx(m, x)
        s = miepython.i_unpolarized(m, x, mu, norm="albedo")  # integral over 4 pi: albedo
        weight = ni * qsca * ri * ri
        acc += weight * s * qext / qsca
        total += weight
    return acc / total * 4 * math.pi


def legendre_moments(mu, w, p, n):
    """chi_l = 1/2 int P P_l dmu (chi_0 = 1) by Gauss-Legendre quadrature."""
    chi = np.zeros(n)
    p0, p1 = np.ones_like(mu), mu.copy()
    chi[0] = 0.5 * np.sum(w * p)
    for k in range(1, n):
        chi[k] = 0.5 * np.sum(w * p * p1)
        p0, p1 = p1, ((2 * k + 1) * mu * p1 - k * p0) / (k + 1)
    return chi / chi[0]


def series_phase(chi, cos_theta):
    """sum (2l + 1) chi_l P_l(cos theta): the phase function of a Legendre series."""
    c = np.asarray(cos_theta, np.float64)
    out = np.full(c.shape, chi[0])
    p0, p1 = np.ones_like(c), c.copy()
    for k in range(1, len(chi)):
        out += (2 * k + 1) * chi[k] * p1
        p0, p1 = p1, ((2 * k + 1) * c * p1 - k * p0) / (k + 1)
    return out


def _channel_phase(lam_um):
    mu, w = np.polynomial.legendre.leggauss(6000)
    return mu, w, mie_phase(lam_um, mu)


def grids():
    lo, step, n = LOG2_TAU
    tau = 2.0 ** (lo + step * np.arange(n))
    theta0 = np.linspace(0.0, math.acos(MU0_MIN), N_THETA0)
    theta = np.linspace(0.0, math.acos(MU_MIN), N_THETA)
    phi = np.linspace(0.0, math.pi, N_PHI)
    return tau, theta0, theta, phi


def _solve(args):
    """DISORT for one channel, optical depth and Sun: rho (N_THETA, N_PHI) and the single
    scattering of its series (the same grid)."""
    chi, tau, mu0, mus, phis = args
    import warnings

    from PythonicDISORT import pydisort

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, _, _, u = pydisort(np.array([tau]), np.array([1 - 1e-9]), chi[None, :], mu0, 1.0,
                                 0.0, NQUAD, f_arr=chi[NQUAD], NT_cor=True,
                                 interpolate_mu=True)  # fmt: skip
        rho = math.pi * np.asarray(u(mus, 0.0, phis)).reshape(len(mus), len(phis)) / mu0
    s0 = math.sqrt(max(0.0, 1 - mu0 * mu0))
    s = np.sqrt(np.clip(1 - mus * mus, 0, None))
    cos_t = -mu0 * mus[:, None] + s0 * s[:, None] * np.cos(phis)[None, :]
    p = series_phase(chi, cos_t)
    single = p * -np.expm1(-tau * (1 / mu0 + 1 / mus[:, None])) / (4 * (mu0 + mus[:, None]))
    return rho, single


def channel_optics(workers=None):
    """Each channel's Mie phase function, on the table's 0.25-degree grid, and its Legendre
    moments (chi_0 = 1, chi_1 = g): (phase (3, 721), chis (3, N_MOMENTS + 1))."""
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    lams = [lam for band in BANDS_UM for lam in band]
    with ProcessPoolExecutor(min(workers, len(lams))) as ex:
        phases = list(ex.map(_channel_phase, lams))
    mu, w = phases[0][0], phases[0][1]
    theta_p = np.radians(np.arange(0.0, 180.0 + 1e-9, PHASE_STEP_DEG))
    order = np.argsort(mu)
    phase, chis = [], []
    for c in range(3):
        p = np.mean([phases[3 * c + i][2] for i in range(3)], axis=0)
        chis.append(legendre_moments(mu, w, p, N_MOMENTS))
        phase.append(np.interp(np.cos(theta_p)[::-1], mu[order], p[order])[::-1])
    return np.array(phase), np.array(chis)


def build(out_path, workers=None):
    t_start = time.time()
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    phase, chis = channel_optics(workers)
    print(f"Mie: g = {[round(float(x[1]), 4) for x in chis]} ({time.time() - t_start:.0f} s)")
    tau, theta0, theta, phi = grids()
    mus = np.cos(theta)
    jobs = [(chis[c], float(t), float(math.cos(t0)), mus, phi)
            for c in range(3) for t in tau for t0 in theta0]  # fmt: skip
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_solve, jobs, chunksize=4))
    shape = (3, len(tau), len(theta0), len(theta), len(phi))
    rho = np.array([r for r, _ in res]).reshape(shape)
    single = np.array([s for _, s in res]).reshape(shape)
    print(f"DISORT: {len(jobs)} solves ({time.time() - t_start:.0f} s)")
    # VIIRS: the scan's view zeniths (uniform in scan angle), the azimuthal mean
    scan = np.radians(np.linspace(-VIIRS_SCAN_DEG, VIIRS_SCAN_DEG, 41))
    vza = np.arcsin(np.sin(scan) * (EARTH_KM + VIIRS_ALT_KM) / EARTH_KM)
    phi_all = np.linspace(0.0, math.pi, 37)
    viirs_jobs = [(chis[c], float(t), float(math.cos(t0)), np.cos(vza), phi_all)
                  for c in range(3) for t in tau for t0 in theta0]  # fmt: skip
    with ProcessPoolExecutor(workers) as ex:
        vres = list(ex.map(_solve, viirs_jobs, chunksize=4))
    # the azimuthal mean by the trapezoid rule over [0, pi]
    wphi = np.full(len(phi_all), 1.0)
    wphi[[0, -1]] = 0.5
    wphi /= wphi.sum()
    v = np.array([(r @ wphi).mean() for r, _ in vres]).reshape(3, len(tau), len(theta0))
    viirs = np.tensordot(np.array(LUMA), v, axes=1)
    print(f"VIIRS: {len(viirs_jobs)} solves ({time.time() - t_start:.0f} s)")
    np.savez_compressed(
        out_path,
        version=np.array(1),
        bands_um=np.array(BANDS_UM),
        r_eff_um=np.array(R_EFF_UM),
        v_eff=np.array(V_EFF),
        g=np.array([float(x[1]) for x in chis]),
        phase_step_deg=np.array(PHASE_STEP_DEG),
        phase=np.array(phase, np.float32),
        log2_tau=np.array(LOG2_TAU),
        theta0=theta0,
        theta=theta,
        phi=phi,
        ms=((rho - single) * np.cos(theta0)[None, None, :, None, None]).astype(np.float32),
        viirs=viirs.astype(np.float32),
        nquad=np.array(NQUAD),
        moments=np.array(N_MOMENTS),
    )
    if os.environ.get("CLOUD_TABLE_FULL"):  # DISORT's whole reflectance, for the checks
        np.savez_compressed(os.environ["CLOUD_TABLE_FULL"], rho=rho.astype(np.float32),
                            chi=np.array(chis))  # fmt: skip
    print(f"written {out_path} ({time.time() - t_start:.0f} s)")
    return rho, single


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cloud_table.npz")
    build(target)
