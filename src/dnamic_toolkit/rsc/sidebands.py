"""Sideband spectra with two motional modes, and a binomial fit for them.

A Raman spectrum of a trapped atom shows a carrier and, for each motional mode
of frequency ``nu``, a red sideband (removes a quantum) and a blue sideband (adds
one). For a thermal state with mean occupation ``nbar`` the sideband heights obey

    red / blue = nbar / (nbar + 1),

so fitting the red and blue heights of each mode gives its ``nbar``. This model
fits two modes at once (e.g. the two radial modes of a tweezer), excluding the
carrier, which is usually saturated and carries no temperature information:

    P(x) = offset + sum_i blue_i * [G(x; c - s nu_i, w_i)
                                    + nbar_i / (nbar_i + 1) * G(x; c + s nu_i, w_i)],

where ``G`` is a unit-height Gaussian of standard deviation ``w_i``, ``c`` the
carrier and ``s`` = ``red_sign`` (+1: red sidebands above the carrier in the
scanned variable, -1: below). Heights, not areas, are used, so the blue amplitude
is the peak transfer above ``offset``.

This follows the constrained two-sideband lmfit model used in the earlier lab
analysis (``Fit_double_Gaussian_sidebands_constrained``), with a binomial
likelihood (counts ``k`` of ``n``) instead of weighted least squares. Units are
whatever ``x`` is in (kHz is convenient). The ratio-to-``nbar`` step assumes
weak, unsaturated sideband pulses; with saturated pulses ``nbar`` is a rough,
comparative figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import minimize

PARAMS = ("carrier", "nu1", "nu2", "blue1", "blue2", "nbar1", "nbar2", "sigma1", "sigma2",
          "offset")


def red_blue_ratio(nbar):
    """Red/blue sideband height ratio of a thermal state: nbar / (nbar + 1)."""
    nbar = np.asarray(nbar, dtype=float)
    return nbar / (nbar + 1.0)


def nbar_from_ratio(ratio):
    """Mean occupation from a red/blue height ratio r < 1: r / (1 - r)."""
    ratio = np.asarray(ratio, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(ratio < 1.0, ratio / (1.0 - ratio), np.inf)


def _gauss(x, centre, sigma):
    return np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def two_mode_sideband_spectrum(x, carrier, nu1, nu2, blue1, blue2, nbar1, nbar2, sigma1,
                               sigma2, offset, red_sign=1.0):
    """Sideband-only spectrum of two modes (see the module docstring)."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, float(offset))
    for nu, blue, nbar, sigma in ((nu1, blue1, nbar1, sigma1), (nu2, blue2, nbar2, sigma2)):
        out = out + blue * (_gauss(x, carrier - red_sign * nu, sigma)
                            + red_blue_ratio(nbar) * _gauss(x, carrier + red_sign * nu, sigma))
    return out


@dataclass
class SidebandFit:
    """Result of :func:`fit_two_mode_sidebands`. Mode 1 is the lower frequency."""

    values: dict
    errors: dict
    fixed: tuple
    neg_log_likelihood: float
    used: np.ndarray  # mask of the points fitted (outside the carrier window)
    red_sign: float = 1.0
    success: bool = True
    message: str = ""
    extra: dict = field(default_factory=dict)

    def __call__(self, x):
        return two_mode_sideband_spectrum(x, **{k: self.values[k] for k in PARAMS},
                                          red_sign=self.red_sign)

    def sideband_positions(self):
        """{"red1", "blue1", "red2", "blue2"}: sideband positions in units of x."""
        c, s = self.values["carrier"], self.red_sign
        return {"red1": c + s * self.values["nu1"], "blue1": c - s * self.values["nu1"],
                "red2": c + s * self.values["nu2"], "blue2": c - s * self.values["nu2"]}


def _neg_log_likelihood(model, k, n):
    q = np.clip(model, 1e-9, 1 - 1e-9)
    return -float(np.sum(k * np.log(q) + (n - k) * np.log(1 - q)))


def _numerical_errors(fun, best, bounds, rel_step=1e-4):
    """Standard errors from the inverse of a central-difference Hessian of fun.

    Parameters within one step of a bound get no error (nan)."""
    m = len(best)
    steps = np.array([max(abs(v) * rel_step, 1e-6) for v in best])
    free = np.array([lo + h < v < hi - h for v, (lo, hi), h in zip(best, bounds, steps)])
    idx = np.flatnonzero(free)
    errors = np.full(m, np.nan)
    if idx.size == 0:
        return errors
    hess = np.zeros((idx.size, idx.size))
    f0 = fun(best)
    for a, i in enumerate(idx):
        for b, j in enumerate(idx[a:], start=a):
            if i == j:
                up, down = best.copy(), best.copy()
                up[i] += steps[i]
                down[i] -= steps[i]
                hess[a, a] = (fun(up) - 2 * f0 + fun(down)) / steps[i] ** 2
            else:
                pp, pm, mp, mm = (best.copy() for _ in range(4))
                pp[i] += steps[i]; pp[j] += steps[j]
                pm[i] += steps[i]; pm[j] -= steps[j]
                mp[i] -= steps[i]; mp[j] += steps[j]
                mm[i] -= steps[i]; mm[j] -= steps[j]
                hess[a, b] = hess[b, a] = (fun(pp) - fun(pm) - fun(mp) + fun(mm)) / (
                    4 * steps[i] * steps[j])
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        return errors
    diag = np.diag(cov)
    errors[idx] = np.where(diag > 0, np.sqrt(np.abs(diag)), np.nan)
    return errors


def fit_two_mode_sidebands(x, k, n, *, carrier, nu_guess, carrier_window, fix_carrier=True,
                           red_sign=1.0, sigma_guess=None, offset_guess=None,
                           nu_range=None, nbar_max=50.0, sigma_max=None, fix=None):
    """Fit two sideband pairs to binomial data, excluding the carrier.

    Parameters
    ----------
    x, k, n:
        Scan values, successes and trials per point.
    carrier:
        Carrier position (units of x). Fixed unless ``fix_carrier`` is false, when
        it is only the starting value (allowed +- carrier_window / 2).
    nu_guess:
        (nu1, nu2) starting mode frequencies; the fit keeps nu1 < nu2.
    carrier_window:
        Points with |x - carrier| < carrier_window are excluded.
    red_sign:
        +1 if red sidebands lie above the carrier in x, -1 if below.
    sigma_guess, offset_guess, nu_range, nbar_max, sigma_max:
        Starting width, starting background, allowed (nu_min, nu_max), and the
        upper bounds on nbar and width. Defaults are taken from the data.
    fix:
        Optional {name: value} of parameters (any of ``PARAMS`` except
        ``carrier``, which ``fix_carrier`` controls) held fixed, e.g. widths taken
        from a pooled fit when fitting sparse per-trap data. Fixed parameters
        have no error.

    Several starting points (the given and swapped-spread mode frequencies, low
    and high nbar) are tried and the best likelihood is kept. Errors are from the
    numerical Hessian; parameters on a bound get none.
    """
    x = np.asarray(x, dtype=float)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    used = np.abs(x - carrier) >= carrier_window
    xu, ku, nu_ = x[used], k[used], n[used]
    if xu.size < len(PARAMS):
        raise ValueError(f"only {xu.size} points outside the carrier window")
    p = ku / np.maximum(nu_, 1)
    span = float(xu.max() - xu.min())
    step = float(np.min(np.diff(np.unique(xu)))) if xu.size > 1 else 1.0
    nu1_0, nu2_0 = sorted(float(v) for v in nu_guess)
    if nu_range is None:
        nu_range = (0.5 * nu1_0, 1.5 * nu2_0)
    if sigma_guess is None:
        sigma_guess = max(0.25 * (nu2_0 - nu1_0), 2 * step)
    if sigma_max is None:
        sigma_max = 0.5 * span
    if offset_guess is None:
        offset_guess = float(np.quantile(p, 0.2))
    c_lo, c_hi = ((carrier, carrier) if fix_carrier
                  else (carrier - carrier_window / 2, carrier + carrier_window / 2))
    bounds = [(c_lo, c_hi), tuple(nu_range), tuple(nu_range), (0.0, 1.0), (0.0, 1.0),
              (0.0, nbar_max), (0.0, nbar_max), (0.5 * step, sigma_max),
              (0.5 * step, sigma_max), (0.0, 1.0)]
    fix = dict(fix or {})
    unknown = set(fix) - (set(PARAMS) - {"carrier"})
    if unknown:
        raise ValueError(f"cannot fix {sorted(unknown)}")
    for name, value in fix.items():
        i = PARAMS.index(name)
        bounds[i] = (float(value), float(value))

    def unpack(theta):
        return dict(zip(PARAMS, theta))

    def fun(theta):
        v = unpack(theta)
        return _neg_log_likelihood(two_mode_sideband_spectrum(xu, **v, red_sign=red_sign), ku, nu_)

    blue0 = float(max(p.max() - offset_guess, 0.01))
    best = None
    mid = 0.5 * (nu1_0 + nu2_0)
    for (a, b), nbar0 in product(((nu1_0, nu2_0), (mid - 0.5 * (nu2_0 - nu1_0) * 1.5,
                                                    mid + 0.5 * (nu2_0 - nu1_0) * 1.5)),
                                 (0.2, 2.0)):
        theta0 = np.array([carrier, a, b, blue0, blue0, nbar0, nbar0, sigma_guess, sigma_guess,
                           offset_guess])
        theta0 = np.clip(theta0, [lo for lo, _ in bounds], [hi for _, hi in bounds])
        res = minimize(fun, theta0, method="L-BFGS-B", bounds=bounds)
        res = minimize(fun, res.x, method="Nelder-Mead",
                       options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8})
        theta = np.clip(res.x, [lo for lo, _ in bounds], [hi for _, hi in bounds])
        f = fun(theta)
        if best is None or f < best[0]:
            best = (f, theta, res)
    f, theta, res = best
    # Keep mode 1 the lower frequency.
    if theta[1] > theta[2]:
        for i, j in ((1, 2), (3, 4), (5, 6), (7, 8)):
            theta[i], theta[j] = theta[j], theta[i]
    errors = _numerical_errors(fun, theta, bounds)
    fixed = (("carrier",) if fix_carrier else ()) + tuple(fix)
    for name in fixed:
        errors[PARAMS.index(name)] = np.nan
    return SidebandFit(values=unpack(theta), errors=dict(zip(PARAMS, errors)), fixed=fixed,
                       neg_log_likelihood=f, used=used, red_sign=red_sign,
                       success=bool(getattr(res, "success", True)),
                       message=str(getattr(res, "message", "")))
