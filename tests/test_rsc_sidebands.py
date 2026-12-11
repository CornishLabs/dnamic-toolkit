import numpy as np
import pytest

from dnamic_toolkit.rsc import (
    fit_two_mode_sidebands,
    nbar_from_ratio,
    red_blue_ratio,
    two_mode_sideband_spectrum,
)


def test_ratio_and_nbar_are_inverse():
    nbar = np.array([0.0, 0.2, 1.0, 5.0])
    assert nbar_from_ratio(red_blue_ratio(nbar)) == pytest.approx(nbar)
    assert np.isinf(nbar_from_ratio(1.0))


def test_spectrum_peak_heights_and_red_side():
    kw = dict(carrier=0.0, nu1=130.0, nu2=150.0, blue1=0.4, blue2=0.3, nbar1=1.0, nbar2=0.0,
              sigma1=5.0, sigma2=5.0, offset=0.02)
    # Blue sidebands below the carrier, red above (red_sign=+1).
    assert two_mode_sideband_spectrum(-130.0, **kw) == pytest.approx(0.42, abs=1e-3)
    assert two_mode_sideband_spectrum(130.0, **kw) == pytest.approx(0.22, abs=1e-3)  # 0.4 / 2
    assert two_mode_sideband_spectrum(150.0, **kw) == pytest.approx(0.02, abs=1e-3)  # nbar 0
    # red_sign=-1 mirrors it.
    assert two_mode_sideband_spectrum(130.0, **kw, red_sign=-1) == pytest.approx(0.42, abs=1e-3)


def test_fit_recovers_two_modes_from_binomial_data():
    rng = np.random.default_rng(1)
    truth = dict(carrier=0.0, nu1=128.0, nu2=146.0, blue1=0.35, blue2=0.30, nbar1=0.3,
                 nbar2=0.1, sigma1=6.0, sigma2=6.0, offset=0.03)
    x = np.concatenate([np.arange(-180, -100, 2.0), np.arange(-30, 31, 4.0),
                        np.arange(100, 181, 2.0)])
    p = two_mode_sideband_spectrum(x, **truth)
    n = np.full(x.shape, 2000)
    k = rng.binomial(n, p)
    fit = fit_two_mode_sidebands(x, k, n, carrier=0.0, nu_guess=(125.0, 150.0),
                                 carrier_window=60.0)
    v, e = fit.values, fit.errors
    assert not fit.used[np.abs(x) < 60].any()
    assert v["nu1"] == pytest.approx(128.0, abs=1.0)
    assert v["nu2"] == pytest.approx(146.0, abs=1.0)
    assert v["nbar1"] == pytest.approx(0.3, abs=0.06)
    assert v["nbar2"] == pytest.approx(0.1, abs=0.05)
    assert np.isfinite(e["nu1"]) and e["nu1"] > 0
    assert np.isnan(e["carrier"])  # fixed
    pos = fit.sideband_positions()
    assert pos["red1"] == pytest.approx(v["nu1"]) and pos["blue2"] == pytest.approx(-v["nu2"])


def test_fit_with_fixed_widths_and_free_carrier():
    rng = np.random.default_rng(2)
    truth = dict(carrier=8.0, nu1=126.0, nu2=145.0, blue1=0.4, blue2=0.35, nbar1=0.2,
                 nbar2=0.1, sigma1=5.0, sigma2=5.0, offset=0.02)
    x = np.arange(-200, 201, 2.0)
    n = np.full(x.shape, 400)
    k = rng.binomial(n, two_mode_sideband_spectrum(x, **truth))
    fit = fit_two_mode_sidebands(x, k, n, carrier=0.0, fix_carrier=False,
                                 nu_guess=(125.0, 145.0), carrier_window=60.0,
                                 fix={"sigma1": 5.0, "sigma2": 5.0})
    assert fit.values["carrier"] == pytest.approx(8.0, abs=1.5)
    assert fit.values["sigma1"] == 5.0 and np.isnan(fit.errors["sigma1"])
    assert fit.values["nu1"] == pytest.approx(126.0, abs=1.5)
    assert np.isfinite(fit.errors["carrier"])
    with pytest.raises(ValueError):
        fit_two_mode_sidebands(x, k, n, carrier=0.0, nu_guess=(125.0, 145.0),
                               carrier_window=60.0, fix={"carrier": 0.0})
