"""The sum over wavenumber as matrix products (shakermaker.fk_matrix) against the FK core.

core.subgreenk returns the kernel u(3, 3, k, frequency) that subfk sums with
the Bessel factors; fk_matrix does that sum as complex64 matrix products,
then subfk's filter, phase and inverse FFT. On the three reference calls of
test_core_contracts the result differs from core.subgreen by 1.0-1.6e-6 of
the peak of tdata: the single-precision accumulation of subfk runs in another
order, and the inverse FFT of subfk is in float32 (subfk's own spectra through
the numpy inverse FFT already differ by 1.1-1.3e-6). The tolerance is 5e-6.
"""

import numpy as np
import pytest

core = pytest.importorskip("shakermaker.core")

from shakermaker import fk_matrix
from tests.engine.test_core_contracts import REF_CASES, REF_DT, REF_NFFT, REF_XS, _ref_call, _ref_crust

TOL = 5e-6
FK = (REF_DT, REF_NFFT, 50, 2.0, 1, 0.0, 1.0, 0.3, 15.0, 0.9)


def _crust_args(zs, zr):
    c = _ref_crust()
    c.split_at_depth(zs)
    c.split_at_depth(zr)
    return (c.nlayers, c.get_layer(zs) + 1, c.get_layer(zr) + 1, 2, 0, c.d, c.a, c.b, c.rho, c.qa, c.qb)


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.mark.parametrize("name", list(REF_CASES))
def test_matrix_sum_matches_subgreen(name):
    case = REF_CASES[name]
    ref, *_, t0 = _ref_call(**case)
    tdata, t0m = fk_matrix.subgreen_matrix(_crust_args(case["zs"], case["zr"]), FK, REF_XS, 4.0, case["fcut"])
    assert tdata.shape == ref.shape and tdata.dtype == ref.dtype
    assert np.array_equal(t0m, t0)
    assert _rel(tdata, ref) < TOL


@pytest.mark.parametrize("name", list(REF_CASES))
def test_kernel_shapes_and_masking(name):
    case = REF_CASES[name]
    kern = fk_matrix.kernel(_crust_args(case["zs"], case["zr"]), FK, REF_XS, 4.0, case["fcut"], spectra=True)
    u, counts = kern["u"], kern["nk"]
    nmax, jtop = u.shape[2], u.shape[3]
    assert u.shape[:2] == (3, 3) and kern["tz"].shape == (len(REF_XS), nmax)
    assert jtop == int(kern["par"][8]) and counts.max() == nmax
    assert np.all(np.diff(counts) >= 0)                       # n(j) grows with the frequency
    # zero beyond n(j), non-zero up to it
    i = np.arange(nmax)[:, None]
    assert not u[:, :, i >= counts[None, :]].any()
    assert np.all(np.abs(u[0, 0][i < counts[None, :]]) > 0)
    # the matrix sum against subfk's own sum (same kernel and table)
    spec = fk_matrix.filtered(kern, fk_matrix.bessel_sum(kern))
    assert spec.shape == kern["spec"].shape == (len(REF_XS), 9, jtop)
    assert _rel(spec, kern["spec"]) < TOL


def test_ntout_is_leading_samples():
    case = REF_CASES["surface_fcut10"]
    args = (_crust_args(case["zs"], case["zr"]), FK, REF_XS, 4.0, case["fcut"])
    full, _ = fk_matrix.subgreen_matrix(*args)
    cut, _ = fk_matrix.subgreen_matrix(*args, ntout=700)
    assert cut.shape == (len(REF_XS), 9, 700) and np.array_equal(cut, full[:, :, :700])
