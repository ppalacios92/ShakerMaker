"""Sum over wavenumber of the FK core as a matrix product (prototype).

subfk computes, for every frequency j and wavenumber k_i, the kernel u(3,3)
of the layered medium and adds f_l(u) * J_n(k_i x) to the spectrum of every
distance x. The Bessel factors do not depend on the frequency, so per
frequency the sum is a product of a (coefficients x wavenumbers) matrix with
a (wavenumbers x distances) matrix, and for all frequencies at once

    S[l] (jtop x nx) = sum over Bessel factors of C_l (jtop x nk) @ B (nk x nx)

with B in {J0, J1, J2, J1/z, 2 J2/z} (the same table for every frequency) and
C the kernel coefficients, zero for k beyond the count n(j) of frequency j.
core.subgreenk returns the kernel and the table; the filter, the phase
exp(i w t0) and the inverse FFT follow subfk. Double-couple sources
(stype = 2) and smth = 1, as Stage 1 of run_inter uses them.
"""

import numpy as np


def kernel(crust_args, fk_args, x, xmax, fcut, spectra=False):
    """Kernel u(3, 3, nk, jtop), counts n(j), Bessel table and subfk scalars.

    crust_args: (mb, src, rcv, stype, updn, d, a, b, rho, qa, qb);
    fk_args: (dt, nfft, tb, sigma, smth, pmin, pmax, dk, kc, taper).
    spectra=True also returns the spectra of subfk's own sum (for comparison).
    """
    from shakermaker import core
    dt, nfft, tb, sigma, smth, pmin, pmax, dk, kc, taper = fk_args
    x = np.asarray(x, dtype=np.float64)
    head = crust_args + (dt, nfft, tb, len(x), sigma, smth, pmin, pmax, dk, kc, taper, x, xmax, fcut)
    *_, par, nmax = core.subgreenk(*head, 0, 1, 0)
    jtop = int(par[8])
    u, nk, tz, tj0, tj1, tj2, spec, t0, par, info = core.subgreenk(*head, max(nmax, 1), jtop, int(spectra))
    if info < 0:
        raise RuntimeError("subgreenk: kernel arrays too small")
    return dict(u=u, nk=nk, tz=tz, tj0=tj0, tj1=tj1, tj2=tj2, spec=spec if spectra else None,
                t0=t0, par=par, nfft=nfft)


def bessel_sum(kern, dtype=np.complex64):
    """Spectra (nx, 9, jtop) of subfk before the filter, as matrix products in dtype."""
    u = kern["u"].astype(dtype, copy=False)                  # (3, 3, nk, jtop)
    rdtype = np.float32 if dtype == np.complex64 else np.float64
    z = kern["tz"].astype(rdtype)                            # (nx, nk)
    small = np.abs(z) < 1.0e-6                               # subfk's limits at z = 0
    zs = np.where(small, 1, z)
    j0 = kern["tj0"].astype(rdtype).T                        # (nk, nx)
    j1 = kern["tj1"].astype(rdtype).T
    j2 = kern["tj2"].astype(rdtype).T
    j1z = np.where(small, 0.5, kern["tj1"] / zs).astype(rdtype).T
    j2z = np.where(small, 0.0, 2 * kern["tj2"] / zs).astype(rdtype).T

    flip = kern["par"][7]
    nk, jtop = u.shape[2], u.shape[3]
    nx = j0.shape[1]
    s = np.empty((nx, 9, jtop), dtype=dtype)
    step = max(1, int(8e6 // (8 * 5 * max(nk, 1))))           # about 8 MB of coefficients per chunk
    counts = kern["nk"]
    for a in range(0, jtop, step):
        # n(j) grows with j: this chunk needs only its largest count of wavenumbers
        nkc = max(int(counts[a:a + step].max()), 1)
        uc = u[:, :, :nkc, a:a + step]                       # (3, 3, nkc, m)
        m = uc.shape[3]
        j0c, j1c, j2c, j1zc, j2zc = j0[:nkc], j1[:nkc], j2[:nkc], j1z[:nkc], j2z[:nkc]

        def coef(*pairs):                                    # (len(pairs) * m, nk)
            return np.concatenate([uc[p, q].T for p, q in pairs])

        p0 = (coef((0, 0), (1, 1), (1, 2)) @ j0c).reshape(3, m, nx)
        p1 = (coef((0, 1), (0, 2), (1, 0), (2, 1), (2, 2)) @ j1c).reshape(5, m, nx)
        p2 = coef((2, 0)) @ j2c
        q1 = (uc[1, 1] + uc[1, 2]).T @ j1zc
        q2 = (uc[2, 1] + uc[2, 2]).T @ j2zc
        part = np.stack([flip * p0[0], -p1[0], -p1[1], flip * p1[2], p0[1] - q1, p0[2] - q1,
                         flip * p2, p1[3] - q2, p1[4] - q2])  # (9, m, nx)
        s[:, :, a:a + m] = part.transpose(2, 0, 1)
    return s


def filtered(kern, s):
    """subfk's filter and phase exp(i w t0) applied to the spectra s (nx, 9, jtop)."""
    dw, _, const, wc, taper, jc, je = (float(v) for v in kern["par"][:7])
    jtop = s.shape[2]
    j = np.arange(1, jtop + 1)
    filt = np.full(jtop, const)
    filt = np.where(j > wc, 0.5 * (1 + np.cos((j - wc) * taper)) * filt, filt)
    if je > jc:
        filt = np.where(j > jc, 0.5 * (1 + np.cos(np.pi * (j - jc) / (je - jc))) * filt, filt)
    omega = (j - 1) * dw
    att = filt[None, :] * np.exp(1j * omega[None, :] * kern["t0"].astype(np.float64)[:, None])
    return s * att[:, None, :]


def synthesize(kern, spec, ntout=None):
    """tdata (nx, 9, ntout) float32 from the filtered spectra, as subfk's inverse FFT.

    fftr takes the half spectrum of nfft/2 complex values with the value at
    the Nyquist frequency in the imaginary part of the first one.
    """
    nfft = kern["nfft"]
    sigma, dt = float(kern["par"][1]), float(kern["par"][10])
    n3 = nfft // 2
    nx, ncomp, jtop = spec.shape
    ntout = 2 * nfft if ntout is None else ntout
    m = min(ntout, nfft)
    out = np.zeros((nx, ncomp, ntout), dtype=np.float32)
    damp = np.exp(sigma * dt * np.arange(m))
    step = max(1, int(64e6 // (16 * ncomp * (n3 + 1))))       # about 64 MB of spectra per chunk
    for a in range(0, nx, step):
        sc = spec[a:a + step]
        half = np.zeros(sc.shape[:2] + (n3 + 1,), dtype=np.complex128)
        half[..., :jtop] = sc
        half[..., 0] = sc[..., 0].real
        half[..., n3] = sc[..., 0].imag
        y = np.fft.irfft(half, n=nfft, axis=-1)[..., :m] / dt
        out[a:a + step, :, :m] = y * (np.exp(sigma * kern["t0"][a:a + step].astype(np.float64))[:, None, None] * damp)
    return out


def subgreen_matrix(crust_args, fk_args, x, xmax, fcut, ntout=None, dtype=np.complex64):
    """tdata and t0 as core.subgreen returns them, with the sum over k as matrix products."""
    kern = kernel(crust_args, fk_args, x, xmax, fcut)
    return synthesize(kern, filtered(kern, bessel_sum(kern, dtype)), ntout), kern["t0"]
