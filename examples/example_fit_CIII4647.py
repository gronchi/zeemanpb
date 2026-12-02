"""Example: fit a synthetic C III 4647 spectrum, with and without the analytic Jacobian.

A spectrum is generated at known B, viewing angle, Ti and velocity, convolved with a
known Gaussian instrument function (0.2 A FWHM), sampled on 0.12 A pixels, put on a
background, and given noise. The fit recovers B, theta, Ti, v, the line area and the
background with scipy.optimize.least_squares, twice: with finite differences, and with
the profile derivatives from LineModel.spectrum_and_jacobian (dI/dB is still taken by a
central difference). If JAX is installed, a third fit builds the same profile in JAX
(jit-compiled, derivatives by jax.jacfwd) and the script prints the speed of each.

The instrument width must be known: Doppler and instrument Gaussians add in quadrature,
so the spectrum alone fixes only their combined width, not Ti. theta is bounded to
0-90 deg, because theta and 180 - theta give the same spectrum.

Run from the repository root:   python examples/example_fit_CIII4647.py
Writes examples/output/fit_CIII4647.png
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import zeemanpb as zpb

out = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out, exist_ok=True)

model = zpb.LineModel("C III 4647")
INSTRUMENT_FWHM_A = 0.2                                       # known from a calibration
wl = np.arange(4645.8, 4653.3, 0.12)                          # spectrometer pixels (air) [A]

# --- synthetic data
truth = dict(B=2.24, theta_deg=70.0, Ti_eV=17.0, v_los_kms=2.0, area=3.0, background=0.05)
clean = truth["area"] * model.spectrum(wl, B=truth["B"], theta_deg=truth["theta_deg"], Ti_eV=truth["Ti_eV"],
                                       v_los_kms=truth["v_los_kms"], instrument_fwhm_A=INSTRUMENT_FWHM_A) + truth["background"]
rng = np.random.default_rng(1)
sigma = 0.01 + 0.01 * np.sqrt(clean)                          # read noise + shot noise
data = clean + sigma * rng.standard_normal(wl.size)

NAMES = ["B [T]", "theta [deg]", "Ti [eV]", "v [km/s]", "area", "background"]
x0 = np.array([2.0, 45.0, 10.0, 0.0, 1.0, 0.0])                # start values
bounds = ([0.1, 0.0, 0.01, -50.0, 0.0, -1.0], [10.0, 90.0, 200.0, 50.0, np.inf, 1.0])
WRT = ("theta_deg", "Ti_eV", "v_los_kms")


def profile(B, theta, Ti, v):
    return model.spectrum(wl, B=B, theta_deg=theta, Ti_eV=Ti, v_los_kms=v, instrument_fwhm_A=INSTRUMENT_FWHM_A)


def residual(p):
    B, theta, Ti, v, area, background = p
    return (area * profile(B, theta, Ti, v) + background - data) / sigma


def jacobian(p):
    B, theta, Ti, v, area, background = p
    I, J = model.spectrum_and_jacobian(wl, B=B, theta_deg=theta, Ti_eV=Ti, v_los_kms=v,
                                       instrument_fwhm_A=INSTRUMENT_FWHM_A, wrt=WRT)
    h = 1e-4 * B                                              # dI/dB: central difference
    dB = (profile(B + h, theta, Ti, v) - profile(B - h, theta, Ti, v)) / (2 * h)
    columns = np.column_stack([area * dB, area * J, I, np.ones_like(I)])
    return columns / sigma[:, None]


fitters = [("finite differences", residual, "2-point"), ("analytic Jacobian", residual, jacobian)]

# --- optional: the same model in JAX (jit-compiled Gaussian sum, derivatives by jax.jacfwd).
# The components still come from zeemanpb at each B; JAX only builds the profile from them.
# The direct sum costs (components x pixels), so it pays off for small problems like this one.
try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
except ImportError:
    jax = None

if jax is not None:
    C_KMS = 299792.458
    SIGMA2_PER_EV = zpb.doppler_sigma(1.0, 1.0, model.components(0.0).mass_amu) ** 2   # [A^-2 eV^-1] x lambda^2
    SIGMA2_INSTRUMENT = (INSTRUMENT_FWHM_A / (2 * np.sqrt(2 * np.log(2)))) ** 2
    wl_jax = jnp.asarray(wl)

    def jax_profile(q, lam, strength, delta_m):
        """Gaussian sum over the components: the profile of model.spectrum for this case."""
        theta, Ti, v = q
        t = jnp.deg2rad(theta)
        weight = strength * jnp.where(delta_m == 0, jnp.sin(t) ** 2, 0.5 * (1 + jnp.cos(t) ** 2))
        center = lam * (1 + v / C_KMS)
        var = SIGMA2_PER_EV * center ** 2 * Ti + SIGMA2_INSTRUMENT
        x = wl_jax[:, None] - center[None, :]
        return jnp.sum(weight * jnp.exp(-0.5 * x * x / var) / jnp.sqrt(2 * np.pi * var), axis=1)

    @jax.jit
    def jax_residual(p, lam, strength, delta_m):
        theta, Ti, v, area, background = p
        return (area * jax_profile(jnp.stack([theta, Ti, v]), lam, strength, delta_m) + background - data) / sigma

    @jax.jit
    def jax_jacobian(p, lam3, strength3, delta_m3, h):
        """All columns in one call; inputs row 0 is at B, rows 1 and 2 at B + h and B - h."""
        theta, Ti, v, area, background = p
        q = jnp.stack([theta, Ti, v])
        I = jax.vmap(lambda l, s, d: jax_profile(q, l, s, d))(lam3, strength3, delta_m3)
        J = jax.jacfwd(jax_profile)(q, lam3[0], strength3[0], delta_m3[0])
        dB = (I[1] - I[2]) / (2 * h)                          # dI/dB: central difference
        columns = jnp.column_stack([area * dB, area * J, I[0], jnp.ones_like(I[0])])
        return columns / sigma[:, None]

    def jax_inputs(B):
        c = model.components(B)
        return c.wavelength_A(True), c.strength, c.delta_m

    def residual_jax(p):
        return np.asarray(jax_residual(jnp.asarray(p[1:]), *jax_inputs(p[0])))

    def jacobian_jax(p):
        h = float(1e-4 * p[0])                                    # plain float: no recompilation
        lam, strength, delta_m = zip(*(jax_inputs(B) for B in (p[0], p[0] + h, p[0] - h)))
        return np.asarray(jax_jacobian(jnp.asarray(p[1:]), np.stack(lam), np.stack(strength),
                                       np.stack(delta_m), h))

    t0 = time.perf_counter()
    residual_jax(x0); jacobian_jax(x0)                       # compile once
    print(f"JAX {jax.__version__}: compiled in {(time.perf_counter() - t0) * 1e3:.0f} ms")
    fitters.append(("JAX (jit + jacfwd)", residual_jax, jacobian_jax))
else:
    print("JAX not installed: skipping the JAX comparison (pip install jax)")

fits = {}
for label, fun, jac in fitters:
    t0 = time.perf_counter()
    fit = least_squares(fun, x0, jac=jac, bounds=bounds, x_scale="jac")
    elapsed = time.perf_counter() - t0
    chi2 = 2 * fit.cost / (wl.size - len(x0))
    error = np.sqrt(np.diag(np.linalg.inv(fit.jac.T @ fit.jac)) * chi2)
    fits[label] = fit
    print(f"{label}: {elapsed * 1e3:.0f} ms, {fit.nfev} residual and {fit.njev} Jacobian evaluations, "
          f"reduced chi2 {chi2:.2f}")
    for name, true, value, err in zip(NAMES, truth.values(), fit.x, error):
        print(f"   {name:12s} true {true:7.3f}   fit {value:7.3f} +- {err:.3f}")


def per_call_ms(f, repeat=200):
    f()
    t0 = time.perf_counter()
    for _ in range(repeat):
        f()
    return (time.perf_counter() - t0) / repeat * 1e3


p_best = fits["analytic Jacobian"].x
t_fd = per_call_ms(lambda: residual(p_best)) * (1 + len(p_best))          # 2-point: one call per parameter
t_an = per_call_ms(lambda: jacobian(p_best))
print(f"\nJacobian per call: finite differences {t_fd:.2f} ms ({1 + len(p_best)} profiles), analytic {t_an:.2f} ms "
      f"(profile, 3 derivatives and 2 profiles for dI/dB)")
if jax is not None:
    t_jx = per_call_ms(lambda: jacobian_jax(p_best))
    print(f"                   JAX {t_jx:.2f} ms ({t_an / t_jx:.1f}x faster than analytic)")
    print("   max |fit difference| JAX - analytic:", np.max(np.abs(fits["JAX (jit + jacfwd)"].x - p_best)))

# --- figure
B, theta, Ti, v, area, background = fits["analytic Jacobian"].x
best = area * profile(B, theta, Ti, v) + background
fig, (ax, axr) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax.errorbar(wl, data, yerr=sigma, fmt=".", ms=3, color="k", elinewidth=0.6, label="synthetic data (±1σ)")
ax.plot(wl, best, color="#2a6fdb", lw=1.6,
        label=f"fit: B = {B:.3f} T, θ = {theta:.1f}°, Ti = {Ti:.1f} eV, v = {v:.2f} km/s")
sticks = model.discrete_spectrum(B, theta_deg=theta)
scale = 0.25 * best.max() / sticks.strength.max()
ax.vlines(sticks.wavelength_air_A, background, background + scale * sticks.strength, color="#c0392b", lw=1.0,
          label="components (scaled)")
ax.set(ylabel="signal", title=f"C III 4647, true B = {truth['B']} T, θ = {truth['theta_deg']:g}°, "
       f"Ti = {truth['Ti_eV']:g} eV, v = {truth['v_los_kms']:g} km/s; instrument FWHM {INSTRUMENT_FWHM_A} Å")
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=0.25)
axr.plot(wl, (data - best) / sigma, ".", ms=3, color="#2a6fdb")
axr.axhline(0, color="k", lw=0.6)
axr.set(xlabel="wavelength (air) [Å]", ylabel="residual / σ", ylim=(-4, 4))
axr.grid(alpha=0.25)
fig.tight_layout()
fname = os.path.join(out, "fit_CIII4647.png")
fig.savefig(fname, dpi=120)
plt.close(fig)
print("written", fname)
