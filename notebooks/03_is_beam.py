import marimo

__generated_with = "0.25.1"

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm
    from scipy import integrate, special, stats

    return LogNorm, integrate, mo, np, plt, special, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reliability analysis of a simply supported beam — Importance sampling

    The beam has a span of 5 m, with a concentrated load applied 3 m from the left support.

    Two independent random variables are considered. The load $X_1$ follows a
    Gumbel maximum distribution with a mean of 50 N and a standard deviation of 5 N.
    The limiting stress $X_2$ follows a shifted lognormal distribution with a lower
    bound of 199,000 Pa, a mean of 288,000 Pa, and a standard deviation of 26,400 Pa.

    The problem is the same as in `01_form_beam.py` and `02_mcs_beam.py`.
    The importance sampling density is constructed around the FORM design point,
    so FORM is solved first.

    ## 1. Parameters and limit state

    $$g(X_1,X_2)=X_2-\frac{L_1L_2}{(L_1+L_2)Z_p}X_1.$$
    Failure is defined by $g\leq0$. $X_1$ and $X_2$ are assumed to be independent.
    """)


@app.cell
def _(np, stats):
    L1, L2, Zp = 3.0, 2.0, 3.66e-4
    EX1, sX1 = 50.0, 5.0
    X2_min, EX2, sX2 = 19.9e4, 28.8e4, 2.64e4
    stress_factor = L1 * L2 / ((L1 + L2) * Zp)
    beta_X1 = sX1 * np.sqrt(6) / np.pi
    mu_X1 = EX1 - 0.5772156649 * beta_X1
    EX2s = EX2 - X2_min
    m_X2 = np.log(EX2s**2 / np.sqrt(sX2**2 + EX2s**2))
    sigma_X2 = np.sqrt(np.log1p(sX2**2 / EX2s**2))
    load_distribution = stats.gumbel_r(loc=mu_X1, scale=beta_X1)
    stress_distribution = stats.lognorm(s=sigma_X2, loc=X2_min, scale=np.exp(m_X2))

    def g(x):
        x = np.asarray(x, dtype=float)
        return -stress_factor * x[..., 0] + x[..., 1]

    return (
        X2_min,
        beta_X1,
        g,
        load_distribution,
        m_X2,
        mu_X1,
        sigma_X2,
        stress_distribution,
        stress_factor,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Transformation to standard normal space

    $$X_1(z_1)=\mu_1-b_1\log[-\log\Phi(z_1)],\qquad
    X_2(z_2)=X_{2,\min}+\exp(m_2+\sigma_2z_2),\qquad
    h(\mathbf z)=g(X_1(z_1),X_2(z_2)).$$

    The analytical gradient $\nabla h$ is used for FORM (see `01_form_beam.py`).
    """)


@app.cell
def _(X2_min, beta_X1, g, m_X2, mu_X1, np, sigma_X2, special, stats, stress_factor):
    def x1(z1):
        return mu_X1 - beta_X1 * np.log(-special.log_ndtr(z1))

    def x2(z2):
        return X2_min + np.exp(sigma_X2 * np.asarray(z2) + m_X2)

    def h(z):
        z = np.asarray(z, dtype=float)
        return g(np.stack((x1(z[..., 0]), x2(z[..., 1])), axis=-1))

    def grad_h(z):
        z = np.asarray(z, dtype=float)
        log_cdf = special.log_ndtr(z[0])
        dx1 = beta_X1 * np.exp(stats.norm.logpdf(z[0]) - log_cdf) / (-log_cdf)
        dx2 = sigma_X2 * np.exp(sigma_X2 * z[1] + m_X2)
        return np.array([-stress_factor * dx1, dx2])

    return grad_h, h, x1, x2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. FORM design point

    The HLRF iterations of `01_form_beam.py` give the reliability index $\beta$
    and the design point $\mathbf z^*$. Here the unit vector

    $$\boldsymbol\alpha=-\frac{\nabla h(\mathbf z^*)}{\|\nabla h(\mathbf z^*)\|}$$

    points from the origin **toward the failure domain**, so that
    $\mathbf z^*=\beta\boldsymbol\alpha$. This is the opposite sign to the
    $\boldsymbol\alpha$ used in `01_form_beam.py`.
    """)


@app.cell
def _(grad_h, h, np, stats):
    def solve_form(tolerance=1e-6, max_iterations=100):
        z = np.zeros(2)
        previous_beta = np.inf
        for iteration in range(1, max_iterations + 1):
            gradient_value = grad_h(z)
            norm_gradient = np.linalg.norm(gradient_value)
            if not np.isfinite(norm_gradient) or norm_gradient == 0:
                raise RuntimeError("Invalid or zero gradient in FORM iteration.")
            beta = float((h(z) - gradient_value @ z) / norm_gradient)
            z = -beta * gradient_value / norm_gradient
            if abs(previous_beta - beta) < tolerance:
                alpha = -grad_h(z) / np.linalg.norm(grad_h(z))
                return {
                    "beta": beta,
                    "pf": float(stats.norm.sf(beta)),
                    "z": z,
                    "alpha": alpha,
                    "iterations": iteration,
                }
            previous_beta = beta
        raise RuntimeError("FORM did not converge within the maximum iterations.")

    form_result = solve_form()
    return (form_result,)


@app.cell(hide_code=True)
def _(form_result, mo, x1, x2):
    _r = form_result
    mo.md(f"""
    - **Reliability index** β = {_r["beta"]:.6f}
    - **FORM probability of failure** P_f = {_r["pf"]:.6e}
    - **Design point (standard normal space)** z* = ({_r["z"][0]:.6f}, {_r["z"][1]:.6f})
    - **Design point (physical space)** X* = ({x1(_r["z"][0]):.4f} N, {x2(_r["z"][1]):.1f} Pa)
    - **Important direction** α = ({_r["alpha"][0]:.6f}, {_r["alpha"][1]:.6f})
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Importance sampling using the design point (ISPUD)

    Each standard normal vector is split into a component along $\boldsymbol\alpha$
    and a component perpendicular to it,

    $$\mathbf Z=\mathbf Z_\perp+Z_\parallel\boldsymbol\alpha,\qquad
    \mathbf Z_\perp=\mathbf Z-(\mathbf Z^T\boldsymbol\alpha)\boldsymbol\alpha .$$

    $\mathbf Z_\perp$ is sampled from the standard normal distribution as usual,
    while $Z_\parallel$ is "forced" toward the failure domain by sampling it from
    a normal density $q=\mathcal N(b,v^2)$ instead of $\varphi=\mathcal N(0,1)$.
    The mean $b$ is the mean of $Z_\parallel$ conditional on $Z_\parallel>\beta$,
    and the standard deviation is proportional to the distance $b-\beta$:

    $$b=\frac{\varphi(\beta)}{\Phi(-\beta)},\qquad v=c\,(b-\beta).$$

    Because only $Z_\parallel$ is sampled from a different density, the
    importance sampling weight depends on $Z_\parallel$ alone:

    $$w=\frac{\varphi(Z_\parallel)}{q(Z_\parallel)},\qquad
    \hat P_f=\frac1N\sum_{k=1}^N I\!\left[h(\mathbf z^{(k)})\le0\right]w^{(k)},$$

    $$\mathrm{Var}[\hat P_f]=\frac1N\left(\frac1N\sum_{k=1}^N
    I\!\left[h(\mathbf z^{(k)})\le0\right]\left(w^{(k)}\right)^2-\hat P_f^2\right).$$

    The default values are $N=10^3$ and $c=2$.
    """)


@app.cell
def _(mo):
    sample_size = mo.ui.dropdown(
        options={"10^2": 100, "10^3": 1_000, "10^4": 10_000, "10^5": 100_000},
        value="10^3",
        label="Number of samples N",
    )
    spread = mo.ui.slider(
        start=0.5, stop=5.0, step=0.5, value=2.0, label="Spread factor c"
    )
    seed = mo.ui.number(start=0, stop=2**31 - 1, value=0, label="Random seed")
    mo.hstack([sample_size, spread, seed], justify="start")
    return sample_size, seed, spread


@app.cell
def _(form_result, h, np, sample_size, seed, spread, stats):
    N = sample_size.value
    beta = form_result["beta"]
    alpha = form_result["alpha"]
    b = float(np.exp(stats.norm.logpdf(beta) - stats.norm.logsf(beta)))
    v = spread.value * (b - beta)
    rng = np.random.default_rng(seed.value)
    Z_sns = rng.standard_normal((N, 2))
    Z_perp = Z_sns - np.outer(Z_sns @ alpha, alpha)
    Z_forced = rng.normal(b, v, N)
    Z_is = Z_perp + np.outer(Z_forced, alpha)
    failed = h(Z_is) <= 0
    weights = np.exp(stats.norm.logpdf(Z_forced) - stats.norm.logpdf(Z_forced, b, v))
    return N, Z_forced, Z_is, b, failed, v, weights


@app.cell
def _(integrate, load_distribution, stress_distribution, stress_factor):
    pf_reference, _ = integrate.quad(
        lambda x: load_distribution.pdf(x) * stress_distribution.cdf(stress_factor * x),
        load_distribution.ppf(1e-12),
        load_distribution.isf(1e-16),
        epsabs=0,
        epsrel=1e-10,
        limit=200,
    )
    return (pf_reference,)


@app.cell
def _(N, failed, np, stats, weights):
    _terms = failed * weights
    pf = float(_terms.mean())
    std_pf = float(np.sqrt(max(np.mean(_terms**2) - pf**2, 0.0) / N))
    cov_pf = std_pf / pf if pf > 0 else np.inf
    is_result = {
        "n_failure": int(failed.sum()),
        "pf": pf,
        "cov": cov_pf,
        "ci": (max(pf - 1.96 * std_pf, 0.0), pf + 1.96 * std_pf),
        "beta": float(-stats.norm.ppf(pf)) if pf > 0 else np.inf,
        "n_mcs": int(np.ceil((1 - pf) / (cov_pf**2 * pf))) if pf > 0 else None,
    }
    return (is_result,)


@app.cell(hide_code=True)
def _(N, b, form_result, is_result, mo, pf_reference, stats, v):
    _r = is_result
    _n_mcs = f"{_r['n_mcs']:,}" if _r["n_mcs"] is not None else "—"
    mo.md(f"""
    - **Forced normal density** b = {b:.6f}, v = {v:.6f}
    - **Number of samples** N = {N:,}
    - **Samples in the failure domain** {_r["n_failure"]:,}
    - **IS probability of failure** P̂_f = {_r["pf"]:.6e}
    - **Coefficient of variation** δ = {_r["cov"]:.4f}
    - **95 % confidence interval** [{_r["ci"][0]:.6e}, {_r["ci"][1]:.6e}]
    - **Equivalent reliability index** β = −Φ⁻¹(P̂_f) = {_r["beta"]:.6f}

    For comparison:

    - **FORM** P_f = {form_result["pf"]:.6e}
    - **Reference (numerical integration)** P_f = {pf_reference:.6e},
      β = {-stats.norm.ppf(pf_reference):.6f}

    Direct Monte Carlo would need about
    N ≈ (1 − P̂_f)/(δ² P̂_f) = **{_n_mcs}** samples to reach the same
    coefficient of variation.
    """)


@app.cell
def _(LogNorm, Z_is, failed, form_result, h, np, plt):
    _xx, _yy = np.meshgrid(np.linspace(-5, 5, 1001), np.linspace(-5, 5, 1001))
    _zz = np.stack((_xx, _yy), axis=-1)
    fig_normal, _ax = plt.subplots(figsize=(7, 6))
    _ax.contour(
        _xx,
        _yy,
        np.exp(-0.5 * (_xx**2 + _yy**2)) / (2 * np.pi),
        levels=np.logspace(-5, -1, 6),
        norm=LogNorm(),
        cmap="viridis",
    )
    _ax.contour(_xx, _yy, h(_zz), levels=[0], colors="black", linewidths=2)
    _ax.scatter(
        Z_is[~failed, 0],
        Z_is[~failed, 1],
        s=6,
        color="tab:blue",
        alpha=0.5,
        linewidths=0,
        label="IS samples in safe domain",
    )
    _ax.scatter(
        Z_is[failed, 0],
        Z_is[failed, 1],
        s=6,
        color="tab:red",
        alpha=0.5,
        linewidths=0,
        label="IS samples in failure domain",
    )
    _ax.annotate(
        "",
        xy=form_result["z"],
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "black"},
    )
    _ax.scatter(*form_result["z"], color="black", s=40, zorder=4, label="Design point")
    _ax.set(
        xlabel="Z1",
        ylabel="Z2",
        title="Standard normal space: IS samples",
        xlim=(-5, 5),
        ylim=(-5, 5),
    )
    _ax.set_aspect("equal")
    _ax.legend(loc="upper left")
    fig_normal.tight_layout()
    fig_normal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Sampling density along the important direction

    The histogram shows the forced samples $Z_\parallel$ together with the
    sampling density $q$ and the standard normal density $\varphi$. Samples with
    $Z_\parallel>\beta$ fall (approximately) in the failure domain. Their weights
    $w=\varphi/q$ are much smaller than 1, which corrects for the fact that the
    failure region is sampled far more often than under $\varphi$.

    A small $c$ concentrates the samples near $b$; a large $c$ spreads them out,
    and some samples end up in the safe domain. Try changing $c$ above and observe
    the coefficient of variation.
    """)


@app.cell
def _(Z_forced, b, form_result, np, plt, stats, v):
    _beta = form_result["beta"]
    _t = np.linspace(min(-4.0, Z_forced.min()), max(b + 4 * v, Z_forced.max()), 400)
    fig_forced, _ax = plt.subplots(figsize=(7, 4.5))
    _ax.hist(
        Z_forced,
        bins=40,
        density=True,
        color="tab:blue",
        alpha=0.3,
        label="Forced samples (histogram)",
    )
    _ax.plot(_t, stats.norm.pdf(_t, b, v), color="tab:blue", lw=2, label="q = N(b, v²)")
    _ax.plot(_t, stats.norm.pdf(_t), color="tab:gray", lw=2, label="φ = N(0, 1)")
    _ax.axvline(_beta, color="black", lw=1, ls="--", label="β")
    _ax.set(
        xlabel="Coordinate along the important direction Z∥",
        ylabel="Probability density",
        title="Forced normal sampling density",
    )
    _ax.legend()
    fig_forced.tight_layout()
    fig_forced


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Running the notebook

    From the repository root, run

    ```bash
    uv run marimo edit notebooks/03_is_beam.py
    ```

    The Python environment and dependencies are managed by uv using
    pyproject.toml and uv.lock. Input values can be changed in the
    parameters cell. Importance sampling gives an unbiased estimate of P_f with
    far fewer samples than direct Monte Carlo, provided that the sampling
    density covers the important part of the failure domain.
    """)


if __name__ == "__main__":
    app.run()
