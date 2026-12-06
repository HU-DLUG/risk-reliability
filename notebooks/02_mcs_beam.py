import marimo

__generated_with = "0.25.1"

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm
    from scipy import integrate, stats

    return LogNorm, integrate, mo, np, plt, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reliability analysis of a simply supported beam — Direct Monte Carlo

    The beam has a span of 5 m, with a concentrated load applied 3 m from the left support.

    Two independent random variables are considered. The load $X_1$ follows a
    Gumbel maximum distribution with a mean of 50 N and a standard deviation of 5 N.
    The limiting stress $X_2$ follows a shifted lognormal distribution with a lower
    bound of 199,000 Pa, a mean of 288,000 Pa, and a standard deviation of 26,400 Pa.

    ## 1. Parameters and limit state

    $$g(X_1,X_2)=X_2-\frac{L_1L_2}{(L_1+L_2)Z_p}X_1.$$
    Failure is defined by $g\leq0$. The problem is the same as in
    `01_form_beam.py`, so the results can be compared directly.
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
        EX2,
        X2_min,
        beta_X1,
        g,
        load_distribution,
        m_X2,
        mu_X1,
        sX2,
        sigma_X2,
        stress_distribution,
        stress_factor,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Sampling from the distributions

    **Load $X_1$ (inverse CDF method).** With $U\sim\mathcal U(0,1)$,

    $$U=F_{X_1}(x_1)=\exp\!\left[-\exp\!\left(-\frac{x_1-\mu_1}{b_1}\right)\right]
    \;\Longrightarrow\;
    X_1=\mu_1-b_1\log(-\log U).$$

    **Limiting stress $X_2$.** A lognormal value is the exponential of a normal value,
    so with $Z\sim\mathcal N(0,1)$,

    $$X_2=X_{2,\min}+\exp(m_2+\sigma_2Z).$$

    The default sample size is $N=10^6$. Change the sample size
    and the random seed below to see how the estimate fluctuates.
    """)


@app.cell
def _(mo):
    sample_size = mo.ui.dropdown(
        options={
            "10^4": 10_000,
            "10^5": 100_000,
            "10^6": 1_000_000,
            "10^7": 10_000_000,
        },
        value="10^6",
        label="Number of samples N",
    )
    seed = mo.ui.number(start=0, stop=2**31 - 1, value=0, label="Random seed")
    mo.hstack([sample_size, seed], justify="start")
    return sample_size, seed


@app.cell
def _(X2_min, beta_X1, g, m_X2, mu_X1, np, sample_size, seed, sigma_X2):
    N = sample_size.value
    rng = np.random.default_rng(seed.value)
    X1 = mu_X1 - beta_X1 * np.log(-np.log(rng.random(N)))
    X2 = X2_min + np.exp(sigma_X2 * rng.standard_normal(N) + m_X2)
    failed = g(np.column_stack((X1, X2))) <= 0
    return N, X1, X2, failed


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Monte Carlo estimate of the probability of failure

    $$\hat P_f=\frac1N\sum_{k=1}^N I\!\left[g(\mathbf x^{(k)})\le0\right],\qquad
    \mathrm{Var}[\hat P_f]=\frac{P_f(1-P_f)}{N},\qquad
    \delta_{\hat P_f}=\sqrt{\frac{1-P_f}{N\,P_f}}.$$

    The variance and the coefficient of variation are estimated by substituting
    $\hat P_f$ for $P_f$. The 95 % confidence interval uses the normal approximation
    $\hat P_f\pm1.96\sqrt{\mathrm{Var}[\hat P_f]}$.

    Because $g$ is linear in $X_1$ and $X_2$ are independent, a reference value can
    also be obtained by one-dimensional numerical integration,

    $$P_f=P[X_2\le cX_1]=\int f_{X_1}(x_1)\,F_{X_2}(cx_1)\,dx_1,\qquad
    c=\frac{L_1L_2}{(L_1+L_2)Z_p}.$$
    """)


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
def _(N, failed, np, stats):
    n_failure = int(failed.sum())
    pf = n_failure / N
    std_pf = np.sqrt(pf * (1 - pf) / N)
    mcs_result = {
        "n_failure": n_failure,
        "pf": pf,
        "std": std_pf,
        "cov": std_pf / pf if pf > 0 else np.inf,
        "ci": (max(pf - 1.96 * std_pf, 0.0), pf + 1.96 * std_pf),
        "beta": float(-stats.norm.ppf(pf)) if pf > 0 else np.inf,
    }
    return (mcs_result,)


@app.cell(hide_code=True)
def _(N, mcs_result, mo, pf_reference, stats):
    _r = mcs_result
    mo.md(f"""
    - **Number of samples** N = {N:,}
    - **Samples in the failure domain** {_r["n_failure"]:,}
    - **MCS probability of failure** P̂_f = {_r["pf"]:.6e}
    - **Coefficient of variation** δ = {_r["cov"]:.4f}
    - **95 % confidence interval** [{_r["ci"][0]:.6e}, {_r["ci"][1]:.6e}]
    - **Equivalent reliability index** β = −Φ⁻¹(P̂_f) = {_r["beta"]:.6f}
    - **Reference (numerical integration)** P_f = {pf_reference:.6e},
      β = {-stats.norm.ppf(pf_reference):.6f}

    The FORM result from `01_form_beam.py` can be compared with these values:
    FORM linearizes the limit state in standard normal space, whereas MCS
    involves no approximation other than the sampling error.
    """)


@app.cell
def _(
    EX2,
    LogNorm,
    X1,
    X2,
    X2_min,
    failed,
    load_distribution,
    np,
    plt,
    sX2,
    stress_distribution,
    stress_factor,
):
    # Plotting millions of points is slow and unreadable: show a subset of the
    # safe samples and every failure sample.
    _n_safe_plot = 20_000
    _safe_idx = np.flatnonzero(~failed)[:_n_safe_plot]
    _x = np.linspace(35, 100, 101)
    _y = np.linspace(X2_min, EX2 + 8 * sX2, 101)
    _xx, _yy = np.meshgrid(_x, _y)
    fig_samples, _ax = plt.subplots(figsize=(7, 5))
    _ax.scatter(
        X1[_safe_idx],
        X2[_safe_idx],
        s=2,
        color="tab:blue",
        alpha=0.3,
        linewidths=0,
        label=f"Safe samples (first {len(_safe_idx):,})",
    )
    _ax.scatter(
        X1[failed],
        X2[failed],
        s=12,
        marker="x",
        color="tab:red",
        linewidths=1,
        label=f"Failure samples (all {int(failed.sum()):,})",
    )
    _ax.contour(
        _xx,
        _yy,
        np.maximum(load_distribution.pdf(_xx) * stress_distribution.pdf(_yy), 1e-300),
        levels=np.logspace(-10, -5, 11),
        norm=LogNorm(),
        cmap="viridis",
    )
    _ax.plot(_x, stress_factor * _x, color="black", lw=2, label="g(X1, X2) = 0")
    _ax.set(
        xlabel="Load X1 [N]",
        ylabel="Limit stress X2 [Pa]",
        title="Physical space: Monte Carlo samples",
        xlim=(_x[0], _x[-1]),
        ylim=(_y[0], _y[-1]),
    )
    _ax.legend(loc="upper left")
    fig_samples.tight_layout()
    fig_samples


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Convergence of the estimate

    The running estimate $\hat P_f(n)$ after the first $n$ samples is shown with
    its 95 % confidence band. The band narrows in proportion to $1/\sqrt n$:
    halving the coefficient of variation requires four times as many samples.
    For a small $P_f$ the rule of thumb is $N\approx(1-P_f)/(\delta^2P_f)$, e.g.
    about $10^6$ samples for $\delta=0.1$ when $P_f\approx10^{-4}$.
    """)


@app.cell
def _(N, failed, np, pf_reference, plt):
    _n = np.unique(np.geomspace(100, N, 400).astype(int))
    _pf_n = np.cumsum(failed)[_n - 1] / _n
    _half = 1.96 * np.sqrt(_pf_n * (1 - _pf_n) / _n)
    fig_convergence, _ax = plt.subplots(figsize=(7, 4.5))
    _ax.fill_between(
        _n,
        np.maximum(_pf_n - _half, 0),
        _pf_n + _half,
        color="tab:blue",
        alpha=0.2,
        linewidth=0,
        label="95 % confidence band",
    )
    _ax.plot(_n, _pf_n, color="tab:blue", lw=2, label="Running estimate")
    _ax.axhline(
        pf_reference, color="black", lw=1, ls="--", label="Reference (integration)"
    )
    _ax.set(
        xscale="log",
        xlabel="Number of samples n",
        ylabel="Probability of failure",
        title="Convergence of the Monte Carlo estimate",
        ylim=(0, 3 * pf_reference),
    )
    _ax.legend()
    fig_convergence.tight_layout()
    fig_convergence


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Running the notebook

    From the repository root, run

    ```bash
    uv run marimo edit notebooks/02_mcs_beam.py
    ```

    The Python environment and dependencies are managed by uv using
    pyproject.toml and uv.lock. Input values can be changed in the
    parameters cell. Direct Monte Carlo makes no approximation of the limit
    state, but its cost grows as P_f decreases; this motivates variance
    reduction techniques such as importance sampling.
    """)


if __name__ == "__main__":
    app.run()
