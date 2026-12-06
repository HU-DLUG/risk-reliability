import marimo

__generated_with = "0.25.1"

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm
    from scipy import integrate, optimize, special, stats

    return LogNorm, integrate, mo, np, optimize, plt, special, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reliability analysis of a simply supported beam — Line sampling

    The beam has a span of 5 m, with a concentrated load applied 3 m from the left support.

    Two independent random variables are considered. The load $X_1$ follows a
    Gumbel maximum distribution with a mean of 50 N and a standard deviation of 5 N.
    The limiting stress $X_2$ follows a shifted lognormal distribution with a lower
    bound of 199,000 Pa, a mean of 288,000 Pa, and a standard deviation of 26,400 Pa.

    The problem is the same as in `01_form_beam.py`–`03_is_beam.py`.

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
    """)


@app.cell
def _(X2_min, beta_X1, g, m_X2, mu_X1, np, sigma_X2, special):
    def x1(z1):
        return mu_X1 - beta_X1 * np.log(-special.log_ndtr(z1))

    def x2(z2):
        return X2_min + np.exp(sigma_X2 * np.asarray(z2) + m_X2)

    def h(z):
        z = np.asarray(z, dtype=float)
        return g(np.stack((x1(z[..., 0]), x2(z[..., 1])), axis=-1))

    def grad_h_FD(z, delta_z=0.005):
        z = np.asarray(z, dtype=float)
        return (h(z + delta_z * np.eye(2)) - h(z)) / delta_z

    return grad_h_FD, h


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Important direction

    Line sampling needs an important direction $\boldsymbol\alpha$ pointing from
    the origin toward the failure domain. It does not have to be the exact FORM
    direction: here it is approximated by the finite-difference gradient at a
    reference point $\mathbf z_\mathrm{ref}$ chosen roughly in the direction of
    the failure domain,

    $$\boldsymbol\alpha=-\frac{\nabla h(\mathbf z_\mathrm{ref})}
    {\|\nabla h(\mathbf z_\mathrm{ref})\|}.$$

    The default is $\mathbf z_\mathrm{ref}=(2,-2)$. In theory, a poor choice of
    $\boldsymbol\alpha$ does not bias the estimate but increases its variance.
    In practice, if $\boldsymbol\alpha$ is far from the important direction
    (try $\mathbf z_\mathrm{ref}=(-3,3)$), many lines never cross the limit state
    and $P_f$ is dominated by a few rare lines, so the estimate with a
    moderate number of lines can be wrong by orders of magnitude.
    """)


@app.cell
def _(mo):
    z_ref_1 = mo.ui.number(start=-5, stop=5, step=0.5, value=2.0, label="z_ref,1")
    z_ref_2 = mo.ui.number(start=-5, stop=5, step=0.5, value=-2.0, label="z_ref,2")
    mo.hstack([z_ref_1, z_ref_2], justify="start")
    return z_ref_1, z_ref_2


@app.cell
def _(grad_h_FD, np, z_ref_1, z_ref_2):
    z_ref = np.array([z_ref_1.value, z_ref_2.value])
    _gradient = grad_h_FD(z_ref)
    alpha = -_gradient / np.linalg.norm(_gradient)
    return alpha, z_ref


@app.cell(hide_code=True)
def _(alpha, mo, z_ref):
    mo.md(f"""
    - **Reference point** z_ref = ({z_ref[0]:.2f}, {z_ref[1]:.2f})
    - **Important direction** α = ({alpha[0]:.6f}, {alpha[1]:.6f})
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Line sampling procedure

    1. Draw $N_L$ standard normal samples $\mathbf z^{(i)}$ and project them onto
       the hyperplane perpendicular to $\boldsymbol\alpha$:
       $\mathbf z_\perp^{(i)}=\mathbf z^{(i)}-(\mathbf z^{(i)T}\boldsymbol\alpha)\boldsymbol\alpha$.
    2. Along each line $\mathbf z_\perp^{(i)}+c\,\boldsymbol\alpha$, find the
       distance $\beta^{(i)}$ at which the line crosses the limit state,
       $h(\mathbf z_\perp^{(i)}+\beta^{(i)}\boldsymbol\alpha)=0$.
    3. Because the coordinate along $\boldsymbol\alpha$ is standard normal and
       independent of $\mathbf z_\perp$, the failure probability conditional on
       each line is known exactly:
       $P_f^{(i)}=\Phi(-\beta^{(i)})$.

    $$\hat P_f=\frac1{N_L}\sum_{i=1}^{N_L}P_f^{(i)},\qquad
    \mathrm{Var}[\hat P_f]=\frac{1}{N_L(N_L-1)}\sum_{i=1}^{N_L}
    \left(P_f^{(i)}-\hat P_f\right)^2.$$

    Two ways of finding $\beta^{(i)}$ are available:

    - **Quadratic interpolation** (3 evaluations of $h$ per line): fit
      $a c^2+b c+d$ through $h$ at $c=3,4,5$ and take the real root closest to
      $c=4$.
    - **Root finding** (Brent's method on the exact $h$ along the line):
      more evaluations of $h$, but no interpolation error.
    """)


@app.cell
def _(mo):
    n_lines = mo.ui.dropdown(
        options={"10": 10, "100": 100, "1000": 1_000},
        value="100",
        label="Number of lines N_L",
    )
    root_method = mo.ui.dropdown(
        options=["Quadratic interpolation", "Root finding"],
        value="Quadratic interpolation",
        label="Intersection",
    )
    seed = mo.ui.number(start=0, stop=2**31 - 1, value=0, label="Random seed")
    mo.hstack([n_lines, root_method, seed], justify="start")
    return n_lines, root_method, seed


@app.cell
def _(alpha, h, n_lines, np, optimize, root_method, seed):
    c_nodes = np.array([3.0, 4.0, 5.0])
    N_L = n_lines.value
    rng = np.random.default_rng(seed.value)
    Z_sns = rng.standard_normal((N_L, 2))
    Z_perp = Z_sns - np.outer(Z_sns @ alpha, alpha)
    # h at c = 3, 4, 5 on every line, shape (N_L, 3)
    H_nodes = h(Z_perp[:, None, :] + c_nodes[None, :, None] * alpha)

    def beta_quadratic(h_values):
        a, b, d = np.linalg.solve(np.vander(c_nodes, 3), h_values)
        roots = np.roots([a, b, d])
        roots = roots[np.isreal(roots)].real
        if roots.size == 0:
            return np.inf if h_values.mean() > 0 else -np.inf
        return roots[np.argmin(np.abs(roots - c_nodes[1]))]

    def beta_exact(z_perp, c_bounds=(-10.0, 15.0)):
        def h_line(c):
            return h(z_perp + c * alpha)

        if h_line(c_bounds[0]) <= 0:
            return -np.inf
        if h_line(c_bounds[1]) > 0:
            return np.inf
        return optimize.brentq(h_line, *c_bounds, xtol=1e-10)

    if root_method.value == "Quadratic interpolation":
        beta_lines = np.array([beta_quadratic(_hv) for _hv in H_nodes])
    else:
        beta_lines = np.array([beta_exact(_z) for _z in Z_perp])
    return H_nodes, N_L, Z_perp, beta_lines, c_nodes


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
def _(N_L, beta_lines, np, stats):
    pf_lines = stats.norm.sf(beta_lines)
    pf = float(pf_lines.mean())
    std_pf = float(np.sqrt(np.sum((pf_lines - pf) ** 2) / (N_L * (N_L - 1))))
    cov_pf = std_pf / pf if pf > 0 else np.inf
    ls_result = {
        "pf": pf,
        "cov": cov_pf,
        "ci": (max(pf - 1.96 * std_pf, 0.0), pf + 1.96 * std_pf),
        "beta": float(-stats.norm.ppf(pf)) if pf > 0 else np.inf,
        "n_mcs": int(np.ceil((1 - pf) / (cov_pf**2 * pf))) if cov_pf > 0 else None,
    }
    return (ls_result,)


@app.cell(hide_code=True)
def _(N_L, ls_result, mo, pf_reference, root_method, stats):
    _r = ls_result
    _n_mcs = f"{_r['n_mcs']:,}" if _r["n_mcs"] is not None else "—"
    mo.md(f"""
    - **Number of lines** N_L = {N_L:,} ({root_method.value.lower()})
    - **LS probability of failure** P̂_f = {_r["pf"]:.6e}
    - **Coefficient of variation** δ = {_r["cov"]:.4f}
    - **95 % confidence interval** [{_r["ci"][0]:.6e}, {_r["ci"][1]:.6e}]
    - **Equivalent reliability index** β = −Φ⁻¹(P̂_f) = {_r["beta"]:.6f}
    - **Reference (numerical integration)** P_f = {pf_reference:.6e},
      β = {-stats.norm.ppf(pf_reference):.6f}

    Direct Monte Carlo would need about
    N ≈ (1 − P̂_f)/(δ² P̂_f) = **{_n_mcs}** samples to reach the same
    coefficient of variation.
    """)


@app.cell
def _(LogNorm, Z_perp, alpha, beta_lines, c_nodes, h, np, plt, z_ref):
    _n_show = min(10, len(Z_perp))
    _xx, _yy = np.meshgrid(np.linspace(-5, 5, 1001), np.linspace(-5, 5, 1001))
    _zz = np.stack((_xx, _yy), axis=-1)
    fig_lines, _ax = plt.subplots(figsize=(7, 6))
    _ax.contour(
        _xx,
        _yy,
        np.exp(-0.5 * (_xx**2 + _yy**2)) / (2 * np.pi),
        levels=np.logspace(-5, -1, 6),
        norm=LogNorm(),
        cmap="viridis",
    )
    _ax.contour(_xx, _yy, h(_zz), levels=[0], colors="black", linewidths=2)
    for _k in range(_n_show):
        _end = Z_perp[_k] + c_nodes[-1] * alpha
        _ax.plot(
            [Z_perp[_k, 0], _end[0]],
            [Z_perp[_k, 1], _end[1]],
            color="gray",
            lw=0.8,
            label=f"First {_n_show} lines" if _k == 0 else None,
        )
    _ax.scatter(
        Z_perp[:, 0],
        Z_perp[:, 1],
        s=10,
        color="tab:blue",
        label="Starting points z⊥",
    )
    _nodes = Z_perp[:, None, :] + c_nodes[None, :, None] * alpha
    _ax.scatter(
        _nodes[..., 0].ravel(),
        _nodes[..., 1].ravel(),
        s=10,
        color="tab:orange",
        label="Points at c = 3, 4, 5",
    )
    _finite = np.isfinite(beta_lines)
    _cross = Z_perp[_finite] + beta_lines[_finite, None] * alpha
    _ax.scatter(
        _cross[:, 0],
        _cross[:, 1],
        s=14,
        marker="x",
        color="tab:red",
        linewidths=1,
        label="Intersections with h = 0",
    )
    _ax.scatter(*z_ref, s=40, marker="s", color="black", label="z_ref")
    _ax.annotate(
        "",
        xy=2 * alpha,
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "black"},
    )
    _ax.set(
        xlabel="Z1",
        ylabel="Z2",
        title="Standard normal space: line sampling",
        xlim=(-5, 6),
        ylim=(-5, 5),
    )
    _ax.set_aspect("equal")
    _ax.legend(loc="upper left", fontsize="small")
    fig_lines.tight_layout()
    fig_lines


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Limit state along the lines

    The performance function along the first few lines is shown as a function of
    the coordinate $c$ along $\boldsymbol\alpha$, together with the quadratic
    interpolation through $c=3,4,5$. For this problem $h$ is almost linear along
    each line, so the interpolation error is small.
    """)


@app.cell
def _(H_nodes, Z_perp, alpha, c_nodes, h, np, plt):
    _c = np.linspace(2.0, 6.0, 200)
    fig_profile, _ax = plt.subplots(figsize=(7, 4.5))
    for _k in range(min(5, len(Z_perp))):
        _color = f"C{_k}"
        _ax.plot(
            _c,
            h(Z_perp[_k] + _c[:, None] * alpha),
            color=_color,
            lw=2,
            label="Exact h" if _k == 0 else None,
        )
        _coeff = np.linalg.solve(np.vander(c_nodes, 3), H_nodes[_k])
        _ax.plot(
            _c,
            np.polyval(_coeff, _c),
            color=_color,
            lw=1,
            ls="--",
            label="Quadratic interpolation" if _k == 0 else None,
        )
        _ax.scatter(c_nodes, H_nodes[_k], color=_color, s=20, zorder=3)
    _ax.axhline(0, color="black", lw=1)
    _ax.set(
        xlabel="Coordinate along the important direction c",
        ylabel="h [Pa]",
        title="Performance function along the first 5 lines",
    )
    _ax.legend()
    fig_profile.tight_layout()
    fig_profile


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Running the notebook

    From the repository root, run

    ```bash
    uv run marimo edit notebooks/04_ls_beam.py
    ```

    The Python environment and dependencies are managed by uv using
    pyproject.toml and uv.lock. Input values can be changed in the
    parameters cell. Line sampling is very efficient when the limit state is
    nearly linear in the standard normal space, since each line then contributes
    almost the same value Φ(−β⁽ⁱ⁾) and the variance of the estimator is small.
    """)


if __name__ == "__main__":
    app.run()
