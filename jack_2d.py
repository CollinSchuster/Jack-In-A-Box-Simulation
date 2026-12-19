import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="2D jack-in-a-box")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import sympy as sym
    from plotly.subplots import make_subplots
    from sympy.abc import t

    return go, make_subplots, mo, np, sym, t


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2D jack-in-a-box

    Converted from the original 2D notebook, with the impact handling rewritten so the
    jack cannot leave the box. Page numbers refer to the ME 314 textbook (Murphey,
    *Dynamics from Calculus and Geometry of Motion*).

    Units are SI and every angle is in radians.
    """)
    return


@app.cell
def _(np):
    # Parameters and starting state

    # Order used by every lambdified function: m_box, m_jack, L_box, L_j, amp_F, g
    DEFAULTS = dict(m_box=150.0, m_jack=2.0, L_box=8.0, L_j=1.0, amp_F=25000.0, g=9.8)

    TSPAN = (0.0, 10.0)
    DT = 0.0025  # the original notebook used 0.01
    MAX_REPEATS = 50  # retries allowed inside one time step before giving up

    # State: [x_box, y_box, theta_box, x_j, y_j, theta_j, then their six velocities]
    S0 = np.array([0, 0, 0, 0, 0, 0, 0, 0, -1.5, 0, 0, 0], dtype=float)

    def make_params(**changes):
        """Default parameters with any named changes, in lambdify order."""
        unknown = set(changes) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")
        return tuple(float({**DEFAULTS, **changes}[k]) for k in DEFAULTS)

    return DT, MAX_REPEATS, S0, TSPAN, make_params


@app.cell
def _(sym):
    # Rigid body transformations (pp. 97-106)

    bot = sym.Matrix([[0, 0, 0, 1]])  # always the bottom row of a rigid body transformation

    def rotation(theta):
        return sym.Matrix([
            [sym.cos(theta), -sym.sin(theta), 0],
            [sym.sin(theta), sym.cos(theta), 0],
            [0, 0, 1],
        ])

    def g_matrix(theta, x, y):
        return rotation(theta).row_join(sym.Matrix([x, y, 0])).col_join(bot)

    def side(body, L, i):
        """Transformation from a body's center to its numbered wall or mass.

        The body is named explicitly. The original compared L with L_box, which
        picked the wrong body whenever the two lengths were equal. Wall 1 was also
        offset by L in both x and y; it is offset in x only.
        """
        if body not in ("box", "jack"):
            raise ValueError(f"body must be 'box' or 'jack', not {body!r}")
        dx, dy = {1: (L, 0), 2: (0, -L), 3: (-L, 0), 4: (0, L)}[i]
        return sym.Matrix([[1, 0, 0, dx], [0, 1, 0, dy], [0, 0, 1, 0], [0, 0, 0, 1]])

    def unhat_m(m):
        """'Unhat' a 4x4 body velocity matrix into [v, omega]."""
        return sym.Matrix([m[0, 3], m[1, 3], m[2, 3], m[2, 1], m[0, 2], m[1, 0]])

    def inverse_m(m):
        rot = m[0:3, 0:3].T
        return rot.row_join(-rot * m[0:3, 3]).col_join(bot)

    return g_matrix, inverse_m, side, unhat_m


@app.cell
def _(sym, t):
    # Symbols. Masses and lengths stay symbolic through the whole derivation.
    m_box, m_jack, L_box, L_j, amp_F, g = sym.symbols(
        "m_box, m_jack, L_box, L_j, amp_F, g", positive=True
    )
    param_syms = [m_box, m_jack, L_box, L_j, amp_F, g]
    lambd = sym.symbols("lambda", real=True)

    x_box, y_box, theta_box = [sym.Function(_n)(t) for _n in ("x_box", "y_box", "theta_box")]
    x_j, y_j, theta_j = [sym.Function(_n)(t) for _n in ("x_j", "y_j", "theta_j")]

    # Configuration q
    q = sym.Matrix([x_box, y_box, theta_box, x_j, y_j, theta_j])
    q_d = q.diff(t)
    q_dd = q_d.diff(t)

    # Total mass of each body
    tot_m_box = 4 * m_box
    tot_m_jack = 4 * m_jack

    # Rotational inertia: 4 point masses, each a distance L from the center.
    # For the box these sit at the wall centers, not at the corners.
    I_bod_box = 4 * m_box * L_box**2
    I_bod_j = 4 * m_jack * L_j**2

    box_inert = sym.diag(tot_m_box, tot_m_box, tot_m_box, 0, 0, I_bod_box)
    j_inert = sym.diag(tot_m_jack, tot_m_jack, tot_m_jack, 0, 0, I_bod_j)

    # External forces: support cancelling the box's weight, and the shaking torque
    shake = amp_F * sym.cos(2 * sym.pi * t / 3)
    f_mat = sym.Matrix([0, tot_m_box * g, shake, 0, 0, 0])
    return (
        L_box, L_j, box_inert, f_mat, g, j_inert, lambd, param_syms, q, q_d, q_dd,
        theta_box, theta_j, tot_m_box, tot_m_jack, x_box, x_j, y_box, y_j,
    )


@app.cell
def _(
    L_box, L_j, g_matrix, inverse_m, side, t, theta_box, theta_j, unhat_m,
    x_box, x_j, y_box, y_j,
):
    # Transformations from the world to the box and jack, then wall-to-mass
    g_Wbox = g_matrix(theta_box, x_box, y_box)
    g_Wj = g_matrix(theta_j, x_j, y_j)

    g_Wbox_sides = [g_Wbox * side("box", L_box, _i) for _i in (1, 2, 3, 4)]
    g_Wj_masses = [g_Wj * side("jack", L_j, _i) for _i in (1, 2, 3, 4)]
    g_wall_mass = [[inverse_m(_gb) * _gj for _gj in g_Wj_masses] for _gb in g_Wbox_sides]

    # Body velocities
    V_b = unhat_m(inverse_m(g_Wbox) * g_Wbox.diff(t))
    V_j = unhat_m(inverse_m(g_Wj) * g_Wj.diff(t))
    return V_b, V_j, g_wall_mass


@app.cell
def _(
    V_b, V_j, box_inert, f_mat, g, j_inert, q, q_d, q_dd, sym, t, tot_m_box,
    tot_m_jack, y_box, y_j,
):
    # Lagrangian and forced Euler-Lagrange equations (pp. 45-50)
    _half = sym.Rational(1, 2)
    KE = sym.simplify(_half * V_j.T * j_inert * V_j + _half * V_b.T * box_inert * V_b)[0]
    V = g * tot_m_box * y_box + g * tot_m_jack * y_j
    Lagr = sym.simplify(KE - V)

    dL_dq = sym.Matrix([Lagr]).jacobian(q).T
    dLdq_d = sym.Matrix([Lagr]).jacobian(q_d).T
    eu_la = sym.Eq(dLdq_d.diff(t) - dL_dq, f_mat)
    el_sol = sym.solve(eu_la, list(q_dd), dict=True)[0]

    # Hamiltonian (p. 65)
    ham = (dLdq_d.T * q_d)[0] - Lagr

    # `ham` counts the box's weight, but the support force cancelling that weight is
    # external. Without shaking, the conserved energy leaves the box's weight out.
    energy = ham - g * tot_m_box * y_box
    return dLdq_d, el_sol, energy, eu_la, ham


@app.cell
def _(eu_la, mo):
    mo.vstack([mo.md("**Forced Euler–Lagrange equations**"), eu_la])
    return


@app.cell
def _(q, q_d, sym):
    # Plain symbols standing in for q, q_dot before impact, and q_dot after impact
    _names = ["x_box", "y_box", "theta_box", "x_jack", "y_jack", "theta_jack"]
    q_dum = list(sym.symbols(_names, real=True))
    qd_dum = list(sym.symbols([_n + "_dot" for _n in _names], real=True))
    plus_list = list(sym.symbols([_n + "_dot_plus" for _n in _names], real=True))

    # Velocities are replaced first: q(t) appears inside its own derivative
    dum_vars = list(zip(q_d, qd_dum)) + list(zip(q, q_dum))
    dum2plus_vars = list(zip(qd_dum, plus_list))
    return dum2plus_vars, dum_vars, plus_list, q_dum, qd_dum


@app.cell
def _(dum_vars, g_wall_mass, q_dum, sym):
    # Wall constraints: phi > 0 inside the box, 0 at contact, < 0 outside (p. 82).
    # Entry 3 of a wall-to-mass transformation is its x offset and entry 7 its y offset.
    # Walls 1 (right) and 4 (top) are approached from below, so their sign is flipped.
    _wall_axis = [(3, -1), (7, 1), (3, 1), (7, -1)]
    phi = sym.simplify(sym.Matrix([
        _sign * _gm[_entry]
        for _row, (_entry, _sign) in zip(g_wall_mass, _wall_axis)
        for _gm in _row
    ]).subs(dum_vars))
    dphi_dq = phi.jacobian(q_dum)
    return dphi_dq, phi


@app.cell
def _(
    dLdq_d, dphi_dq, dum2plus_vars, dum_vars, el_sol, energy, ham, lambd, param_syms,
    phi, q_d, q_dd, q_dum, qd_dum, sym, t,
):
    # Impact equations (p. 85): the momentum jump is lambda*Dphi, and H is unchanged
    _p_minus = dLdq_d.subs(dum_vars)
    _H_minus = ham.subs(dum_vars)
    _lhs = (_p_minus.subs(dum2plus_vars) - _p_minus).col_join(
        sym.Matrix([_H_minus.subs(dum2plus_vars) - _H_minus])
    )
    imp_list = [
        _lhs - (lambd * dphi_dq[_i, :].T).col_join(sym.zeros(1, 1))
        for _i in range(phi.rows)
    ]

    # One derivation; the parameters are arguments, so new values never re-derive
    _state = q_dum + qd_dum
    _acc = sym.Matrix([el_sol[_a] for _a in q_dd]).subs(dum_vars)
    acc_func = sym.lambdify([_state, t, param_syms], list(_acc), cse=True)
    phi_func = sym.lambdify([_state, param_syms], list(phi), cse=True)
    dphi_func = sym.lambdify([_state, param_syms], dphi_dq, cse=True)
    energy_func = sym.lambdify([_state, param_syms], energy.subs(dum_vars), cse=True)

    # sym.solve is worth using once, for an exact formula, but not at every impact.
    # The momentum equations give q_dot(+) = q_dot(-) + M^-1 Dphi^T lambda. Putting that
    # into H(+) = H(-) leaves one quadratic in lambda, where a = Dphi M^-1 Dphi^T and
    # b = Dphi q_dot(-). Its roots are 0 ("nothing happened") and the impact, -2b/a.
    _a, _b = sym.symbols("a, b", real=True)
    lambda_sol = next(_r for _r in sym.solve(_a * lambd**2 / 2 + _b * lambd, lambd) if _r != 0)
    lambda_func = sym.lambdify([_a, _b], lambda_sol)
    mass_func = sym.lambdify([_state, param_syms], dLdq_d.jacobian(q_d).subs(dum_vars))
    return acc_func, dphi_func, energy_func, imp_list, lambda_func, mass_func, phi_func


@app.cell
def _(
    MAX_REPEATS, acc_func, dphi_func, lambda_func, mass_func, np, phi_func,
):
    def dyn(s, time, params):
        return np.concatenate([s[6:], acc_func(s, time, params)])

    def integrate(f, xt, dt, time):
        """One RK4 step. Weights 1-2-2-1 as in the code on p. 90; the formula printed
        on p. 64 drops the 2s. Each stage uses its own time for the shaking torque."""
        k1 = dt * f(xt, time)
        k2 = dt * f(xt + k1 / 2, time + dt / 2)
        k3 = dt * f(xt + k2 / 2, time + dt / 2)
        k4 = dt * f(xt + k3, time + dt)
        return xt + (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def impact_condition(s_valid, s_trial, params):
        """Compare the last valid state with a trial step.

        Returns (violated, contact). `contact` is the deepest violated constraint that
        is being approached (Dphi . q_dot < 0) at the last valid state, or None if
        every violated constraint is currently receding.
        """
        phi_trial = np.array(phi_func(s_trial, params))
        if not np.all(np.isfinite(phi_trial)):
            raise FloatingPointError("the trial step produced a non-finite state")
        violated = np.flatnonzero(phi_trial <= 0)
        if violated.size == 0:
            return False, None
        rate = dphi_func(s_valid, params) @ s_valid[6:]
        approaching = violated[rate[violated] < 0]
        if approaching.size == 0:
            return True, None
        return True, int(approaching[np.argmin(phi_trial[approaching])])

    def impact_update(s, contact, params):
        """Apply the nonzero solution of the impact equations (p. 85) at state s."""
        D = dphi_func(s, params)[contact]
        Minv_D = np.linalg.solve(mass_func(s, params), D)
        lam = lambda_func(D @ Minv_D, D @ s[6:])
        # The wall can push but not pull (p. 85), so lambda must be positive
        if not lam > 0:
            raise RuntimeError(f"no pushing impact found for constraint {contact}")
        return np.concatenate([s[:6], s[6:] + Minv_D * lam])

    def simulate(f, s0, tspan, dt, params, max_repeats=MAX_REPEATS):
        """Algorithm 3 (p. 98): a step is kept only if every phi is still positive.

        When a trial step leaves the box, go back to the last valid state, apply the
        impact there and try again (p. 92). If no violated wall is being approached,
        the contact starts part-way through the step, so retry with half the step.

        Returns (tvec, traj, impacts); impacts holds (time, constraint number).
        """
        n_steps = round((tspan[1] - tspan[0]) / dt)
        tvec = tspan[0] + dt * np.arange(n_steps + 1)
        traj = np.zeros((len(s0), n_steps + 1))
        x = np.array(s0, dtype=float)
        if min(phi_func(x, params)) <= 0:
            raise ValueError("the jack does not start inside the box")
        traj[:, 0] = x
        impacts = []
        for i in range(n_steps):
            done, h, repeats = 0.0, dt, 0
            while done < dt:
                now = tvec[i] + done
                trial = integrate(lambda s, time: f(s, time, params), x, h, now)
                violated, contact = impact_condition(x, trial, params)
                if not violated:
                    x = trial
                    done = dt if h >= dt - done else done + h
                    h = dt - done
                    continue
                repeats += 1
                if repeats > max_repeats:
                    raise RuntimeError(
                        f"impact not resolved after {max_repeats} tries at t = {now:.4f} s"
                    )
                if contact is None:
                    h /= 2
                else:
                    x = impact_update(x, contact, params)
                    impacts.append((now, contact))
            traj[:, i + 1] = x
        return tvec, traj, impacts

    return dyn, impact_condition, impact_update, integrate, simulate


@app.cell
def _(DT, S0, TSPAN, dyn, make_params, simulate):
    params_run = make_params()
    tvec_run, traj_run, impacts_run = simulate(dyn, S0, TSPAN, DT, params_run)
    return impacts_run, params_run, traj_run, tvec_run


@app.cell
def _(impacts_run, mo, np, params_run, phi_func, traj_run):
    _closest = min(min(phi_func(_s, params_run)) for _s in traj_run.T)
    mo.md(
        f"**{len(impacts_run)} impacts.** Smallest distance from any jack mass to a wall "
        f"at any saved step: **{_closest:.2e} m** (positive means inside the box). "
        f"Fastest box spin: {np.abs(traj_run[8]).max():.2f} rad/s."
    )
    return


@app.cell
def _(go, np):
    def animate(tvec, traj, params, fps=30):
        """Plotly animation, drawn at about `fps` frames per second."""
        L_b, L_jack = params[2], params[3]
        every = max(1, round(1 / (fps * (tvec[1] - tvec[0]))))
        corners = L_b * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]])
        masses = L_jack * np.array([[1, 0], [0, -1], [-1, 0], [0, 1]])
        colors = ["red", "blue", "purple", "orange"]

        def place(points, x, y, theta):
            c, s = np.cos(theta), np.sin(theta)
            return points @ np.array([[c, s], [-s, c]]) + [x, y]

        def draw(k):
            box = place(corners, *traj[0:3, k])
            jack = place(masses, *traj[3:6, k])
            arms = np.array([jack[0], jack[2], [np.nan, np.nan], jack[1], jack[3]])
            return [
                go.Scatter(x=box[:, 0], y=box[:, 1], mode="lines", name="Box",
                           line=dict(color="black", width=3)),
                go.Scatter(x=arms[:, 0], y=arms[:, 1], mode="lines", name="Jack",
                           line=dict(color="teal", width=3)),
                go.Scatter(x=jack[:, 0], y=jack[:, 1], mode="markers", name="Jack masses",
                           marker=dict(color=colors, size=9)),
            ]

        shown = range(0, traj.shape[1], every)
        reach = np.sqrt(2) * L_b + 1
        mid = traj[0:2]
        frame_ms = 1000 * every * (tvec[1] - tvec[0])
        now = dict(mode="immediate", transition=dict(duration=0))
        fig = go.Figure(
            data=draw(0),
            frames=[go.Frame(data=draw(k), name=f"{tvec[k]:.2f}") for k in shown],
        )
        fig.update_layout(
            title="Box with jack", height=650,
            xaxis=dict(range=[mid[0].min() - reach, mid[0].max() + reach], title="x (m)"),
            yaxis=dict(range=[mid[1].min() - reach, mid[1].max() + reach], title="y (m)",
                       scaleanchor="x"),
            updatemenus=[dict(type="buttons", buttons=[
                dict(label="Play", method="animate",
                     args=[None, dict(frame=dict(duration=frame_ms, redraw=False),
                                      fromcurrent=True, **now)]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), **now)]),
            ])],
        )
        return fig

    return (animate,)


@app.cell
def _(animate, params_run, traj_run, tvec_run):
    animate(tvec_run, traj_run, params_run)
    return


@app.cell
def _(make_subplots, traj_run, tvec_run):
    # traj rows: 0-2 box position, 3-5 jack position, 6-8 box velocity, 9-11 jack velocity
    _groups = ["Box position", "Jack position", "Box velocity", "Jack velocity"]
    _names = ["x (m)", "y (m)", "θ (rad)", "ẋ (m/s)", "ẏ (m/s)", "θ̇ (rad/s)"]
    _colors = ["#2563EB", "#D97706", "#059669"]
    fig_states = make_subplots(rows=2, cols=2, subplot_titles=_groups, shared_xaxes=True)
    for _r in range(12):
        _group = _r // 3
        fig_states.add_scatter(
            x=tvec_run[::4], y=traj_run[_r, ::4], name=_names[_r % 3 + 3 * (_group // 2)],
            legendgroup=_groups[_group], legendgrouptitle_text=_groups[_group],
            line=dict(color=_colors[_r % 3], width=1.5),
            row=_group // 2 + 1, col=_group % 2 + 1,
        )
    fig_states.update_xaxes(title_text="time (s)", row=2)
    fig_states.update_layout(height=650)
    fig_states
    return


if __name__ == "__main__":
    app.run()
