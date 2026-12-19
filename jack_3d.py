# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.26.1",
#     "numpy==2.4.3",
#     "sympy==1.14.0",
#     "plotly==6.5.0",
#     "anywidget==0.11.0",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="3D jack-in-a-box")


@app.cell
def _():
    import math
    from types import SimpleNamespace

    import marimo as mo
    import numpy as np
    import sympy as sym

    return SimpleNamespace, math, mo, np, sym


@app.cell
def _(math):
    # ==================================================================================
    # HOW THE SLIDER VALUES GET INTO THE EQUATIONS, AND WHY A RUN IS SO FAST
    # ==================================================================================
    # Search this file for "SLIDER STEP" to jump to each place.
    #
    # SLIDER STEP 1  INPUTS, just below: the name, unit, default and limits of each slider.
    # SLIDER STEP 2  `sliders = {...}`: one mo.ui.slider per row of INPUTS. Moving a slider
    #                calls its on_change function, which stores the number in
    #                memory["values"], for example memory["values"]["L_b"] = 0.35.
    #                No physics runs at this point; only the still picture is redrawn.
    # SLIDER STEP 3  Pressing Play raises `request` in the browser. The Python cell that
    #                watches it copies memory["values"] and calls simulate(...).
    # SLIDER STEP 4  make_params(values), just below, turns those numbers into the tuple
    #                (m_j, m_b, L_j, L_b, A, g, r_ball). start_angle turns the angle
    #                slider into radians for the starting rotation of the box.
    # SLIDER STEP 5  simulate(EQ, params, ...) hands that tuple to every fast function:
    #                EQ.acc, EQ.phi, EQ.dphi and EQ.mass. The numbers replace the symbols
    #                there and nowhere else.
    #
    # Why it is fast:
    #
    # 1. The algebra is done once, when the page opens. derive() keeps m_j, m_b, L_j, L_b
    #    and A as symbols, so one solution covers every slider setting. The notebook put
    #    numbers in first, so any change meant deriving everything again.
    # 2. sym.lambdify turns each solved formula into a plain Python function. Calling it is
    #    ordinary arithmetic, with no algebra. cse=True computes repeated terms only once.
    # 3. The impact equations are solved once with letters, giving lambda = -2 b / a. Each
    #    impact then costs about 0.02 ms. Calling sym.solve at every impact, as the
    #    notebook did, took about 570 ms each in a timing test.
    # 4. The size of the job is fixed: 10 s / 0.0025 s = 4,000 steps, 4 acceleration
    #    evaluations each, plus a few retries per impact. That is about 0.25 s on the Mac
    #    this was written on, and about 1 s inside a browser.
    # 5. The whole run is finished BEFORE playback starts. The browser receives the stored
    #    positions and rotations and only draws them.
    # ==================================================================================

    # Fixed values. SI units; every angle is in radians unless its name says degrees.
    GRAVITY = 9.8
    DT = 0.0025  # time step, s
    T_END = 10.0  # length of a run, s
    SHAKE_PERIOD = 3  # s
    # The shaking torque is A*cos(2*pi*t / SHAKE_PERIOD), about the world z axis
    BALL_RADIUS = 0.02  # each jack mass is a small ball, m
    MAX_REPEATS = 200  # retries allowed inside one time step before giving up
    FPS = 50  # playback frames per second

    # Starting state: both bodies at the origin, box at rest apart from its spin. The spin
    # is a slider ("spin_0"); this is its default, -1.5 rad/s, as in the original notebook.
    # With the spin and the shake strength both 0, only the jack's hits move the box.
    BOX_SPIN = -1.5  # about z, rad/s
    JACK_TILT = (0.3, 0.2, 0.1)  # rotation vector, rad
    JACK_VELOCITY = (0.0, 0.0, 0.5)  # m/s

    # SLIDER STEP 1. symbol: (label, unit, default, low, high, step).
    # Lengths are shown in centimeters, which is easier to read for a box at most 100 cm
    # wide. make_params converts them to meters, so the physics stays in SI units.
    # L_b is a half-width, so its 50 cm limit makes the box at most 100 cm wide. The
    # longest jack reaches 12 + 2 = 14 cm, so it always fits the smallest box (25 cm).
    # A negative shake strength turns the torque the other way (see "Shake direction").
    INPUTS = {
        "m_j": ("Jack mass, each ball", "kg", 0.05, 0.02, 0.2, 0.01),
        "m_b": ("Box mass, each wall", "kg", 2.0, 1.0, 5.0, 0.1),
        "L_j": ("Jack arm length", "cm", 8.0, 4.0, 12.0, 0.5),
        "L_b": ("Box half-width", "cm", 40.0, 25.0, 50.0, 1.0),
        "theta_0": ("Box starting angle", "°", 0, -180, 180, 5),
        "spin_0": ("Box starting spin", "rad/s", BOX_SPIN, -3.0, 3.0, 0.1),
        "A": ("Shake strength", "N·m", 3.0, -5.0, 5.0, 0.1),
    }
    CM = 0.01  # meters per centimeter
    DEFAULTS = {_k: _v[2] for _k, _v in INPUTS.items()}

    def make_params(values, ball_radius=BALL_RADIUS):
        """SLIDER STEP 4. Numbers for the symbols (m_j, m_b, L_j, L_b, A, g, r_ball), with
        the slider lengths converted from centimeters to meters.

        The order must match `_params` in the derivation cell, because the fast functions
        match numbers to symbols by position.
        """
        v = {**DEFAULTS, **values}
        numbers = [v["m_j"], v["m_b"], CM * v["L_j"], CM * v["L_b"], v["A"], GRAVITY, ball_radius]
        return tuple(float(n) for n in numbers)

    def start_angle(values):
        """theta_box at t = 0. The slider is in degrees and the physics is in radians."""
        return math.radians({**DEFAULTS, **values}["theta_0"])

    def start_spin(values):
        """The box's angular velocity about z at t = 0, rad/s (negative is clockwise)."""
        return float({**DEFAULTS, **values}["spin_0"])

    return (
        BALL_RADIUS, BOX_SPIN, CM, DEFAULTS, DT, FPS, GRAVITY, INPUTS, JACK_TILT, JACK_VELOCITY,
        MAX_REPEATS, SHAKE_PERIOD, T_END, make_params, start_angle, start_spin,
    )


@app.cell
def _(sym):
    # Rigid body geometry in SE(3) (pp. 97-110). These are the notebook's helpers with a
    # full 3D rotation in place of the single angle theta.

    def hat(w):
        """Vector to skew-symmetric matrix (p. 107), built so that hat(w) * r = w x r."""
        return sym.Matrix([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

    def unhat(m):
        """Inverse of hat: read (w_x, w_y, w_z) back out of the skew-symmetric matrix."""
        return sym.Matrix([m[2, 1], m[0, 2], m[1, 0]])

    def g_matrix(R, p):
        """4x4 rigid body transformation (p. 103).

            g = [ R  p ]      g * [r; 1] = [p + R r; 1]
                [ 0  1 ]

        It takes a point r in body coordinates to its place in the world.
        """
        return R.row_join(sym.Matrix(p)).col_join(sym.Matrix([[0, 0, 0, 1]]))

    def inverse_m(m):
        """World back to body coordinates: g^-1 = [R^T, -R^T p; 0, 1]. It uses
        R^-1 = R^T, which is true of every rotation, so no matrix is inverted."""
        rot = m[0:3, 0:3].T
        return rot.row_join(-rot * m[0:3, 3]).col_join(sym.Matrix([[0, 0, 0, 1]]))

    def exp_2nd_order(w):
        """Matrix exponential of hat(w), kept to second order in w (p. 107):

            exp(hat(w)) = I + hat(w) + hat(w)^2 / 2 + ...

        Second order is enough for an exact answer. Euler-Lagrange takes at most one
        derivative with respect to w and one with respect to time before w is set to 0,
        so every term of third order or higher still contains a w and vanishes.
        """
        return sym.eye(3) + hat(w) + hat(w) ** 2 / 2

    return exp_2nd_order, g_matrix, hat, inverse_m, unhat


@app.cell
def _(SHAKE_PERIOD, SimpleNamespace, exp_2nd_order, g_matrix, inverse_m, sym, unhat):
    # THE DERIVATION, in the order used in the textbook:
    #   1 coordinates  2 energies  3 Euler-Lagrange  4 constraints phi  5 impacts
    # All masses and lengths stay symbolic. Nothing below runs again when a slider moves.
    # Suffix _b means box and _j means jack: p_b = (x_box, y_box, z_box).
    m_j, m_b, L_j, L_b, A, g, r_ball = sym.symbols("m_j m_b L_j L_b A g r_ball", positive=True)
    t = sym.symbols("t", real=True)
    _params = [m_j, m_b, L_j, L_b, A, g, r_ball]

    # Unit vectors from a body's center to its six point masses. A ball sits at L_j * axis
    # and a wall center at L_b * axis. (0, -1, 0) is the wall drawn as the box's bottom.
    ALL_AXES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]

    def derive(axes=ALL_AXES):
        """Derive the equations once and return them as fast numerical functions.

        `axes` are the unit directions holding one jack mass and one box wall each.
        The app uses all six; the planar test uses the four in the original plane.

        Each rotation is written R*exp(hat(w)). R is the orientation at the start of the
        step and w is a small local coordinate, reset to zero every step. Coordinate
        independence (pp. 55-61) is what allows a new choice of coordinates each step.
        """
        axes = [sym.Matrix(a) for a in axes]

        def vec(name):
            return sym.Matrix(sym.symbols(f"{name}_x {name}_y {name}_z", real=True))

        # 1. COORDINATES. Twelve of them, where the planar notebook had six:
        #    q = (x_box, y_box, z_box, w_box(3), x_jack, y_jack, z_jack, w_jack(3)).
        #    qd holds the velocities, with omega the angular velocity in body axes.
        R_b = sym.Matrix(3, 3, sym.symbols("Rb_:9", real=True))
        R_j = sym.Matrix(3, 3, sym.symbols("Rj_:9", real=True))
        p_b, w_b, p_j, w_j = (vec(n) for n in ("pb", "wb", "pj", "wj"))
        q = sym.Matrix([p_b, w_b, p_j, w_j])
        qd = sym.Matrix([vec(n) for n in ("vb", "omega_b", "vj", "omega_j")])
        qdd = sym.Matrix([vec(n) for n in ("ab", "alpha_b", "aj", "alpha_j")])
        here = {w: 0 for w in [*w_b, *w_j]}  # evaluate at w = 0

        def d_dt(expr):
            """Time derivative by the chain rule:
            d/dt f(q, qd, t) = df/dt + (df/dq) qd + (df/dqd) qdd."""
            return expr.diff(t) + (expr.jacobian(q) * qd + expr.jacobian(qd) * qdd)

        def kinetic(mass, length, R, w, pdot):
            """Sum of m|v|^2/2 over the point masses (p. 109).

            A mass at r in the body is at p + R E r in the world, with E = exp(hat(w)).
            R is fixed during a step, so its velocity is v = pdot + R Edot r, and

                |v|^2 = |pdot|^2 + 2 pdot.(R Edot r) + |Edot r|^2

            The last term has no R because R^T R = I: rotating a vector keeps its length.
            The middle term cancels in the sum, since masses come in pairs at +r and -r.
            """
            E = exp_2nd_order(w)
            Edot = d_dt(E.reshape(9, 1)).reshape(3, 3)
            total = 0
            for a in axes:
                spin = Edot * (length * a)
                total += mass * (pdot.dot(pdot) + 2 * pdot.dot(R * spin) + spin.dot(spin)) / 2
            return sym.expand(total)

        # 2. ENERGIES. Total masses are M_b = 6 m_b and M_j = 6 m_j. At w = 0 the sums give
        #    KE = M_b|v_box|^2/2 + I_b|omega_box|^2/2 + M_j|v_jack|^2/2 + I_j|omega_jack|^2/2
        #    with I = 4 m L^2: of the six masses, the four off a given axis are at distance
        #    L from it, and the two on the axis add nothing.
        #    V = M_b g y_box + M_j g y_jack, because y is up.
        n = len(axes)
        M_b, M_j = n * m_b, n * m_j
        KE = kinetic(m_b, L_b, R_b, w_b, qd[0:3, 0]) + kinetic(m_j, L_j, R_j, w_j, qd[6:9, 0])
        V = M_b * g * p_b[1] + M_j * g * p_j[1]
        Lagr = KE - V

        # 3. FORCED EULER-LAGRANGE EQUATIONS (pp. 45-50):
        #        d/dt (dL/dqd) - dL/dq = external force
        #    The external force has two parts, both acting on the box only:
        #      y_box row: +M_b g, a support force that cancels the box's own weight;
        #      w_box rows: the shaking torque tau. It is about the world z axis, so R_b^T
        #      turns it into box axes, to match omega_box.
        #    Written out, the twelve equations reduce to:
        #        x_box'' = 0        y_box'' = 0        z_box'' = 0
        #        4 m_b L_b^2 * omega_box' = R_b^T tau
        #        x_jack'' = 0       y_jack'' = -g      z_jack'' = 0
        #        omega_jack' = 0
        #    The gyroscopic term omega x (I omega) is zero here because I is the same about
        #    every axis. So all the coupling between the bodies comes from the impacts.
        tau = sym.Matrix([0, 0, A * sym.cos(2 * sym.pi * t / SHAKE_PERIOD)])
        force = sym.Matrix([0, M_b * g, 0, *(R_b.T * tau), 0, 0, 0, 0, 0, 0])
        dL_dqd = sym.Matrix([Lagr]).jacobian(qd).T
        euler_lagrange = sym.expand(
            (d_dt(dL_dqd) - sym.Matrix([Lagr]).jacobian(q).T - force).subs(here)
        )
        # Rearrange for the accelerations. One symbolic solve, done here and never again.
        solved = sym.solve(list(euler_lagrange), list(qdd), dict=True)[0]
        acceleration = [sym.factor_terms(solved[a]) for a in qdd]

        # Check the meaning of w_dot (the notebook's unhat(g^-1 g_dot)).
        # At w = 0, w_dot is the body angular velocity: unhat(exp(-w) d/dt exp(w)) = w_dot
        E = exp_2nd_order(w_b)
        spin_matrix = E.T * d_dt(E.reshape(9, 1)).reshape(3, 3)
        assert unhat(spin_matrix.subs(here)) == qd[3:6, 0]

        # 4. CONSTRAINT for one wall (outward normal nrm) and one jack ball (at r), both in
        #    body coordinates (p. 82):
        #        b = g_Wbox^-1 g_Wjack r = R_b^T (p_j + R_j r - p_b)   ball, seen by the box
        #        phi = L_b - r_ball - nrm.b                            gap left to the wall
        #    phi > 0 inside, 0 at contact, < 0 outside. Contact is where the ball's surface,
        #    not its center, meets the wall, which is why r_ball is subtracted.
        #    Example, the bottom wall with nrm = (0, -1, 0): phi = L_b - r_ball + b_y.
        nrm, r = vec("n"), vec("r")
        g_Wb = g_matrix(R_b * exp_2nd_order(w_b), p_b)
        g_Wj = g_matrix(R_j * exp_2nd_order(w_j), p_j)
        b = (inverse_m(g_Wb) * g_Wj * sym.Matrix([*r, 1]))[0:3, 0]
        phi = L_b - r_ball - nrm.dot(b)
        # Dphi = d(phi)/dq, one number per coordinate. It points the way a wall can push:
        #   box:  (R_b nrm,  b x nrm)        jack: (-R_b nrm,  -r x R_j^T R_b nrm)
        # The two position parts are equal and opposite, which is Newton's third law.
        # Dphi.qd is then d(phi)/dt, the rate at which the gap is opening.
        Dphi = sym.Matrix([phi]).jacobian(q).subs(here)

        pose = [list(p_b), list(R_b), list(p_j), list(R_j)]
        phi_here = phi.subs(here)
        # 6 walls x 6 balls = 36 gaps. Number k is wall k // 6 and ball k % 6.
        all_phi = [
            phi_here.subs({**dict(zip(nrm, wall)), **dict(zip(r, L_j * mass))}, simultaneous=True)
            for wall in axes for mass in axes
        ]
        # Mass matrix: p = dL/dqd = M qd, with
        # M = diag(M_b x3, 4 m_b L_b^2 x3, M_j x3, 4 m_j L_j^2 x3)
        mass_diag = dL_dqd.jacobian(qd).subs(here)
        assert mass_diag.is_diagonal()

        # 5. IMPACT (p. 85). (-) is just before and (+) just after:
        #        p(+) - p(-) = lambda Dphi^T     momentum jumps along Dphi only
        #        H(+) = H(-)                     energy is unchanged
        #    The first gives  qd(+) = qd(-) + lambda M^-1 Dphi^T.  Position does not change
        #    during an impact, so V is unchanged and H compares kinetic energy only:
        #        (1/2) qd(+)^T M qd(+) - (1/2) qd(-)^T M qd(-) = 0
        #    Substituting qd(+) and cancelling leaves
        #        (1/2) a lambda^2 + b lambda = 0
        #        a = Dphi M^-1 Dphi^T  (always > 0),   b = Dphi qd(-)  (< 0 when approaching)
        #    Its roots are lambda = 0 ("nothing happened") and the impact, lambda = -2 b / a.
        #    As a check, the gap rate afterwards is b + lambda a = -b: a perfect bounce.
        a_, b_, lam = sym.symbols("a b lambda", real=True)
        lam_sol = next(s for s in sym.solve(a_ * lam**2 / 2 + b_ * lam, lam) if s != 0)

        def fast(args, expr):
            """Turn a formula into a plain Python function of numbers."""
            return sym.lambdify(args, expr, modules="math", cse=True)

        return SimpleNamespace(
            n=n, axes=[tuple(float(c) for c in a) for a in axes], params=_params,
            acceleration=acceleration, euler_lagrange=euler_lagrange, lam_sol=lam_sol,
            Dphi=Dphi, qd=qd, R_b=R_b,
            acc=fast([list(R_b), list(qd), t, _params], acceleration),
            phi=fast([*pose, _params], all_phi),
            dphi=fast([list(nrm), list(r), *pose, _params], list(Dphi)),
            mass=fast([_params], [mass_diag[i, i] for i in range(12)]),
            lam=fast([a_, b_], lam_sol),
        )

    return (derive,)


@app.cell
def _(derive):
    EQ = derive()
    return (EQ,)


@app.cell
def _(BOX_SPIN, JACK_TILT, JACK_VELOCITY, MAX_REPEATS, SimpleNamespace, math, np):
    # Simulation. Plain Python numbers are used in the inner loop because NumPy is slow on
    # 3-vectors. A 3x3 matrix is a flat list of 9 numbers, row by row.

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    def exp_so3(w):
        """Exact matrix exponential of hat(w) (pp. 107-108), so R stays a rotation.

        Rodrigues' formula, with angle = |w|:
            exp(hat(w)) = I + s hat(w) + c hat(w)^2
            s = sin(angle) / angle,   c = (1 - cos(angle)) / angle^2
        For a tiny angle both are 0/0, so their series 1 - angle^2/6 and
        1/2 - angle^2/24 are used instead.
        """
        x, y, z = w
        sq = x * x + y * y + z * z
        if sq < 1e-12:
            s, c = 1 - sq / 6, 0.5 - sq / 24
        else:
            angle = math.sqrt(sq)
            s, c = math.sin(angle) / angle, (1 - math.cos(angle)) / sq
        return [
            1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y,
            c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x,
            c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y),
        ]

    def matmul(a, b):
        return [
            a[i] * b[j] + a[i + 1] * b[j + 3] + a[i + 2] * b[j + 6]
            for i in (0, 3, 6) for j in (0, 1, 2)
        ]

    def w_rate(w, omega):
        """Rate of the local coordinate w when the body spins at omega:

            w_dot = omega + (w x omega)/2 + (w x (w x omega))/12 + ...

        It equals omega at w = 0. The extra terms matter in the later stages of RK4, where
        w is not zero. Over one step w is small, so the dropped terms are negligible.
        """
        c = cross(w, omega)
        cc = cross(w, c)
        return [omega[i] + c[i] / 2 + cc[i] / 12 for i in (0, 1, 2)]

    def start_state(theta_0, tilt=JACK_TILT, velocity=JACK_VELOCITY, spin=BOX_SPIN):
        """State: (box position, box rotation, jack position, jack rotation, velocities).

        The 12 velocities are in the order of qd: box velocity, box angular velocity in
        box axes, jack velocity, jack angular velocity in jack axes. `spin` is the box's
        starting angular velocity about z, from the "Box starting spin" slider. It is
        motion, not a force: the box keeps it until the torque or a hit changes it.
        """
        v = [0.0, 0.0, 0.0, 0.0, 0.0, float(spin), *map(float, velocity), 0.0, 0.0, 0.0]
        return [0.0] * 3, exp_so3([0, 0, theta_0]), [0.0] * 3, exp_so3(tilt), v

    def rk4_step(eq, state, time, h, params):
        """One RK4 step (weights 1-2-2-1, p. 90) in the local coordinates
        (p_b, w_b, p_j, w_j), each stage using its own time for the shaking torque.

            k1 = f(x, t)                    k2 = f(x + h k1/2, t + h/2)
            k3 = f(x + h k2/2, t + h/2)     k4 = f(x + h k3, t + h)
            x(t + h) = x + h (k1 + 2 k2 + 2 k3 + k4) / 6

        Below, z1..z4 are the coordinate parts of k1..k4 and a1..a4 the velocity parts.
        dz is the change in coordinates over the step, so positions are added but
        rotations are multiplied: R_new = R exp(hat(w)). Then w starts again from zero.
        """
        pb, Rb, pj, Rj, v = state

        def rates(dz, dv, when):
            """f(x, t) with the state moved by (dz, dv) from the start of the step."""
            u = [v[i] + dv[i] for i in range(12)]
            zdot = [*u[0:3], *w_rate(dz[3:6], u[3:6]), *u[6:9], *w_rate(dz[9:12], u[9:12])]
            return zdot, eq.acc(matmul(Rb, exp_so3(dz[3:6])), u, when, params)

        zero = [0.0] * 12
        half = h / 2
        z1, a1 = rates(zero, zero, time)
        z2, a2 = rates([half * x for x in z1], [half * x for x in a1], time + half)
        z3, a3 = rates([half * x for x in z2], [half * x for x in a2], time + half)
        z4, a4 = rates([h * x for x in z3], [h * x for x in a3], time + h)
        dz = [h * (z1[i] + 2 * z2[i] + 2 * z3[i] + z4[i]) / 6 for i in range(12)]
        dv = [h * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]) / 6 for i in range(12)]
        return (
            [pb[i] + dz[i] for i in range(3)], matmul(Rb, exp_so3(dz[3:6])),
            [pj[i] + dz[6 + i] for i in range(3)], matmul(Rj, exp_so3(dz[9:12])),
            [v[i] + dv[i] for i in range(12)],
        )

    def gradient(eq, state, contact, params):
        """Dphi for contact number k, which is wall k // 6 and ball k % 6. The ball is at
        r = L_j * axis in the jack, and params[2] is L_j."""
        wall, ball = divmod(contact, eq.n)
        r = [params[2] * c for c in eq.axes[ball]]
        return eq.dphi(eq.axes[wall], r, *state[:4], params)

    def find_contact(eq, state, phi_trial, params):
        """Deepest violated constraint that is being approached.

        rate = Dphi.qd = d(phi)/dt. Negative means the gap is closing. Skipping contacts
        with rate >= 0 stops one bounce from being applied twice.
        """
        violated = sorted((p, k) for k, p in enumerate(phi_trial) if p <= 0)
        for _, k in violated:
            D = gradient(eq, state, k, params)
            rate = sum(d * u for d, u in zip(D, state[4]))
            if rate < 0:
                return k, D, rate
        return None

    def impact_update(eq, state, D, rate, mass):
        """The nonzero solution of the impact equations (p. 85).

            qd(+) = qd(-) + lambda M^-1 Dphi^T,   lambda = -2 b / a
            a = sum(Dphi_i^2 / M_i),   b = rate = Dphi.qd(-)

        M is diagonal, so dividing by it is one division per coordinate. For example
            y_box_dot(+) = y_box_dot(-) + lambda Dphi_y_box / (6 m_b)
        Positions and rotations are returned unchanged.
        """
        Minv_D = [d / m for d, m in zip(D, mass)]
        lam = eq.lam(sum(d * x for d, x in zip(D, Minv_D)), rate)
        if not lam > 0:  # the wall can push but not pull (p. 85)
            raise RuntimeError("no pushing impact was found for an approaching contact")
        return (*state[:4], [u + lam * x for u, x in zip(state[4], Minv_D)])

    def simulate(eq, params, state, dt, t_end, max_repeats=MAX_REPEATS):
        """Algorithm 3 (p. 98). A step is kept only if all the phi values are positive, so
        the jack cannot be outside the box at any saved step.

        Otherwise go back to the last valid state, apply the impact there and retry
        (p. 92). If no violated wall is being approached yet, the contact starts part-way
        through the step, so retry with half the step.

        SLIDER STEP 5: `params` is the tuple of slider values from make_params.

        Names used below, for step i, which covers i*dt to (i+1)*dt:
            done  how much of the step is already finished
            h     size of the next trial, which is all that is left unless it was halved
            now   the actual time, used by the shaking torque
        """
        if min(eq.phi(*state[:4], params)) <= 0:
            raise ValueError("the jack does not fit inside the box")
        mass = eq.mass(params)
        steps = round(t_end / dt)
        states, impacts, first = [state], [], None
        for i in range(steps):
            done, h, repeats = 0.0, dt, 0
            while done < dt:
                now = i * dt + done
                trial = rk4_step(eq, state, now, h, params)
                phi = eq.phi(*trial[:4], params)
                if min(phi) > 0:
                    state = trial
                    done = dt if h >= dt - done else done + h
                    h = dt - done
                    continue
                if not all(map(math.isfinite, phi)):
                    raise FloatingPointError(f"the motion became non-finite at t = {now:.4f} s")
                repeats += 1
                if repeats > max_repeats:
                    raise RuntimeError(
                        f"an impact was not resolved after {max_repeats} tries at t = {now:.4f} s"
                    )
                found = find_contact(eq, state, phi, params)
                if found is None:
                    h /= 2
                else:
                    contact, D, rate = found
                    before = state
                    state = impact_update(eq, state, D, rate, mass)
                    impacts.append((now, contact))
                    # Kept so the page can show one impact worked out with its numbers
                    first = first or SimpleNamespace(
                        time=now, contact=contact, D=D, rate=rate, before=before[4], after=state[4]
                    )
            states.append(state)
        return SimpleNamespace(
            t=dt * np.arange(steps + 1), params=params, impacts=impacts, states=states,
            first_impact=first,
            p_b=np.array([s[0] for s in states]),
            R_b=np.array([s[1] for s in states]).reshape(-1, 3, 3),
            p_j=np.array([s[2] for s in states]),
            R_j=np.array([s[3] for s in states]).reshape(-1, 3, 3),
            v=np.array([s[4] for s in states]),
        )

    return exp_so3, gradient, impact_update, rk4_step, simulate, start_state


@app.cell
def _(JACK_TILT, SimpleNamespace, np):
    def conserved(eq, run):
        """Quantities from Noether's theorem (pp. 71-76) and energy (pp. 65-70).

        The support force and shaking torque are external. Neither pushes sideways nor
        twists about the vertical y axis, so p_x, p_z and L_y stay conserved. Energy
        leaves out the box's weight, which the support force cancels.

            p_x = 6 m_b x_box' + 6 m_j x_jack'        (p_z is the same with z)
            E   = sum(M_i qd_i^2) / 2 + 6 m_j g y_jack
            L   = R_b I_b omega_b + R_j I_j omega_j + p_b x (M_b v_b) + p_j x (M_j v_j)

        In L, R turns each body's spin from body axes into world axes, and the cross
        products are the angular momentum of the two moving centers.
        """
        mass = np.array(eq.mass(run.params))
        g = run.params[5]
        momentum = run.v * mass
        energy = 0.5 * (momentum * run.v).sum(axis=1) + mass[6] * g * run.p_j[:, 1]
        spin = np.einsum("nij,nj->ni", run.R_b, momentum[:, 3:6]) + np.einsum(
            "nij,nj->ni", run.R_j, momentum[:, 9:12]
        )
        orbit = np.cross(run.p_b, momentum[:, 0:3]) + np.cross(run.p_j, momentum[:, 6:9])
        return SimpleNamespace(
            energy=energy,
            p_x=momentum[:, 0] + momentum[:, 6],
            p_z=momentum[:, 2] + momentum[:, 8],
            L_y=(spin + orbit)[:, 1],
            # Typical sizes during the run, for quantities that start at zero
            p_scale=np.linalg.norm(momentum[:, 0:3], axis=1).max(),
            L_scale=np.linalg.norm(spin, axis=1).max(),
        )

    def turns(run):
        """Angles turned about the world x, y and z axes, in radians: (box, jack).

        Between saved steps the rotation in world axes is D = R_(k+1) R_k^T. Its rotation
        vector is the inverse of exp_so3 (p. 108):

            angle = atan2(|u|, (trace D - 1)/2),   u = unhat(D - D^T)/2
            vector = u * angle / |u|

        Adding these up gives the total turn, the integral of the world angular velocity.
        For motion in the original plane its z part is exactly the notebook's theta_box or
        theta_jack. It counts whole turns instead of jumping at 180 degrees. In 3D it is a
        record of how far the body has turned, and not a set of Euler angles.
        """
        def total(R, start):
            D = R[1:] @ R[:-1].transpose(0, 2, 1)
            u = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0],
                          D[:, 1, 0] - D[:, 0, 1]], axis=1) / 2
            size = np.linalg.norm(u, axis=1)
            angle = np.arctan2(size, (np.trace(D, axis1=1, axis2=2) - 1) / 2)
            factor = np.where(size > 1e-12, angle / np.maximum(size, 1e-12), 1)
            return np.vstack([start, start + np.cumsum(u * factor[:, None], axis=0)])

        theta_0 = np.arctan2(run.R_b[0, 1, 0], run.R_b[0, 0, 0])  # the box starts turned about z
        return total(run.R_b, np.array([0, 0, theta_0])), total(run.R_j, np.array(JACK_TILT))

    def drift(values, scale=None):
        """Largest change from the starting value, relative to it or to `scale`."""
        return float(np.abs(values - values[0]).max() / (scale or abs(values[0])))

    return conserved, drift, turns


@app.cell
def _(mo):
    mo.md(r"""
    # 3D jack-in-a-box

    Set the sliders and press **Play**. The box is shaken about a horizontal axis while the
    jack bounces around inside it. Drag the view to look around.
    """)
    return


@app.cell
def _():
    import anywidget
    import traitlets

    class JackView(anywidget.AnyWidget):
        """Draws frames computed in Python, and the main button. It computes no physics."""

        _esm = r"""
        const THREE_URL = "https://esm.sh/three@0.170.0";
        const ORBIT_URL = "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";
        const BALLS = ["#DC2626", "#2563EB", "#D97706", "#9333EA", "#059669", "#DB2777"];
        const DIRS = [[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]];
        // World axis colors: the usual red, green and blue for x, y and z
        const AXES = [["x", "#DC2626", [1,0,0]], ["y", "#16A34A", [0,1,0]], ["z", "#2563EB", [0,0,1]]];
        const TORQUE = "#0F172A";
        const STRIDE = 25;  // numbers per frame: box pose (12), jack pose (12), shaking torque
        const BOTTOM = "#0EA5E9";
        const PLAYERS = new WeakMap();  // playback position survives if the view is redrawn

        // Text that always faces the camera. `write` changes the words later.
        function label(THREE, text, color, height, background) {
          const canvas = document.createElement("canvas"), c = canvas.getContext("2d");
          const map = new THREE.CanvasTexture(canvas);
          map.colorSpace = THREE.SRGBColorSpace;
          const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false }));
          sprite.renderOrder = 10;
          // The canvas keeps one size, because WebGL cannot resize a texture in place.
          // Text is centered and the background fits the words.
          canvas.width = 2048;
          canvas.height = 84;
          sprite.write = words => {
            c.clearRect(0, 0, canvas.width, canvas.height);
            c.font = "600 64px system-ui, sans-serif";
            const w = Math.min(canvas.width, c.measureText(words).width + 24);
            if (background) {
              c.fillStyle = background;
              c.beginPath(); c.roundRect((canvas.width - w) / 2, 0, w, canvas.height, 16); c.fill();
            }
            c.fillStyle = color;
            c.textBaseline = "middle";
            c.textAlign = "center";
            c.fillText(words, canvas.width / 2, 44);
            map.needsUpdate = true;
            sprite.scale.set(height * canvas.width / canvas.height, height, 1);
          };
          sprite.write(text);
          return sprite;
        }

        // The shaking torque, drawn at the box's center where the model applies it.
        // A torque is a twist, not a push, so it is drawn two ways:
        //   a curved arrow showing which way it twists, and
        //   a straight arrow along the twisting axis (right-hand rule: curl the fingers
        //   along the curved arrow and the thumb points along the straight one).
        // Both grow with the size of the torque. A negative torque flips both.
        function buildTorque(THREE) {
          const group = new THREE.Group();
          const ink = new THREE.MeshBasicMaterial({ color: TORQUE, depthTest: false, transparent: true });
          const dot = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), ink);
          dot.renderOrder = 9;
          const curl = new THREE.Group();  // the curved arrow, in the x-y plane
          const ring = new THREE.Mesh(new THREE.BufferGeometry(), ink);
          const tip = new THREE.Mesh(new THREE.ConeGeometry(1, 2.4, 16), ink);
          ring.renderOrder = tip.renderOrder = 9;
          curl.add(ring, tip);
          const axis = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 1, TORQUE);
          axis.line.material.depthTest = axis.cone.material.depthTest = false;
          axis.renderOrder = 9;
          const centerText = label(THREE, "Box center", TORQUE, 1, "rgba(255,255,255,0.85)");
          const torqueText = label(THREE, "", TORQUE, 1, "rgba(255,255,255,0.85)");
          group.add(dot, curl, axis, centerText, torqueText);
          const shapes = new Map();  // ring shapes by size, made once each
          let shown = null;
          return {
            group,
            // tau: torque now (N·m), largest: the slider's limit, L: box half-width (m)
            set(tau, largest, L) {
              const key = `${tau.toFixed(2)}|${L}`;
              if (key === shown) return;
              shown = key;
              const size = Math.min(Math.abs(tau) / largest, 1);
              const thick = L * (0.012 + 0.018 * size);
              dot.scale.setScalar(L * 0.035);
              const visible = size > 0.004;
              curl.visible = axis.visible = visible;
              if (visible) {
                const arc = Math.max(0.15, size) * 1.6 * Math.PI;  // up to 288 degrees
                const r = 0.32 * L, key2 = `${arc.toFixed(3)}|${thick.toFixed(5)}|${r}`;
                if (!shapes.has(key2)) shapes.set(key2, new THREE.TorusGeometry(r, thick, 8, 64, arc));
                ring.geometry = shapes.get(key2);
                tip.scale.setScalar(thick * 2.2);
                tip.position.set(r * Math.cos(arc), r * Math.sin(arc), 0);
                tip.rotation.set(0, 0, arc);  // the cone points along the circle
                curl.scale.set(1, Math.sign(tau), 1);  // a mirror image turns the other way
                const length = L * (0.15 + 0.6 * size);
                axis.setDirection(new THREE.Vector3(0, 0, Math.sign(tau)));
                axis.setLength(length, Math.min(0.3 * length, 0.12 * L), 0.07 * L);
              }
              centerText.write("Box center: torque applied here");
              centerText.scale.multiplyScalar(0.1 * L);
              centerText.position.set(0, -0.12 * L, 0);
              const sense = tau > 0 ? "counterclockwise, +z" : "clockwise, −z";
              torqueText.write(Math.abs(tau) < 0.005
                ? "No shake torque right now (τ = 0 N·m)"  // also avoids showing "-0.00"
                : `Shake torque τ = ${tau.toFixed(2)} N·m (${sense})`);
              torqueText.scale.multiplyScalar(0.1 * L);
              torqueText.position.set(0, 0.5 * L, 0);
            },
          };
        }

        // Corner guide: arrows along the fixed world axes, and a small cube that turns with
        // the box and has the same colored bottom wall.
        function buildGuide(THREE, walls, edges) {
          const scene = new THREE.Scene();
          for (const [name, color, d] of AXES) {
            const dir = new THREE.Vector3(...d);
            scene.add(new THREE.ArrowHelper(dir, new THREE.Vector3(), 1.15, color, 0.28, 0.16));
            const text = label(THREE, "+" + name, "#0F172A", 0.4);
            text.position.copy(dir).multiplyScalar(1.42);
            scene.add(text);
          }
          const cube = new THREE.Group();
          const shape = new THREE.BoxGeometry(0.9, 0.9, 0.9);
          cube.add(new THREE.Mesh(shape, walls));
          cube.add(new THREE.LineSegments(new THREE.EdgesGeometry(shape), edges));
          scene.add(cube);
          const camera = new THREE.OrthographicCamera(-1.7, 1.7, 1.7, -1.7, 0.1, 20);
          return { scene, cube, camera };
        }

        function buildScene(THREE, OrbitControls, host) {
          const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
          renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
          host.append(renderer.domElement);
          const scene = new THREE.Scene();
          scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 2.2));
          const sun = new THREE.DirectionalLight(0xffffff, 1.6);
          sun.position.set(2, 4, 3);
          scene.add(sun);
          const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 50);
          camera.position.set(0.8, 0.5, 1.3);
          const controls = new OrbitControls(camera, renderer.domElement);
          controls.enablePan = false;

          const box = new THREE.Group(), jack = new THREE.Group();
          scene.add(box, jack);
          const glass = (color, opacity) => new THREE.MeshBasicMaterial({
            color, opacity, transparent: true, side: THREE.DoubleSide, depthWrite: false });
          const clear = glass("#64748B", 0.08), tinted = glass(BOTTOM, 0.4);
          const cube = new THREE.BoxGeometry(2, 2, 2);  // scaled to the half-width
          // Wall order is +x, -x, +y, -y, +z, -z in the box's own axes. The bottom is -y: it
          // faces down when theta_box = 0, and it turns with the box after that.
          const walls = [clear, clear, clear, tinted, clear, clear];
          const edges = new THREE.LineBasicMaterial({ color: "#1E293B" });
          box.add(new THREE.Mesh(cube, walls));
          box.add(new THREE.LineSegments(new THREE.EdgesGeometry(cube), edges));
          const bottomText = label(THREE, "Bottom", "#0F172A", 0.15);
          bottomText.position.set(0, -1.12, 0);
          box.add(bottomText);
          const guide = buildGuide(THREE, walls, edges);
          const torque = buildTorque(THREE);
          scene.add(torque.group);

          let size = null;
          function setSize(s) {
            if (size && s.L_b === size.L_b && s.L_j === size.L_j) return;
            size = s;
            box.scale.setScalar(s.L_b);
            jack.traverse(o => o.geometry?.dispose());
            jack.clear();
            const metal = new THREE.MeshStandardMaterial({ color: "#475569", roughness: 0.5 });
            for (const axis of ["x", "y", "z"]) {
              const arm = new THREE.Mesh(
                new THREE.CylinderGeometry(s.ball * 0.35, s.ball * 0.35, 2 * s.L_j, 12), metal);
              if (axis === "x") arm.rotation.z = Math.PI / 2;
              if (axis === "z") arm.rotation.x = Math.PI / 2;
              jack.add(arm);
            }
            DIRS.forEach((d, i) => {
              const ball = new THREE.Mesh(new THREE.SphereGeometry(s.ball, 24, 16),
                new THREE.MeshStandardMaterial({ color: BALLS[i], roughness: 0.4 }));
              ball.position.set(...d).multiplyScalar(s.L_j);
              jack.add(ball);
            });
            fit();
          }
          // Whole box in view at any angle. The corners are sqrt(3) L_b from the center, so
          // a sphere of that radius must fit inside the camera's cone: its half-angle is
          // asin(radius / distance), which gives distance = radius / sin(half). The 1.08 is
          // a small margin. `half` is the narrower of the vertical and horizontal angles.
          function fit() {
            const w = host.clientWidth, h = host.clientHeight;
            if (!w || !h || !size) return;
            renderer.setSize(w, h);
            camera.aspect = w / h;
            camera.updateProjectionMatrix();
            const v = camera.fov * Math.PI / 360;
            const half = Math.min(v, Math.atan(Math.tan(v) * camera.aspect));
            const distance = 1.08 * Math.sqrt(3) * size.L_b / Math.sin(half);
            controls.minDistance = distance * 0.5;
            controls.maxDistance = distance * 1.6;
            camera.position.setLength(distance);
            controls.update();
          }
          const m = new THREE.Matrix4();
          // Three by three rotation, row by row, placed in a 4x4 transformation
          const turn = (group, f, k) => {
            m.set(f[k], f[k+1], f[k+2], 0, f[k+3], f[k+4], f[k+5], 0, f[k+6], f[k+7], f[k+8], 0, 0, 0, 0, 1);
            group.quaternion.setFromRotationMatrix(m);
          };
          const resize = new ResizeObserver(fit);
          resize.observe(host);
          return {
            setSize,
            // The camera follows the box: draw everything relative to its center
            draw(f, k, largest) {
              torque.set(f[k+24], largest, size.L_b);
              turn(box, f, k + 3);
              guide.cube.quaternion.copy(box.quaternion);
              jack.position.set(f[k+12] - f[k], f[k+13] - f[k+1], f[k+14] - f[k+2]);
              turn(jack, f, k + 15);
            },
            render() {
              controls.update();
              const w = host.clientWidth, h = host.clientHeight;
              renderer.setScissorTest(false);
              renderer.setViewport(0, 0, w, h);
              renderer.setClearColor(0x000000, 0);
              renderer.render(scene, camera);
              // Draw the guide in the bottom right corner, seen from the same direction
              const side = Math.min(150, 0.29 * Math.min(w, h)), x = w - side - 10, y = 10;
              guide.camera.position.copy(camera.position).setLength(6);
              guide.camera.quaternion.copy(camera.quaternion);
              renderer.setScissorTest(true);
              renderer.setScissor(x, y, side, side);
              renderer.setViewport(x, y, side, side);
              renderer.setClearColor(0xffffff, 1);
              renderer.render(guide.scene, guide.camera);
            },
            dispose() { resize.disconnect(); controls.dispose(); renderer.dispose(); },
          };
        }

        function render({ model, el }) {
          const player = PLAYERS.get(model) ?? { time: 0, busy: false, mounts: 0 };
          PLAYERS.set(model, player);
          player.mounts += 1;
          el.innerHTML = `
            <div class="jack-view" data-mounts="${player.mounts}">
              <div class="bar">
                <button type="button" class="main"></button>
                <button type="button" class="restart" hidden>Restart</button>
                <span class="clock" aria-live="off"></span>
              </div>
              <div class="stage" role="img" aria-label="3D view of the jack inside the box, with the shaking torque drawn at the box's center and a guide to the x, y and z axes in the bottom right corner"></div>
              <p class="key"><span class="swatch"></span>The blue wall is the box's bottom: it
                faces down when the box angle is 0, then turns with the box.
                <b>Black arrows:</b> the shaking torque, applied at the box's center (black dot).
                The curved arrow shows which way it twists, and the straight arrow is its axis,
                +z or −z. Both grow and shrink with the torque. The corner guide shows the
                fixed world axes, and gravity always pulls along −y.</p>
              <p class="note" role="alert" hidden></p>
            </div>`;
          const $ = s => el.querySelector(s);
          const main = $(".main"), restart = $(".restart"), clock = $(".clock"), note = $(".note");
          const LABEL = { ready: "Play", running: "Pause", paused: "Play", finished: "Restart" };

          const say = text => { note.textContent = text; note.hidden = !text; };
          const duration = () => model.get("duration");
          const go = phase => { model.set("phase", phase); model.save_changes(); };

          function paint() {
            const phase = model.get("phase");
            main.textContent = player.busy ? "Calculating…" : LABEL[phase];
            main.dataset.look = player.busy ? "busy" : phase;
            main.setAttribute("aria-disabled", String(player.busy));
            restart.hidden = phase !== "paused";
            const shown = phase === "ready" ? 0 : Math.min(player.time, duration());
            clock.textContent = `${shown.toFixed(1)} s of ${duration().toFixed(0)} s`;
          }
          function backToStart() { player.time = 0; go("ready"); }

          main.addEventListener("click", () => {
            if (player.busy) return;
            const phase = model.get("phase");
            if (phase === "ready") {
              player.busy = true;
              player.time = 0;
              say("");
              model.set("request", model.get("request") + 1);
              model.save_changes();
              paint();
            } else if (phase === "running") go("paused");
            else if (phase === "paused") go("running");
            else backToStart();
          });
          restart.addEventListener("click", backToStart);

          const onAnswer = () => {
            player.busy = false;
            if (model.get("error")) say(model.get("error"));
            paint();
          };
          model.on("change:answer", onAnswer);
          model.on("change:phase", paint);
          paint();

          let scene = null, stopped = false, last = performance.now(), raf = 0;
          function tick(now) {
            if (stopped) return;
            raf = requestAnimationFrame(tick);
            const elapsed = Math.min((now - last) / 1000, 0.1);
            last = now;
            const phase = model.get("phase"), frames = model.get("frames");
            if (phase === "running" && !player.busy) {
              player.time += elapsed;
              if (player.time >= duration()) { player.time = duration(); go("finished"); }
              paint();
            }
            if (!scene) return;
            const pose = model.get("pose");
            if (pose.frame) {
              scene.setSize(pose);
              if (phase === "ready" || !frames.length) scene.draw(pose.frame, 0, pose.largest);
              else {
                const n = frames.length / STRIDE - 1;
                scene.draw(frames, STRIDE * Math.min(n, Math.floor(player.time * model.get("fps") + 1e-6)), pose.largest);
              }
              scene.render();
            }
          }
          raf = requestAnimationFrame(tick);
          Promise.all([import(THREE_URL), import(ORBIT_URL)])
            .then(([THREE, orbit]) => {
              if (!stopped) scene = buildScene(THREE, orbit.OrbitControls, $(".stage"));
            })
            .catch(err => say(`The 3D view could not load (${err.message}). The plots still work.`));

          return () => {
            stopped = true;
            cancelAnimationFrame(raf);
            model.off("change:answer", onAnswer);
            model.off("change:phase", paint);
            scene?.dispose();
          };
        }
        export default { render };
        """

        _css = """
        .jack-view { font-family: inherit; }
        .jack-view .bar { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
        .jack-view .stage {
          height: clamp(320px, 62vh, 560px); border-radius: 8px; overflow: hidden;
          background: #F1F5F9; cursor: grab; touch-action: none;
        }
        .jack-view .stage:active { cursor: grabbing; }
        .jack-view canvas { display: block; }
        .jack-view button {
          min-width: 124px; min-height: 44px; padding: 0 20px; border: 0; border-radius: 8px;
          font: inherit; font-weight: 600; cursor: pointer; transition: background-color 150ms, color 150ms;
        }
        .jack-view button[hidden] { display: none; }
        .jack-view button:focus-visible { outline: 3px solid #F59E0B; outline-offset: 2px; }
        .jack-view .main { background-color: #15803D; color: #FFFFFF; }
        .jack-view .main:hover { background-color: #166534; }
        .jack-view .main[data-look="running"] { background-color: #4B5563; }
        .jack-view .main[data-look="running"]:hover { background-color: #374151; }
        .jack-view .main[data-look="finished"], .jack-view .restart { background-color: #38BDF8; color: #0B1220; }
        .jack-view .main[data-look="finished"]:hover, .jack-view .restart:hover { background-color: #0EA5E9; }
        .jack-view .main[data-look="busy"] { cursor: progress; }
        .jack-view .clock { font-variant-numeric: tabular-nums; }
        .jack-view .key { margin: 10px 0 0; font-size: 0.85rem; opacity: 0.8; max-width: 75ch; }
        .jack-view .swatch {
          display: inline-block; width: 12px; height: 12px; margin-right: 6px; border-radius: 2px;
          background: #9BD6F2; border: 1px solid #1E293B; vertical-align: -1px;
        }
        .jack-view .note { margin: 12px 0 0; color: #B91C1C; }
        @media (prefers-reduced-motion: reduce) { .jack-view button { transition: none; } }
        """

        phase = traitlets.Unicode("ready").tag(sync=True)
        request = traitlets.Int(0).tag(sync=True)  # raised by the browser on Play
        answer = traitlets.Int(0).tag(sync=True)  # set to `request` when the run is done
        error = traitlets.Unicode("").tag(sync=True)
        frames = traitlets.List([]).tag(sync=True)  # 25 numbers per frame
        pose = traitlets.Dict({}).tag(sync=True)  # sizes and the starting frame
        fps = traitlets.Int(50).tag(sync=True)
        duration = traitlets.Float(10.0).tag(sync=True)

    return (JackView,)


@app.cell
def _(DEFAULTS, FPS, JackView, T_END, mo):
    # Created once. Nothing here depends on the phase or the sliders, so the view is never
    # rebuilt while it is playing.
    view = mo.ui.anywidget(JackView(fps=FPS, duration=T_END))
    get_phase, set_phase = mo.state("ready")
    get_run, set_run = mo.state(None)
    get_resets, set_resets = mo.state(0)
    memory = dict(values=dict(DEFAULTS), request=0, phase="ready")
    return get_phase, get_resets, get_run, memory, set_phase, set_resets, set_run, view


@app.cell
def _(INPUTS, get_phase, get_resets, memory, mo):
    # SLIDER STEP 2. One slider per row of INPUTS. Moving a slider stores its number in
    # memory["values"], and that is the only place Play reads from.
    # Rebuilt when the phase changes, to lock or unlock, keeping the user's last values.
    get_resets()
    locked = get_phase() != "ready"

    def _remember(name):
        def save(value):
            memory["values"][name] = value
        return save

    sliders = {
        _name: mo.ui.slider(
            start=_low, stop=_high, step=_step, value=memory["values"][_name],
            label=f"{_label} ({_unit})", show_value=True, full_width=True,
            disabled=locked, on_change=_remember(_name),
        )
        for _name, (_label, _unit, _, _low, _high, _step) in INPUTS.items()
    }
    return locked, sliders


@app.cell
def _(DEFAULTS, locked, memory, mo, set_resets):
    def _reset(_):
        memory["values"].update(DEFAULTS)
        set_resets(lambda n: n + 1)

    reset_button = mo.ui.button(
        label="Reset to defaults", kind="neutral", disabled=locked, on_change=_reset
    )

    # The sliders only store their numbers while they move (SLIDER STEP 2), so the 3D view
    # and the lines under the sliders would wait for Play. This button rebuilds the sliders
    # from the stored numbers, which redraws everything that reads them: the preview of
    # the box, the jack and the torque arrow, the plain-language lines, and the free body
    # diagrams. Nothing is simulated until Play.
    apply_button = mo.ui.button(
        label="Apply settings", kind="neutral", disabled=locked,
        on_change=lambda _: set_resets(lambda n: n + 1),
        tooltip="Show the new sizes, angle and torque in the 3D view before pressing Play",
    )
    return apply_button, reset_button


@app.cell
def _(apply_button, locked, mo, reset_button, sliders, view):
    # A plain-language line under each slider, in readable type
    _totals = {
        "m_j": lambda v: f"Whole jack: <b>{6 * v:.2f} kg</b> (6 balls × {v:.2f} kg)",
        "m_b": lambda v: f"Whole box: <b>{6 * v:.1f} kg</b> (6 walls × {v:.1f} kg)",
        "L_j": lambda v: f"Jack is <b>{2 * v:.0f} cm</b> from tip to tip",
        "L_b": lambda v: f"Box is <b>{2 * v:.0f} cm</b> wide",
        "theta_0": lambda v: f"Box starts turned <b>{v:.0f}°</b> about z",
        "spin_0": lambda v: (
            "Box starts <b>at rest</b>" if v == 0 else
            f"Box starts turning <b>{abs(v):.1f} rad/s</b> "
            + ("counterclockwise (+z)" if v > 0 else "clockwise (−z)")
        ),
        "A": lambda v: (
            "<b>No shaking</b>: the box's motion changes only when the jack hits it" if v == 0 else
            f"Torque starts at <b>{v:.1f} N·m</b>, "
            + ("counterclockwise (+z)" if v > 0 else "clockwise (−z)")
        ),
    }
    _small = "font-size:0.85rem;opacity:0.75"
    _line_style = "font-size:1.05rem;margin-top:2px"
    _rows = "".join(
        f"<div>{mo.as_html(_s)}"
        + f"<div style='{_line_style}' data-testid='total-{_n}'>{_totals[_n](_s.value)}</div>"
        + "</div>"
        for _n, _s in sliders.items()
    )
    _lock = "opacity:0.45;cursor:not-allowed;" if locked else ""
    _line = (
        "Locked while the simulation is active. Press Restart to change values."
        if locked else
        "Press <b>Apply settings</b> to see new values in the 3D view before playing. "
        "Play applies them too."
    )
    mo.Html(f"""
    <div style="display:flex;flex-wrap:wrap;gap:32px;align-items:flex-start">
      <div style="flex:1 1 260px;min-width:0" data-testid="controls">
        <div data-testid="sliders" data-locked="{str(locked).lower()}"
             style="display:flex;flex-direction:column;gap:18px;transition:opacity 150ms;{_lock}">
          {_rows}
        </div>
        <p data-testid="lock-line" style="{_small};margin:16px 0">{_line}</p>
        <div style="display:flex;flex-wrap:wrap;gap:12px">
          {mo.as_html(apply_button)}{mo.as_html(reset_button)}
        </div>
      </div>
      <div style="flex:3 1 min(100%,480px);min-width:0">{mo.as_html(view)}</div>
    </div>
    """)
    return


@app.cell
def _(
    BALL_RADIUS, INPUTS, SHAKE_PERIOD, locked, make_params, np, sliders, start_angle,
    start_spin, start_state, view,
):
    def shake_torque(A, t):
        """The shaking torque about z, tau = A cos(2 pi t / 3), in N·m."""
        return A * np.cos(2 * np.pi * np.asarray(t) / SHAKE_PERIOD)

    def make_frames(p_b, R_b, p_j, R_j, tau):
        """25 numbers per frame: box position and rotation, the jack's, then the torque."""
        n = len(p_b)
        flat = np.hstack([
            p_b, np.reshape(R_b, (n, 9)), p_j, np.reshape(R_j, (n, 9)), np.reshape(tau, (n, 1))
        ])
        return np.round(flat, 5).ravel().tolist()

    # Preview: show the starting pose for the applied sliders. This reruns when the
    # sliders are rebuilt, which is what "Apply settings" (and Play, and Reset) do.
    # Only the picture changes here: the box and jack sizes, the box's starting angle
    # and the torque arrow at t = 0.
    if not locked:
        _v = {_k: _s.value for _k, _s in sliders.items()}
        _m_j, _m_b, _L_j, _L_b, _A, *_ = make_params(_v)
        _start = start_state(start_angle(_v), spin=start_spin(_v))
        view.widget.pose = dict(
            L_b=_L_b, L_j=_L_j, ball=BALL_RADIUS, largest=INPUTS["A"][4],
            frame=make_frames(*[[_x] for _x in _start[:4]], [shake_torque(_A, 0)]),
        )
    return make_frames, shake_torque


@app.cell
def _(
    DT, EQ, FPS, T_END, make_frames, make_params, memory, set_phase, set_run, shake_torque,
    simulate, start_angle, start_spin, start_state, view,
):
    # SLIDER STEP 3. Runs whenever the widget reports something: a press of Play, or a new
    # phase. On Play, the slider values are copied and passed to the simulation.
    _w = view.widget
    if _w.request != memory["request"]:
        memory["request"] = _w.request
        _values = dict(memory["values"])
        _error, _frames, _run = "", [], None
        try:
            _run = simulate(
                EQ, make_params(_values),
                start_state(start_angle(_values), spin=start_spin(_values)), DT, T_END,
            )
            # Playback needs 50 frames per second and the run has 400 steps per second,
            # so send every 8th one
            _k = round(1 / (FPS * DT))
            _frames = make_frames(
                _run.p_b[::_k], _run.R_b[::_k], _run.p_j[::_k], _run.R_j[::_k],
                shake_torque(_run.params[4], _run.t[::_k]),
            )
        except (RuntimeError, ValueError, ArithmeticError) as _e:
            _error = f"The simulation stopped: {_e}."
        with _w.hold_sync():
            _w.error = _error
            _w.frames = _frames
            _w.phase = "ready" if _error else "running"
            _w.answer = _w.request
        set_run(_run)
    if _w.phase != memory["phase"]:
        memory["phase"] = _w.phase
        set_phase(_w.phase)
        if _w.phase == "ready":
            set_run(None)
    return


@app.cell
def _(GRAVITY, JACK_VELOCITY, make_params, mo, sliders, start_spin):
    # What is physically happening, for a first course in forces and motion, with a free
    # body diagram drawn from the applied slider values at t = 0.
    _values = {_k: _s.value for _k, _s in sliders.items()}
    _m_j, _m_b, _L_j, _L_b, _A, *_ = make_params(_values)
    _spin = start_spin(_values)
    _W_box, _W_jack = 6 * _m_b * GRAVITY, 6 * _m_j * GRAVITY
    _twist = "counterclockwise" if _A > 0 else "clockwise" if _A < 0 else "zero"
    _twist_words = f"it starts by twisting {_twist}" if _A else "there is no twist"
    _speed = JACK_VELOCITY[2]

    def _arrow(x1, y1, x2, y2, color="#0F172A", dashed=False):
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                f'stroke-width="3"{dash} marker-end="url(#fbd-head)"/>')

    def _curl(cx, cy, r, ccw, color="#0F172A", dashed=False):
        """A 270 degree curved arrow around (cx, cy). Screen y points down, so a
        counterclockwise arrow on screen sweeps with sweep-flag 0."""
        start = (cx + r, cy)
        end = (cx, cy + r) if ccw else (cx, cy - r)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        return (f'<path d="M {start[0]} {start[1]} A {r} {r} 0 1 {0 if ccw else 1} {end[0]} {end[1]}" '
                f'fill="none" stroke="{color}" stroke-width="3"{dash} marker-end="url(#fbd-head)"/>')

    _torque = "" if _A == 0 else _curl(170, 190, 40, _A > 0)
    if _spin == 0:
        _spin_drawing = '<text x="256" y="226" fill="#475569">Starts at rest (not turning)</text>'
    else:
        _spin_drawing = (
            _curl(170, 190, 62, _spin > 0, "#64748B", True)
            + '<text x="256" y="226" fill="#475569">Dashed: already turning at</text>'
            + f'<text x="256" y="246" fill="#475569">{abs(_spin):.1f} rad/s '
            + ("counterclockwise" if _spin > 0 else "clockwise") + " (motion, not a force)</text>"
        )
    _fbd = f"""
    <svg viewBox="0 0 860 400" role="img" style="width:100%;max-width:860px;font:15px system-ui,sans-serif"
         aria-label="Free body diagrams at t = 0. Box: weight {_W_box:.1f} N down, support {_W_box:.1f} N up,
         shaking torque {abs(_A):.1f} N·m {_twist}. Jack: weight {_W_jack:.2f} N down, moving {_speed} m/s toward you.">
      <defs><marker id="fbd-head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7"
              orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="context-stroke"/></marker></defs>
      <text x="170" y="22" text-anchor="middle" font-weight="600">Box, by itself</text>
      <rect x="100" y="120" width="140" height="140" fill="#E0F2FE" stroke="#0F172A" stroke-width="2"/>
      <rect x="100" y="256" width="140" height="4" fill="#0EA5E9"/>
      <circle cx="170" cy="190" r="5" fill="#0F172A"/>
      {_torque}
      {_arrow(170, 190, 170, 50)}
      <text x="180" y="52">Support N = {_W_box:.1f} N</text>
      {_arrow(170, 190, 170, 330)}
      <text x="170" y="356" text-anchor="middle">Weight W = 6·m_b·g = {_W_box:.1f} N</text>
      <text x="256" y="150">Shake torque τ(0) = A = {_A:.1f} N·m</text>
      <text x="256" y="170">({_twist}, at the box's center)</text>
      {_spin_drawing}
      <text x="680" y="22" text-anchor="middle" font-weight="600">Jack, by itself</text>
      <text x="680" y="104" text-anchor="middle" fill="#475569">⊙ moving {_speed} m/s toward you (+z)</text>
      <line x1="640" y1="190" x2="720" y2="190" stroke="#475569" stroke-width="4"/>
      <line x1="680" y1="150" x2="680" y2="230" stroke="#475569" stroke-width="4"/>
      <circle cx="640" cy="190" r="7" fill="#9333EA"/><circle cx="720" cy="190" r="7" fill="#DC2626"/>
      <circle cx="680" cy="150" r="7" fill="#2563EB"/><circle cx="680" cy="230" r="7" fill="#059669"/>
      <circle cx="680" cy="190" r="9" fill="#fff" stroke="#64748B" stroke-width="2"/>
      <circle cx="680" cy="190" r="3" fill="#64748B"/>
      {_arrow(680, 190, 680, 330)}
      <text x="680" y="356" text-anchor="middle">Weight w = 6·m_j·g = {_W_jack:.2f} N</text>
      <text x="430" y="392" text-anchor="middle" fill="#475569">x → right, y ↑ up, z toward you.
        Solid arrows are forces or torques; dashed and ⊙ show motion.</text>
    </svg>"""
    mo.vstack([
        mo.md(rf"""
## What is happening, in plain terms

Picture a box with a small jack inside it. Three things act on them:

- **Gravity** pulls both down. The box's weight is {_W_box:.1f} N and the jack's is {_W_jack:.2f} N.
- **A support holds the box up.** It pushes up with exactly the box's own weight, so by itself the box
  would neither rise nor fall. It does **not** hold the jack, so the jack falls until it lands on a wall.
- **The "shake" is a twist (a torque), not a push.** It acts at the box's center and turns the box about
  the z axis, first one way and then the other, every 3 seconds: $\tau = A\cos(2\pi t/3)$. With
  $A$ = {_A:.1f} N·m {_twist_words}. It does not push the box sideways.

The box can also **start out turning** (the "Box starting spin" slider). That is motion, not a force:
nothing keeps pushing it; the box simply keeps turning until the torque or a hit changes it. With the
shake strength and the starting spin both at 0, the box only moves when the jack hits it.

When the jack hits a wall, the two push on each other equally and in opposite directions
(Newton's third law). The jack bounces off, and the box gets a small push the other way. When the
jack lands on the bottom wall, the box carries part of the jack's weight, so over time **the box and
jack sink together**. The view follows the box, so you only see this in the graphs.

**Free body diagrams at t = 0.** Each body is drawn by itself with every force on it. The jack starts
in the middle, touching nothing, so no wall forces act yet.
        """),
        mo.Html(_fbd),
    ])
    return


@app.cell
def _(EQ, conserved, drift, get_run, mo):
    run = get_run()
    mo.stop(run is None, mo.md("_Conservation checks and plots appear here after you press Play._"))

    checks = conserved(EQ, run)
    _shaken = run.params[4] != 0
    _rows = [
        ("Sideways momentum, x", drift(checks.p_x, checks.p_scale), True),
        ("Sideways momentum, z", drift(checks.p_z), True),
        ("Angular momentum about the vertical y axis", drift(checks.L_y, checks.L_scale), True),
        ("Energy", drift(checks.energy), not _shaken),
    ]

    def _status(change, expected):
        if not expected:
            return "Not conserved: the shaking does work on the box"
        return "✓ Conserved" if change < 1e-6 else "✗ Should be conserved"

    _closest = min(min(EQ.phi(*_s[:4], run.params)) for _s in run.states)
    mo.md(
        "## Conservation checks\n\n"
        "| Quantity | Largest relative change | Result |\n| :--- | ---: | :--- |\n"
        + "\n".join(f"| {_n} | {_c:.1e} | {_status(_c, _e)} |" for _n, _c, _e in _rows)
        + f"\n\nThe jack hit the walls **{len(run.impacts)} times** and never left the box: "
        f"at every one of the {len(run.states):,} saved steps, all 36 ball-to-wall "
        f"distances were positive (smallest {1000 * _closest:.3f} mm)."
    )
    return checks, run


@app.cell
def _(np):
    from plotly.subplots import make_subplots

    def panel_grid(panels, height, every=8, legend=False):
        """Graphs in two columns, each with its own vertical scale and units.

        panels: (title, unit, t, [(name, values, color, dash)], smallest). The vertical
        range fits the lines shown, but is never narrower than `smallest`, so round-off in
        a quantity that is really constant is not magnified into noise.
        """
        rows = (len(panels) + 1) // 2
        fig = make_subplots(
            rows=rows, cols=2, shared_xaxes=True, subplot_titles=[p[0] for p in panels],
            horizontal_spacing=0.1, vertical_spacing=min(0.3, 40 / height),
        )
        for i, (title, unit, t, lines, smallest) in enumerate(panels):
            row, col = i // 2 + 1, i % 2 + 1
            low, high = np.inf, -np.inf
            for name, y, color, dash in lines:
                fig.add_scatter(
                    x=t[::every], y=y[::every], name=name, legendgroup=name,
                    showlegend=legend and i == 0, row=row, col=col,
                    line=dict(color=color, width=2, dash=dash),
                    hovertemplate=f"{name}: %{{y:.4g}} {unit}<extra></extra>",
                )
                low, high = min(low, y.min()), max(high, y.max())
            if lines:
                middle, half = (high + low) / 2, 0.55 * max(high - low, smallest)
                fig.update_yaxes(range=[middle - half, middle + half], row=row, col=col)
            fig.update_yaxes(title_text=unit, nticks=6, row=row, col=col)
        fig.update_xaxes(range=[0, panels[0][2][-1]], gridcolor="#E5E7EB", zeroline=False)
        fig.update_yaxes(gridcolor="#E5E7EB", zerolinecolor="#9CA3AF")
        fig.update_xaxes(title_text="time (s)", row=rows)
        fig.update_annotations(font_size=13)
        fig.update_layout(
            height=height, margin=dict(l=64, r=16, t=40, b=48), hovermode="x unified",
            plot_bgcolor="white", font_color="#334155", showlegend=legend,
            legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0, itemclick=False,
                        itemdoubleclick=False),
        )
        return fig

    return (panel_grid,)


@app.cell
def _(EQ, checks, mo, np, panel_grid, run):
    # Energy and momentum graphs, then what they mean
    _t = run.t
    _m_j, _m_b, _L_j, _L_b, _A, _g, _ = run.params
    _I = 4 * _m_b * _L_b**2
    _box_spin = np.einsum("nij,nj->ni", run.R_b, run.v[:, 3:6])[:, 2]  # world z
    _power = _A * np.cos(2 * np.pi * _t / 3) * _box_spin
    _work = np.concatenate([[0], np.cumsum((_power[1:] + _power[:-1]) / 2 * np.diff(_t))])
    _E = checks.energy
    _gap = np.abs(_E - _E[0] - _work).max()
    _p_y = (run.v[:, 1] * 6 * _m_b + run.v[:, 7] * 6 * _m_j)
    _mass = np.array(EQ.mass(run.params))
    _falling = 0.5 * _mass[0] * (run.v[-1, 0:3] ** 2).sum()

    _scale = 0.2 * checks.p_scale
    energy_plot = panel_grid([
        ("Energy E", "J", _t, [("Energy", _E, "#9333EA", "solid")], 0.2 * abs(_E[0])),
        ("Sideways momentum p_x", "kg·m/s", _t, [("p_x", checks.p_x, "#2563EB", "solid")], _scale),
        ("Sideways momentum p_z", "kg·m/s", _t, [("p_z", checks.p_z, "#2563EB", "solid")], _scale),
        ("Angular momentum about y, L_y", "kg·m²/s", _t,
         [("L_y", checks.L_y, "#2563EB", "solid")], 0.2 * checks.L_scale),
        ("Vertical momentum p_y (not conserved)", "kg·m/s", _t,
         [("p_y", _p_y, "#D97706", "solid")], _scale),
    ], 640)

    _shake_word = "no shaking" if _A == 0 else f"A = {_A:.1f} N·m"
    mo.vstack([
        mo.md("## Energy and momentum"),
        energy_plot,
        mo.md(rf"""
### Why the energy rises and falls, and still creeps upward

*Short version.* The shaking torque is the only outside influence that can add or remove energy.
It adds energy when it twists the box the way the box is already turning, and removes energy
when it twists against it. The two alternate, so the energy goes up and down. The bouncing
jack makes each cycle a little different, and on average the jack is left with a little more
energy each time.

*Longer version.* With $E = KE + 6m_jg\,y_{{jack}}$, the work–energy theorem gives

$$\frac{{dE}}{{dt}} = P = \tau\,\omega_{{z,box}}, \qquad \tau = A\cos\frac{{2\pi t}}{{3}}$$

where $\omega_{{z,box}}$ is the box's spin about the world z axis. Integrating $P$ over this run
reproduces $E(t)-E(0)$ to within {_gap:.1e} J, so the shaking accounts for every change.

**The ups and downs.** Without a jack, the box alone obeys
$I\dot\omega_z = \tau$ with $I = 4m_bL_b^2$ = {_I:.3g} kg·m², so

$$\omega_z(t) = \omega_0 + \frac{{A}}{{I}}\frac{{3}}{{2\pi}}\sin\frac{{2\pi t}}{{3}}, \qquad
E_{{box}}(t) = \tfrac12 I\,\omega_z(t)^2$$

This is periodic: the energy swings up and down and returns to exactly where it started every 3 s.
That 3 s rhythm is the large slow wave in the energy graph ({_shake_word} here).

**The upward creep.** Each impact changes the box's spin a little, so the next cycle's work no longer
cancels the last one's. The energy that is not returned ends up in the jack's bouncing and
spinning. The jack is struck more often while moving toward a wall that is coming at it than while
running away from one, so on average it gains energy. This is **Fermi acceleration**, a ball
between moving walls. It holds on average, not in every run. Over 18 starting angles at the default
settings, the energy in the last 2 s was 0.62 J higher than at the start on average, and higher in 16
of the 18 runs.

One more thing the graph hides: as the pair sinks, the jack loses potential energy and the box
gains the same amount as motion. By the end of this run the box's downward motion carries
{_falling:.1f} J. Both are in $E$, so they cancel.

### Momentum: what is conserved, and the one that is not

Momentum changes only when an outside force acts: $\frac{{d\mathbf p}}{{dt}} = \mathbf F_{{outside}}$.
At an impact, the wall pushes the jack and the jack pushes the wall back equally, so the total
does not change.

| Quantity | Outside force in that direction | Solution |
| :--- | :--- | :--- |
| $p_x = 6m_b\dot x_{{box}} + 6m_j\dot x_{{jack}}$ | none | $p_x(t) = p_x(0) = 0$ |
| $p_z = 6m_b\dot z_{{box}} + 6m_j\dot z_{{jack}}$ | none | $p_z(t) = 6m_j(0.5) = {6 * _m_j * 0.5:.3f}$ kg·m/s |
| $L_y$, twisting about the vertical | none: the torque is about z, and the vertical forces act through each center | $L_y(t) = 0$ |
| $p_y$ | $N - W - w = -6m_jg$ | $p_y(t) = -6m_jg\,t$ |

So the two bodies' center of mass drifts steadily along z,
$z_{{cm}}(t) = p_z t/(6m_b+6m_j)$, and ends the run {100 * 10 * 6 * _m_j * 0.5 / (6 * _m_b + 6 * _m_j):.1f} cm
from where it started. Vertically it falls with constant acceleration:

$$y_{{cm}}(t) = -\frac12\,\frac{{m_j}}{{m_b+m_j}}\,g\,t^2 \;\Rightarrow\; y_{{cm}}(10\text{{ s}}) = {-0.5 * _m_j / (_m_b + _m_j) * _g * 100:.1f}\text{{ m}}$$

because the support carries the box's weight but never the jack's. The conserved quantities are
checks on the code. If an impact pushed in the wrong direction, $L_y$ would drift away from 0
while the energy could still look fine.
        """),
    ])
    return


@app.cell
def _(mo):
    # Which bodies to show. Created once, so the choices survive a new run.
    show_box = mo.ui.checkbox(value=True, label="Box")
    show_inside = mo.ui.checkbox(value=True, label="Jack, inside the box")
    show_world = mo.ui.checkbox(value=False, label="Jack, in the world")
    return show_box, show_inside, show_world


@app.cell
def _(
    EQ, mo, np, panel_grid, run, show_box, show_inside, show_world, turns,
):
    # Position, velocity and acceleration, with any of the three bodies overlaid
    _t = run.t
    _box_turn, _jack_turn = turns(run)

    def _world_spin(R, omega):
        """R omega turns a body's spin from its own axes into world axes."""
        return np.einsum("nij,nj->ni", R, omega)

    # Accelerations from the equations of motion at every saved step. These are the
    # smooth accelerations between impacts. An impact is instant, so it shows as a jump in
    # velocity instead.
    _acc = np.array([EQ.acc(list(_s[1]), list(_s[4]), _time, run.params)
                     for _s, _time in zip(run.states, _t)])
    _a_box, _a_jack = _acc[:, 0:3], _acc[:, 6:9]
    _alpha_box = _world_spin(run.R_b, _acc[:, 3:6])
    _alpha_jack = _world_spin(run.R_j, _acc[:, 9:12])
    _v_box, _v_jack = run.v[:, 0:3], run.v[:, 6:9]
    _w_box, _w_jack = _world_spin(run.R_b, run.v[:, 3:6]), _world_spin(run.R_j, run.v[:, 9:12])

    # (label, color, dash, position, velocity, acceleration, turn, spin, angular acc.)
    _bodies = [
        (show_box.value, "box", "#2563EB", "solid",
         run.p_b, _v_box, _a_box, _box_turn, _w_box, _alpha_box),
        (show_inside.value, "jack in box", "#D97706", "dash",
         run.p_j - run.p_b, _v_jack - _v_box, _a_jack - _a_box, _jack_turn, _w_jack, _alpha_jack),
        (show_world.value, "jack in world", "#9333EA", "dot",
         run.p_j, _v_jack, _a_jack, _jack_turn, _w_jack, _alpha_jack),
    ]
    _shown = [_b for _b in _bodies if _b[0]]

    def _page(kind):
        """Six graphs: x, y, the notebook's theta (about z), then z and the two tilts."""
        k, units = {
            "position": (0, ("m", "rad")), "velocity": (1, ("m/s", "rad/s")),
            "acceleration": (2, ("m/s²", "rad/s²")),
        }[kind]
        small = (0.002, 0.02, 0.02)[k]
        symbol = ("", "velocity ", "acceleration ")[k]
        panels = []
        for title, i, angular in (
            ("x", 0, False), ("y", 1, False), ("θ (turn about z)", 2, True),
            ("z", 2, False), ("θx (turn about x)", 0, True), ("θy (turn about y)", 1, True),
        ):
            lines = [(_b[1], (_b[7 + k] if angular else _b[4 + k])[:, i], _b[2], _b[3])
                     for _b in _shown]
            panels.append((f"{symbol}{title}".capitalize(), units[angular], _t, lines,
                           0.02 if angular else small))
        return panel_grid(panels, 860, legend=True)

    mo.stop(not _shown, mo.vstack([
        mo.md("## Position, rotation and velocity"),
        mo.hstack([show_box, show_inside, show_world], justify="start", gap=1.5),
        mo.md("_Tick at least one body to draw the graphs._"),
    ]))
    mo.vstack([
        mo.md(
            "## Position, rotation and velocity\n\n"
            "Tick the bodies to compare. They share each graph, with their own color and line "
            "style: **box** solid blue, **jack inside the box** dashed orange (measured from the box's "
            "center), **jack in the world** dotted purple. Each graph fits the lines shown, so a "
            "body that moves meters, like the falling box, makes one that moves centimeters look "
            "flat. Untick it to zoom in. θ is the turn about z, the same angle as in the 2D notebook, "
            "counted in full turns (6.28 rad each)."
        ),
        mo.hstack([show_box, show_inside, show_world], justify="start", gap=1.5),
        mo.ui.tabs({
            "Position and angle": _page("position"),
            "Velocity": _page("velocity"),
            "Acceleration": _page("acceleration"),
        }),
        mo.md(r"""
### How to read these graphs

*Short version.* Between bounces, nothing pushes sideways, so sideways motion is steady. Gravity pulls
the jack down, and the shake twists the box. Every bounce is a sudden kick.

*Longer version.* Each feature traces back to one term in the equations of motion.

- **x and z, position.** Between impacts no horizontal force acts, so $\ddot x = \ddot z = 0$. Position
  is a straight line and velocity is flat. Every corner in a position graph, and every step in a
  velocity graph, is an impact.
- **y of the jack.** $\ddot y_{jack} = -g$, so between bounces its position is a parabola and its
  velocity a straight line of slope −9.8 m/s². The velocity jumps up at each bounce off the bottom wall.
- **y of the box.** The box itself has $\ddot y_{box} = 0$, but each bounce off its bottom wall pushes
  it down. Its velocity falls in steps and its position curves downward: this is the sinking pair.
- **θ of the box.** Here the shaking appears directly: $\dot\omega_z = \tau/I$, so the box's spin
  rises and falls with a 3 s period, and the impacts add small steps.
- **θ of the jack.** No torque acts on the jack between impacts, and its inertia is the same about
  every axis, so its spin is constant between bounces. The spin graphs are flat with steps.
- **Acceleration.** These are the smooth accelerations between impacts: zero for every straight motion,
  $-g$ for $y_{jack}$, and the shaking curve $A\cos(2\pi t/3)/I$ for the box's twist about z. An
  impact lasts no time at all, so its acceleration has no finite value. Its effect is the jump in
  velocity, the area under an infinitely tall, infinitely thin spike.
- **Jack inside versus in the world.** The difference is the box's own motion. Inside, the jack
  stays within ±(half-width − arm − ball). In the world it also sinks with the box. A turn is the
  same either way, so the two jack lines overlap in the angle graphs.
        """),
    ])
    return


@app.cell
def _(EQ, mo, np, run):
    # The first impact of this run, worked out with its own numbers
    def _worked(hit):
        wall, ball = divmod(hit.contact, EQ.n)
        side = dict(zip(EQ.axes, ["+x", "+y (top)", "+z", "−x", "−y (bottom)", "−z"]))
        mass, D = np.array(EQ.mass(run.params)), np.array(hit.D)
        before, after = np.array(hit.before), np.array(hit.after)
        a, b = float((D**2 / mass).sum()), hit.rate
        lam = -2 * b / a
        energy = [0.5 * float((mass * v**2).sum()) for v in (before, after)]
        names = [
            r"\dot x_{box}", r"\dot y_{box}", r"\dot z_{box}",
            r"\omega_{x,box}", r"\omega_{y,box}", r"\omega_{z,box}",
            r"\dot x_{jack}", r"\dot y_{jack}", r"\dot z_{jack}",
            r"\omega_{x,jack}", r"\omega_{y,jack}", r"\omega_{z,jack}",
        ]
        rows = "\n".join(
            f"| ${n}$ | {u:.4f} | {m:.4g} | {d:.4f} | {w:.4f} |"
            for n, u, m, d, w in zip(
                names, before.round(4) + 0, mass, D.round(4) + 0, after.round(4) + 0  # no "-0"
            )
        )
        return mo.md(rf"""
At **t = {hit.time:.4f} s** the jack's **{side[EQ.axes[ball]]}** ball reached the box's
**{side[EQ.axes[wall]]}** wall. These are the numbers the simulation used.

$$a=\sum_i \frac{{D\phi_i^2}}{{M_i}}={a:.4f}\ \text{{kg}}^{{-1}},\qquad
b=\sum_i D\phi_i\,\dot q_i^-={b:.4f}\ \text{{m/s}},\qquad
\lambda=\frac{{-2b}}{{a}}={lam:.4f}\ \text{{kg·m/s}}$$

Each velocity then changes by $\lambda\,D\phi_i/M_i$:

| Velocity | Before | $M_i$ | $D\phi_i$ | After |
| :--- | ---: | ---: | ---: | ---: |
{rows}

The first three rows of each body are in m/s, with $M_i$ in kg. The $\omega$ rows are in rad/s, with $M_i$ in
kg·m², and use that body's own axes.

Check: the kinetic energy was {energy[0]:.6f} J before and {energy[1]:.6f} J after. The gap was
closing at {-b:.4f} m/s before and opening at {float(D @ after):.4f} m/s after.
        """)

    mo.accordion({
        "The first impact of this run, with its numbers":
            _worked(run.first_impact) if run.first_impact else mo.md("This run had no impacts."),
    })
    return


@app.cell
def _(GRAVITY, make_params, mo, np, panel_grid, sliders, sym, EQ):
    # How it works, built up one piece at a time. The shaking graph uses the current sliders.
    _m_j, _m_b, _L_j, _L_b, _A, *_ = make_params({_k: _s.value for _k, _s in sliders.items()})
    _I = 4 * _m_b * _L_b**2
    _t = np.linspace(0, 10, 1001)
    _tau = _A * np.cos(2 * np.pi * _t / 3)
    _swing = abs(_A) / _I * (3 / (2 * np.pi)) ** 2
    shake_plot = panel_grid([
        ("Shaking torque τ", "N·m", _t, [("τ", _tau, "#2563EB", "solid")], 0.2),
        ("Box angular acceleration about z", "rad/s²", _t,
         [("θ̈_box", _tau / _I, "#2563EB", "solid")], 0.2),
    ], 300, every=1)

    _steps = mo.md(rf"""
Subscripts name the body, as in the original notebook: $x_{{box}}$, $y_{{jack}}$. A dot means rate of
change. $m_b$ and $m_j$ are the mass of each point mass, and y is up.

### 1. What is modeled

Two rigid bodies. The **jack** is six balls of mass $m_j$ at $\pm L_j$ along its three axes. The
**box** is a cube of half-width $L_b$ with a mass $m_b$ at the center of each wall. Gravity pulls both
down, a support carries the box's own weight, and a torque twists the box about z.

### 2. Coordinates: where each body is and how it is turned

$$q=(x_{{box}},\,y_{{box}},\,z_{{box}},\,w_{{box}},\;x_{{jack}},\,y_{{jack}},\,z_{{jack}},\,w_{{jack}})$$

The notebook used $(x_{{box}},y_{{box}},\theta_{{box}},x_{{jack}},y_{{jack}},\theta_{{jack}})$. One angle
cannot describe a turn in 3D, so each body has a rotation matrix $R$, updated as
$R\,e^{{\hat w}}$ with a small rotation vector $w$ that restarts at zero every step. In the original
plane this reduces to the notebook's matrix:

$$R_{{box}}=\begin{{bmatrix}}\cos\theta_{{box}}&-\sin\theta_{{box}}&0\\ \sin\theta_{{box}}&\cos\theta_{{box}}&0\\0&0&1\end{{bmatrix}}$$

A point fixed in a body moves with it. Ball 1 of the jack, at $(L_j,0,0)$ in the jack, is at

$$x_1=x_{{jack}}+L_jR_{{11}},\quad y_1=y_{{jack}}+L_jR_{{21}},\quad z_1=z_{{jack}}+L_jR_{{31}}
\qquad(R=R_{{jack}})$$

which in the plane is $x_1=x_{{jack}}+L_j\cos\theta_{{jack}}$, $y_1=y_{{jack}}+L_j\sin\theta_{{jack}}$.

### 3. Energy and the Lagrangian

Add $\tfrac12m|v|^2$ over every point mass. Four of the six masses are a distance $L$ from any axis,
so each body's rotational inertia is $4mL^2$ about every axis:

$$KE=\tfrac12(6m_b)|\dot p_{{box}}|^2+\tfrac12(4m_bL_b^2)|\omega_{{box}}|^2
+\tfrac12(6m_j)|\dot p_{{jack}}|^2+\tfrac12(4m_jL_j^2)|\omega_{{jack}}|^2$$

$$V=6m_b\,g\,y_{{box}}+6m_j\,g\,y_{{jack}},\qquad L=KE-V$$

### 4. Euler–Lagrange equations: the accelerations

$$\frac{{d}}{{dt}}\frac{{\partial L}}{{\partial\dot q}}-\frac{{\partial L}}{{\partial q}}=F_{{outside}}$$

| Coordinate | Equation | Solution |
| :--- | :--- | :--- |
| $x_{{box}}$, $z_{{box}}$ | $6m_b\,\ddot x_{{box}}=0$ | $\ddot x_{{box}}=\ddot z_{{box}}=0$ |
| $y_{{box}}$ | $6m_b\,\ddot y_{{box}}+6m_bg=6m_bg$ (support) | $\ddot y_{{box}}=0$ |
| box turning | $4m_bL_b^2\,\dot\omega_{{box}}=R_{{box}}^T\,\tau\hat z$ | $\dot\omega_{{box}}=\dfrac{{\tau}}{{4m_bL_b^2}}\,R_{{box}}^T\hat z$ |
| $x_{{jack}}$, $z_{{jack}}$ | $6m_j\,\ddot x_{{jack}}=0$ | $\ddot x_{{jack}}=\ddot z_{{jack}}=0$ |
| $y_{{jack}}$ | $6m_j\,\ddot y_{{jack}}+6m_jg=0$ | $\ddot y_{{jack}}=-g$ |
| jack turning | $4m_jL_j^2\,\dot\omega_{{jack}}=0$ | $\dot\omega_{{jack}}=0$ |

The usual extra term $\omega\times(I\omega)$ is zero because each inertia is the same about every axis.
Between impacts the two bodies do not affect each other at all.

### 5. The shaking and the acceleration it causes

The shake strength $A$ sets the torque $\tau = A\cos(2\pi t/3)$. Dividing by the box's inertia gives
its angular acceleration about the world z axis:

$$\ddot\theta_{{box}}=\frac{{A\cos(2\pi t/3)}}{{4m_bL_b^2}}$$

With the current sliders, $A$ = {_A:.1f} N·m and $4m_bL_b^2$ = {_I:.3f} kg·m², so the peak is
{abs(_A) / _I:.2f} rad/s². Integrating twice, the shake alone swings the box back and forth by
$\pm A/(I\Omega^2)$ = {_swing:.2f} rad ({np.degrees(_swing):.0f}°) on top of its starting spin,
with $\Omega = 2\pi/3$ rad/s. Doubling $A$ doubles all of these. Doubling the box's width quarters
them, because $I$ grows with $L_b^2$. A negative $A$ is the same curve flipped. This is the curve in
the "Acceleration" graphs above, apart from small changes when the box tips.
    """)

    _steps2 = mo.md(rf"""
### 6. Stepping forward in time

The accelerations are integrated with fourth-order Runge–Kutta, using steps of $h$ = 0.0025 s:

$$s(t+h)=s(t)+\tfrac h6(k_1+2k_2+2k_3+k_4)$$

where $k_1 \ldots k_4$ are the rates of change at the start, twice in the middle, and at the end of the
step, each at its own time for the torque. Rotations are multiplied rather than added:
$R(t+h)=R(t)\,e^{{\hat w}}$.

### 7. The walls: how far each ball is from each wall

Ball $k$, at $(x_k,y_k,z_k)$ in the world and $r$ in the jack, seen from the box is at

$$b=R_{{box}}^T\begin{{bmatrix}}x_k-x_{{box}}\\y_k-y_{{box}}\\z_k-z_{{box}}\end{{bmatrix}},\qquad
\phi=L_b-\rho-n\cdot b$$

with $n$ the wall's outward direction and $\rho$ = 2 cm the ball's radius. $\phi$ is the gap: positive
inside, zero at contact. For the bottom wall, $n=(0,-1,0)$, in the plane:

$$\phi_{{bottom,k}}=L_b-\rho-(x_k-x_{{box}})\sin\theta_{{box}}+(y_k-y_{{box}})\cos\theta_{{box}}$$

Its gradient is the direction a wall can push:

$$D\phi=\big[\,(R_{{box}}n)^T,\;(b\times n)^T,\;-(R_{{box}}n)^T,\;-(r\times R_{{jack}}^TR_{{box}}n)^T\big]$$

### 8. An impact

Superscript − is just before and + just after. Momentum can only jump along $D\phi$, and energy is
unchanged:

$$p^+-p^-=\lambda\,D\phi^T,\qquad H^+=H^-$$

Row by row, with $N=R_{{box}}n$:

$$\dot x_{{box}}^+=\dot x_{{box}}^-+\frac{{\lambda N_x}}{{6m_b}},\quad
\dot x_{{jack}}^+=\dot x_{{jack}}^--\frac{{\lambda N_x}}{{6m_j}},\quad
\omega_{{box}}^+=\omega_{{box}}^-+\frac{{\lambda\,(b\times n)}}{{4m_bL_b^2}},\quad
\omega_{{jack}}^+=\omega_{{jack}}^--\frac{{\lambda\,(r\times R_{{jack}}^TN)}}{{4m_jL_j^2}}$$

and the same for y and z. Putting these into $H^+=H^-$ leaves $\tfrac12a\lambda^2+b_0\lambda=0$, with
$b_0=D\phi\,\dot q^-$ the closing speed and

$$a=\frac1{{6m_b}}+\frac1{{6m_j}}+\frac{{|b\times n|^2}}{{4m_bL_b^2}}+\frac{{|r\times R_{{jack}}^TN|^2}}{{4m_jL_j^2}}$$

One root is $\lambda=0$, meaning nothing happened. `sym.solve` finds the other once:

$$\lambda={sym.latex(EQ.lam_sol).replace("b", "b_0")}$$

Afterwards the gap opens exactly as fast as it was closing.

### 9. Why the jack cannot escape

Each step is a trial, kept only if all 36 gaps are positive. Otherwise the simulation returns to the
last valid state, applies the impact to the wall the jack is moving into most deeply, and tries again.
If it ever failed to find a valid step, it would stop with an error rather than show the jack outside.

### 10. Checking the answer

No outside force acts along x or z, or twists about y, so $p_x$, $p_z$ and $L_y$ never change, even
in an impact. With the shaking off, the energy $KE+6m_jg\,y_{{jack}}$ is constant too. The
conservation table and the graphs above check these on every run.
    """)
    mo.vstack([
        mo.md("## How it works"),
        mo.accordion({"The physics, step by step": mo.vstack([_steps, shake_plot, _steps2])}),
    ])
    return


@app.cell
def _(mo):
    mo.accordion({
        "The constraints, and what changed from the original notebook": mo.md(r"""
A constraint here is any rule the motion has to obey. The main one is that **all 36 gaps between the
jack's 6 balls and the box's 6 walls must stay positive**.

### Rules kept from the original notebook

| Rule | Effect on the motion |
| :--- | :--- |
| Both bodies are rigid and made of point masses | Their inertia never changes |
| Impacts are instant and lose no energy | The jack never settles down. A real one would |
| No friction or air resistance | A wall pushes only along its normal. It can still spin the jack, because it pushes on a ball away from the jack's center |
| The support force equals the box's own weight | The support does not carry the jack, so the pair falls with acceleration $\frac{m_{jack}}{m_{box}+m_{jack}}\,g$, where each mass is the body's total. That is about 12 m in 10 s at the default settings. The camera follows the box |
| Nothing else holds the box | The jack can push the box sideways and turn it |
| The shaking is a torque $A\cos(2\pi t/3)$ about z | The box's angle is not prescribed. It results from the torque and the impacts |
| $g$ = 9.8 m/s², and by default the box starts turning at −1.5 rad/s | Same as before. The starting spin is now a slider, so it can be set to 0 |

### Rules that changed

| | Original notebook | This app | Effect on the motion |
| :--- | :--- | :--- | :--- |
| Directions | x, y and one angle per body: 6 coordinates | x, y, z and full rotation: 12 coordinates | The box and jack can tumble out of the original plane, so $\theta_{box}$ alone no longer describes the box |
| Masses | 4 per body | 6 per body | Total mass is $6m$ instead of $4m$. Inertia is still $4mL^2$ |
| Wall rule | 16 values of φ, negative inside for some walls and positive for others | 36 values, all positive inside | "Outside" has one meaning, so it can be tested |
| When an impact happens | When any $\lvert\phi\rvert$ is under 0.1 m, inside or outside | When a trial step would put a ball through a wall. The step is undone first | The original could bounce early, bounce twice, or let the jack through. Here no saved step has the jack outside |
| Which impact | The first one in the list | The deepest wall the jack is moving toward, one at a time | Corner hits are handled as several quick impacts |
| Direction of push | Any nonzero λ | λ > 0 only | A wall can push but never pull |
| Size of a ball | A point | 2 cm radius | Contact is at the ball's surface, so it bounces 2 cm sooner |
| Time step | 0.01 s | 0.0025 s | An impact is applied at most 0.0025 s early, which moves the bounce by about 1 cm for the fastest hits and less for the rest |
| Torque inside a step | One time for all four RK4 stages | Each stage's own time | The shaking is followed more accurately |
| Jack's start | At rest and level | Tilted, and moving at 0.5 m/s along z | Without this the motion would stay in the original plane |
| Box | 1,600 cm wide, 600 kg in total | 80 cm wide by default and 100 cm at most, 12 kg | The jack crosses it in a fraction of a second, so there are far more impacts |
| Jack | Arms of 100 cm, 8 kg in total | Arms of 8 cm, 0.3 kg | The box is 40 times the jack's mass instead of 75, so each hit moves it more |
| Shaking | 25,000 N·m, one direction | 3 N·m, adjustable from −5 to 5 | Scaled to the smaller box. Its peak angular acceleration is 2.3 rad/s² instead of 0.65 |

**Why this matters.** Over 16 settings of the original impact logic, the jack crossed a wall in all
16 and escaped completely in 4. The new rules remove that, at the cost of a small error in when each
bounce happens. Bouncing is chaotic, so small differences grow: two versions agree closely at first
and look different several seconds later.
        """),
        "Shake direction: what a negative shake strength means": mo.md(r"""
The torque is $\tau = A\cos(2\pi t/3)$. A negative $A$ is allowed, and it simply starts the twist the
other way: clockwise (−z) instead of counterclockwise (+z). The arrows in the 3D view flip to match.

Because $-\cos(x) = \cos(x + \pi)$, a negative $A$ is the same shake started half a period (1.5 s)
later. It is not a new kind of motion, but it does change the run. By default the box starts out
spinning clockwise at −1.5 rad/s, so a positive $A$ first slows it down, while a negative $A$ first
speeds it up. Since bouncing is chaotic, the two runs soon look completely different.

**Zero shake.** With $A = 0$ there is no torque at all, and the arrows disappear. If the box still
turns, that is its starting spin, which is a separate slider. Set both to 0 and the box only moves
when the jack hits it: each hit pushes and twists it a little, and the jack's landings on the bottom
wall carry it downward.
        """),
        "Why the original numbers were so large, and what changes when they are scaled down": mo.md(r"""
*A note in the voice of an engineering professor.*

**Why the notebook's values were large.** I don't think the numbers were meant as a real object. They
were chosen to make a readable animation on a Plotly grid running from −16 to 16 with one tick per unit,
so a 16-wide box and a 2-wide jack fill the frame nicely. The rest follows from that choice. A box of 4 ×
150 kg at 8 m has $I = 4mL^2$ = 38,400 kg·m², so turning it visibly took a torque of 25,000 N·m. A
box 75 times heavier than the jack matched the write-up's aim that the box should barely react. And
large lengths quietly hid a weakness: the impact test fired when a gap was under 0.1, which is 1.25%
of an 8-unit half-width but would be 25% of a 40 cm one.

**What a professor would ask before scaling.** Physics is set by ratios, not raw numbers. With
$\Omega = 2\pi/3$ rad/s the shaking frequency, four dimensionless groups describe this system:

| Group | Meaning | Original | Default here |
| :--- | :--- | ---: | ---: |
| $m_b/m_j$ | how much the box resists the jack | 75 | 40 |
| $L_j/L_b$ | jack size relative to the box | 0.125 | 0.20 |
| $A/(I_b\Omega^2)$ | how far the shake swings the box (rad) | 0.15 | 0.53 |
| $g/(L_b\Omega^2)$ | how fast the jack falls compared with the shake | 0.28 | 5.6 |
| $\omega_0/\Omega$ | starting spin compared with the shake | 0.72 | 0.72 |

**Concerns with scaling down.**

1. **Gravity doesn't scale.** Shrinking every length by 20 keeps $g$ = 9.8 m/s², so the jack crosses
   the box about √20 ≈ 4.5 times faster compared with the 3 s shake. The $g/(L_b\Omega^2)$ row changes by a factor of 20. The
   scaled system is **not the same motion in miniature**; it is a busier, more gravity-dominated
   regime. To keep the original motion at 40 cm, the period would have to shrink to $3\sqrt{0.4/8}$ ≈ 0.67 s.
2. **Fixed tolerances must scale.** Any absolute threshold, like the notebook's 0.1, has to shrink with
   the geometry or it becomes a large error.
3. **The time step must resolve the faster motion.** Bounces come every few hundredths of a second
   here, so the step went from 0.01 s to 0.0025 s, and the impact logic was changed so that no step
   can skip past a wall.
4. **Realism.** 12 kg and 0.3 kg are plausible for a small crate and a heavy toy, but real impacts lose
   energy and real walls have friction, so a real jack would settle where this one keeps bouncing.
5. **Is a 3 s twist realistic?** A person shaking a box does it at about 2 to 5 Hz, not 0.33 Hz, and
   moves it rather than only twisting it. The slow twist was kept to stay faithful to the notebook.
        """),
        "Ideas for extending the model": mo.md(r"""
*In the voice of an engineering professor: small additions that each bring out a new phenomenon.*

1. **Shake the box by moving it, not twisting it.** Prescribe the box's position and angle, like a hand or
   a shaker table: $y_{box}(t) = Y\sin(2\pi f t)$. This is closer to reality and makes the energy input
   easy to control. With the shaking at the right frequency, you can look for resonance in how high the
   jack bounces.
2. **Lose energy at each bounce.** Use a coefficient of restitution $e<1$, giving
   $\lambda = -(1+e)\,b/a$. The jack then settles onto the bottom wall. This needs resting contact, a
   step up in difficulty and a classic topic.
3. **Add friction at the walls.** Coulomb friction turns sliding into spin, so the jack picks up
   rotation the way a real die does.
4. **Put the box on a floor or springs** instead of a force that cancels its weight. The box can then
   bounce too, and the sinking disappears.
5. **Drive the jack instead of the box**, for example with a force from a magnet. The box's recoil then
   shows momentum conservation directly.
6. **Turn off gravity.** Every momentum and the energy stay conserved without shaking, and the jack
   becomes a 3D billiard, a standard model of chaos. Run two copies whose starting angles differ by
   $10^{-9}$ rad and plot how fast they separate. The slope is the Lyapunov exponent.
7. **Give the jack unequal arms.** Its inertia then differs about each axis, so
   $\omega\times(I\omega)$ is no longer zero, and a jack spun about its middle axis tumbles: the
   tennis racket (Dzhanibekov) effect.
8. **Sweep the shaking period** and plot the average energy gained, to map where the jack heats up
   fastest.
        """),
        "How the sliders reach the equations, and why it is so fast": mo.md(r"""
All of this is in `jack_3d.py`. Search the file for `SLIDER STEP` to find each place.

1. **Limits.** `INPUTS` lists each slider's name, unit, default, minimum and maximum. Lengths are in cm.
2. **Moving a slider.** Its value is saved. Press **Apply settings** to redraw the still picture.
   No motion is calculated.
3. **Pressing Play.** The saved values are copied and passed to `simulate`.
4. **Naming them.** `make_params` puts the values in the order $(m_j, m_b, L_j, L_b, A, g, \rho)$,
   converting centimeters to meters, and `start_angle` converts the angle to radians.
5. **Using them.** `simulate` gives those numbers to the acceleration, gap and impact functions.

For example, setting the box half-width to 50 cm replaces $L_b$ with 0.5 m in
$\dot\omega_{box}=A\cos(2\pi t/3)/(4m_bL_b^2)$ and in every gap $\phi=L_b-\rho-n\cdot b$.

**Why it is fast**

- **The algebra happens once**, while the page loads. The sizes stay as letters, so one solution fits
  every slider setting.
- **The solved formulas become ordinary arithmetic.** A run has 4,000 steps with 4 evaluations each.
- **The impact formula is already solved.** Using it takes about 0.02 ms, compared with about 570 ms for
  calling `sym.solve` at each impact.
- **Nothing is calculated during playback.** The whole run finishes first, in about a second in a
  browser, and is then played back.
        """),
        "Where each course idea is used": mo.md(r"""
| Idea | Where |
| --- | --- |
| Variational principle, Euler–Lagrange | All motion comes from $L = KE - V$ plus outside forces |
| Coordinate independence | Local rotation coordinates, reset each step |
| Numerical integration | RK4 with weights 1-2-2-1 |
| Energy and the Hamiltonian | Constant without shaking, and across every impact |
| Noether's theorem | $p_x$, $p_z$ and $L_y$: no outside force acts along x or z, or twists about y |
| Impact equations | Momentum jumps along $D\phi$ with $H$ unchanged |
| SO(3) and SE(3) | 4×4 transformations, inverse, hat and unhat |
| Matrix exponential | Rotation updates, with no Euler-angle singularities |
        """),
    })
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How the program works

    *For a first-year engineering or computer science student.*

    The program has two halves: **Python works out the motion**, and **the browser draws it**.

    1. **Write the physics once, with letters.** SymPy, a Python library for algebra, takes the energy
       of the box and jack and derives their equations of motion, keeping masses and sizes as
       symbols such as $m_b$ and $L_b$. This happens once, when the page opens.
    2. **Turn the algebra into fast functions.** `sym.lambdify` converts each formula into an ordinary
       Python function that takes numbers and returns numbers.
    3. **Step through time.** When you press Play, a loop moves the simulation forward 0.0025 s at a time,
       4,000 times. Each step asks: "is any ball through a wall?" If so, it undoes the step, applies the
       bounce formula, and tries again.
    4. **Save the frames.** The positions and rotations are stored, 50 per second of motion.
    5. **Draw them.** A small JavaScript widget uses three.js, a 3D graphics library, to draw each saved
       frame. Plotly draws the graphs.
    6. **Run it all in your browser.** marimo turns the Python file into this page, and Pyodide runs
       Python inside the browser, so the whole site is static files with no server doing the math.
    7. **Test it.** Automated tests check the physics (the jack never escapes, momentum is conserved)
       and click through the page in a headless browser before anything is published.
    """)
    return


if __name__ == "__main__":
    app.run()
