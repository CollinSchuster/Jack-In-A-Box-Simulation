"""Physics checks for jack_3d.py. Run with: .venv/bin/python -m pytest tests"""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def j3():
    import jack_3d

    return SimpleNamespace(**jack_3d.app.run()[1])


def run(j3, dt=None, state=None, **values):
    params = j3.make_params(values)
    state = state or j3.start_state(j3.start_angle(values), spin=j3.start_spin(values))
    return j3.simulate(j3.EQ, params, state, dt or j3.DT, j3.T_END)


def smallest_phi(j3, r):
    return min(min(j3.EQ.phi(*s[:4], r.params)) for s in r.states)


def excursion_bound(j3, r, dt):
    """Upper bound on how far a ball could pass a wall between two valid states.

    phi is positive at both ends of every accepted step, so inside the step it cannot go
    below -max|phi''| dt^2 / 8. Each term below bounds one part of that acceleration.
    """
    _, m_b, L_j, L_b, A, g, _ = r.params
    spin_b = np.linalg.norm(r.v[:, 3:6], axis=1).max()
    spin_j = np.linalg.norm(r.v[:, 9:], axis=1).max()
    speed = np.linalg.norm(r.v[:, 6:9] - r.v[:, 0:3], axis=1).max() + L_j * spin_j
    reach = np.sqrt(3) * L_b
    accel = (g + L_j * spin_j**2 + 2 * spin_b * speed + reach * spin_b**2
             + reach * A / (4 * m_b * L_b**2))
    return accel * dt**2 / 8


def assert_contained(j3, r, dt=None):
    assert smallest_phi(j3, r) > 0
    assert excursion_bound(j3, r, dt or j3.DT) < j3.BALL_RADIUS / 4


def assert_momentum_conserved(j3, r):
    c = j3.conserved(j3.EQ, r)
    assert j3.drift(c.p_x, c.p_scale) < 1e-6  # starts at zero
    assert j3.drift(c.p_z) < 1e-6
    assert j3.drift(c.L_y, c.L_scale) < 1e-6  # starts at zero


def random_pose(j3, rng):
    state = [list(rng.uniform(-0.1, 0.1, 3)), j3.exp_so3(rng.uniform(-2, 2, 3)),
             list(rng.uniform(-0.1, 0.1, 3)), j3.exp_so3(rng.uniform(-2, 2, 3)),
             list(rng.uniform(-2, 2, 12))]
    return state


# --- The jack never escapes --------------------------------------------------------

NAMES = ("m_j", "m_b", "L_j", "L_b", "A")


@pytest.mark.parametrize("theta_0", [-180, 180, -60, 90])
def test_every_slider_extreme(j3, theta_0):
    ends = [j3.INPUTS[k][3:5] for k in NAMES]
    for values in itertools.product(*ends):
        r = run(j3, theta_0=theta_0, **dict(zip(NAMES, values)))
        assert_contained(j3, r)
        assert_momentum_conserved(j3, r)
        np.testing.assert_allclose(r.R_b.transpose(0, 2, 1) @ r.R_b - np.eye(3), 0, atol=1e-10)
        np.testing.assert_allclose(r.R_j.transpose(0, 2, 1) @ r.R_j - np.eye(3), 0, atol=1e-10)


def test_random_slider_positions(j3):
    rng = np.random.default_rng(314)
    for _ in range(150):
        values = {k: rng.uniform(*v[3:5]) for k, v in j3.INPUTS.items()}
        assert_contained(j3, run(j3, **values))


@pytest.mark.parametrize("dt", [0.01, 0.005, 0.001])
def test_other_time_steps(j3, dt):
    assert smallest_phi(j3, run(j3, dt=dt)) > 0


def test_negative_shake_reverses_the_torque(j3):
    """A < 0 is the same shake half a period later, so it must match a shifted run."""
    r = run(j3, A=-3)
    assert_contained(j3, r)
    assert_momentum_conserved(j3, r)
    eq = j3.EQ
    v = [0.0] * 12
    R = j3.exp_so3([0, 0, 0])
    plus, minus = (np.array(eq.acc(R, v, 0.0, j3.make_params(dict(A=a))))[5] for a in (3, -3))
    assert plus > 0 and minus == pytest.approx(-plus)
    shifted = np.array(eq.acc(R, v, 1.5, j3.make_params(dict(A=3))))[5]
    assert shifted == pytest.approx(minus)


def test_lengths_are_entered_in_centimeters(j3):
    params = j3.make_params(dict(L_j=8, L_b=40))
    assert params[2:4] == pytest.approx((0.08, 0.4))
    assert j3.INPUTS["L_b"][1] == j3.INPUTS["L_j"][1] == "cm"


def test_box_is_at_most_one_metre_wide(j3):
    cm = j3.CM
    assert 2 * j3.INPUTS["L_b"][4] * cm <= 1
    assert j3.INPUTS["L_j"][4] * cm + j3.BALL_RADIUS < j3.INPUTS["L_b"][3] * cm


def test_jack_hits_front_or_back_wall(j3):
    faces = {j3.EQ.axes[k // 6] for _, k in run(j3).impacts}
    assert faces & {(0, 0, 1), (0, 0, -1)}


# --- Equations ---------------------------------------------------------------------

def test_equations_match_newton_euler(j3):
    """I w' + w x (I w) = R^T tau and M p'' = F - M g y, including unequal inertias."""
    rng = np.random.default_rng(0)
    for axes in (j3.EQ.axes, [a for a in j3.EQ.axes if a[2] == 0]):
        eq = j3.derive(axes)
        params = j3.make_params({})
        mass = np.array(eq.mass(params))
        _, Rb, _, _, v = random_pose(j3, rng)
        a = np.array(eq.acc(Rb, v, 0.4, params))
        v, R = np.array(v), np.reshape(Rb, (3, 3))
        tau = np.array([0, 0, params[4] * np.cos(2 * np.pi * 0.4 / 3)])
        for k, torque in ((3, R.T @ tau), (9, np.zeros(3))):
            I, w = mass[k:k + 3], v[k:k + 3]
            np.testing.assert_allclose(I * a[k:k + 3] + np.cross(w, I * w), torque, atol=1e-12)
        np.testing.assert_allclose(a[0:3], 0, atol=1e-12)
        np.testing.assert_allclose(a[6:9], [0, -params[5], 0], atol=1e-12)


def test_inertia_is_4mL2_about_every_axis(j3):
    m_j, m_b, L_j, L_b, *_ = params = j3.make_params({})
    expected = [6 * m_b] * 3 + [4 * m_b * L_b**2] * 3 + [6 * m_j] * 3 + [4 * m_j * L_j**2] * 3
    np.testing.assert_allclose(j3.EQ.mass(params), expected)


def test_gradient_matches_finite_difference(j3):
    params = j3.make_params({})
    pb, Rb, pj, Rj, v = random_pose(j3, np.random.default_rng(2))

    def phi(z):
        mul = lambda R, w: list((np.reshape(R, (3, 3)) @ np.reshape(j3.exp_so3(w), (3, 3))).ravel())
        return np.array(j3.EQ.phi(list(pb + z[:3]), mul(Rb, z[3:6]),
                                  list(pj + z[6:9]), mul(Rj, z[9:]), params))

    numeric = np.array([(phi(e) - phi(-e)) / 2e-6 for e in 1e-6 * np.eye(12)]).T
    exact = [j3.gradient(j3.EQ, (pb, Rb, pj, Rj, v), k, params) for k in range(36)]
    np.testing.assert_allclose(exact, numeric, atol=1e-6)


def test_impact_matches_full_symbolic_solve(j3):
    """The fast formula agrees with sym.solve on all 13 textbook impact equations."""
    sym, params = j3.sym, j3.make_params({})
    state = random_pose(j3, np.random.default_rng(3))
    D = j3.gradient(j3.EQ, state, 8, params)
    rate = float(np.dot(D, state[4]))
    if rate > 0:
        state[4], rate = [-u for u in state[4]], -rate
    mass = j3.EQ.mass(params)
    after = j3.impact_update(j3.EQ, state, D, rate, mass)[4]
    plus, lam = sym.symbols("v0:12", real=True), sym.symbols("lambda", real=True)
    eqs = [m * (u - u0) - lam * d for m, u, u0, d in zip(mass, plus, state[4], D)]
    eqs.append(sum(m * (u**2 - u0**2) / 2 for m, u, u0 in zip(mass, plus, state[4])))
    best = max(sym.solve(eqs, [*plus, lam], dict=True), key=lambda s: s[lam])
    np.testing.assert_allclose(after, [float(best[u]) for u in plus], rtol=1e-8, atol=1e-10)


def test_conservation_without_shaking(j3):
    r = run(j3, A=0)
    assert len(r.impacts) > 10
    assert j3.drift(j3.conserved(j3.EQ, r).energy) < 1e-6
    assert_momentum_conserved(j3, r)


def test_angular_momentum_check_catches_a_sign_error(j3):
    """Energy alone would miss this mistake, so make sure the L_y check does not."""
    params = j3.make_params({})
    state = random_pose(j3, np.random.default_rng(5))
    D = j3.gradient(j3.EQ, state, 8, params)
    mass = np.array(j3.EQ.mass(params))

    def jump_in_Ly(D):
        spin = np.reshape(state[1], (3, 3)) @ D[3:6] + np.reshape(state[3], (3, 3)) @ D[9:]
        return (spin + np.cross(state[0], D[:3]) + np.cross(state[2], D[6:9]))[1]

    assert abs(jump_in_Ly(np.array(D))) < 1e-12
    wrong = np.array(D)
    wrong[9:] *= -1
    assert abs(jump_in_Ly(wrong)) > 1e-4


def test_planar_case_matches_2d(j3):
    """Four in-plane masses, point contact and the notebook's starting state, for 5 s."""
    import jack_2d

    j2 = SimpleNamespace(**jack_2d.app.run()[1])
    p2 = j2.make_params()
    _, flat, hits2 = j2.simulate(j2.dyn, j2.S0, (0, 5), j2.DT, p2)

    eq = j3.derive([a for a in j3.EQ.axes if a[2] == 0])
    p3 = j3.make_params(dict(m_j=2, m_b=150, L_j=100, L_b=800, A=25000), ball_radius=0)
    r = j3.simulate(eq, p3, j3.start_state(0, tilt=(0, 0, 0), velocity=(0, 0, 0)), j2.DT, 5)
    assert len(r.impacts) == len(hits2) > 0
    np.testing.assert_allclose(r.p_b[:, :2].T, flat[0:2], atol=1e-4)
    np.testing.assert_allclose(r.p_j[:, :2].T, flat[3:5], atol=1e-4)
    for R, theta in ((r.R_b, flat[2]), (r.R_j, flat[5])):
        np.testing.assert_allclose(R[:, 0, 0], np.cos(theta), atol=1e-4)
        np.testing.assert_allclose(R[:, 1, 0], np.sin(theta), atol=1e-4)
    np.testing.assert_allclose(r.v[:, [0, 1, 5, 6, 7, 11]].T, flat[6:], atol=1e-4)


# --- Graphs ------------------------------------------------------------------------

def test_graph_angles(j3):
    """The graphed turn equals theta in the plane, and its rate is the world spin."""
    r = run(j3, theta_0=60)
    _, jack = j3.turns(r)
    spin = np.einsum("nij,nj->ni", r.R_j, r.v[:, 9:])
    quiet = np.linalg.norm(np.diff(spin, axis=0), axis=1) < 1e-9  # steps without an impact
    assert quiet.sum() > 3000
    np.testing.assert_allclose((np.diff(jack, axis=0) / j3.DT)[quiet], spin[:-1][quiet], atol=1e-6)

    eq = j3.derive([a for a in j3.EQ.axes if a[2] == 0])
    flat = j3.simulate(eq, j3.make_params({}), j3.start_state(1, (0, 0, 0), (0, 0, 0)), j3.DT, 5)
    box, _ = j3.turns(flat)
    theta = np.unwrap(np.arctan2(flat.R_b[:, 1, 0], flat.R_b[:, 0, 0]))
    np.testing.assert_allclose(box[:, 2], theta, atol=1e-9)
    np.testing.assert_allclose(box[:, :2], 0, atol=1e-12)
    assert box[0, 2] == pytest.approx(1)


def test_physics_notes_match_the_code(j3):
    """The expanded formulas on the page: the Dphi blocks, `a`, and the rate of falling."""
    params = j3.make_params({})
    m_j, m_b, L_j, L_b, _, g, rho = params
    state = random_pose(j3, np.random.default_rng(8))
    pb, Rb, pj, Rj = (np.array(x) for x in state[:4])
    Rb, Rj = Rb.reshape(3, 3), Rj.reshape(3, 3)
    for k in range(36):
        n, r = np.array(j3.EQ.axes[k // 6]), L_j * np.array(j3.EQ.axes[k % 6])
        b, N = Rb.T @ (pj + Rj @ r - pb), Rb @ n
        D = np.concatenate([N, np.cross(b, n), -N, -np.cross(r, Rj.T @ N)])
        np.testing.assert_allclose(j3.gradient(j3.EQ, state, k, params), D, atol=1e-12)
        assert j3.EQ.phi(*state[:4], params)[k] == pytest.approx(L_b - rho - n @ b)
        a = (1 / (6 * m_b) + 1 / (6 * m_j) + np.sum(np.cross(b, n)**2) / (4 * m_b * L_b**2)
             + np.sum(np.cross(r, Rj.T @ N)**2) / (4 * m_j * L_j**2))
        assert np.sum(D**2 / j3.EQ.mass(params)) == pytest.approx(a)

    r = run(j3)
    center = (m_b * r.p_b[:, 1] + m_j * r.p_j[:, 1]) / (m_b + m_j)
    assert center[-1] == pytest.approx(-0.5 * m_j / (m_b + m_j) * g * 10**2, rel=1e-3)


def test_zero_shake_leaves_only_the_jacks_hits(j3):
    """With no torque and no starting spin, the box sits still until the jack first hits it,
    and after that it moves only at impacts (between them it keeps a constant velocity)."""
    r = run(j3, A=0.0, spin_0=0.0)
    hit = r.first_impact.time
    assert hit > 0.05
    before = r.t < hit - j3.DT
    assert np.abs(r.p_b[before]).max() < 1e-12
    assert np.abs(r.R_b[before] - np.eye(3)).max() < 1e-12
    # Between impacts the box drifts in a straight line and keeps its spin: nothing but the
    # jack acts on it (its support cancels its own weight exactly)
    v = np.diff(r.p_b, axis=0) / j3.DT
    jumps = np.abs(np.diff(v, axis=0)).max(axis=1) > 1e-9
    assert jumps.sum() <= 3 * len(r.impacts)


def test_starting_spin_is_motion_not_torque(j3):
    """With A = 0 the box keeps the spin it starts with until the first hit."""
    for spin in (-1.5, 0.0, 2.0):
        r = run(j3, A=0.0, spin_0=spin)
        before = r.t < r.first_impact.time - j3.DT
        angle = np.unwrap(np.arctan2(r.R_b[before, 1, 0], r.R_b[before, 0, 0]))
        assert angle[-1] == pytest.approx(spin * r.t[before][-1], abs=1e-6)
