"""Checks for the 2D simulation in jack_2d.py. Run with: .venv/bin/python -m pytest tests"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def j2():
    import jack_2d

    return SimpleNamespace(**jack_2d.app.run()[1])


def run(j2, dt=None, tspan=None, s0=None, **changes):
    params = j2.make_params(**changes)
    s0 = j2.S0 if s0 is None else s0
    out = j2.simulate(j2.dyn, s0, tspan or j2.TSPAN, dt or j2.DT, params)
    return params, *out


def smallest_phi(j2, traj, params):
    return min(min(j2.phi_func(s, params)) for s in traj.T)


# --- The jack never leaves the box -------------------------------------------------

ACCEPTANCE = (
    [dict(m_jack=v) for v in (0.5, 1, 2, 5, 20, 50)]
    + [dict(m_box=v) for v in (20, 50, 150, 300)]
    + [dict(L_box=v) for v in (3, 5, 6, 8, 10, 12)]
)


@pytest.mark.parametrize("changes", ACCEPTANCE, ids=str)
def test_jack_stays_inside(j2, changes):
    params, tvec, traj, impacts = run(j2, **changes)
    assert tvec[-1] == pytest.approx(10)
    assert impacts, "expected at least one impact"
    assert smallest_phi(j2, traj, params) > 0


@pytest.mark.parametrize("dt", [0.01, 0.005, 0.001])
def test_jack_stays_inside_at_other_time_steps(j2, dt):
    params, _, traj, _ = run(j2, dt=dt)
    assert smallest_phi(j2, traj, params) > 0


@pytest.mark.parametrize("seed", range(12))
def test_jack_stays_inside_between_listed_values(j2, seed):
    """Everything changed at once, including a tilted, moving start."""
    rng = np.random.default_rng(seed)
    changes = dict(
        m_box=rng.uniform(20, 300), m_jack=rng.uniform(0.5, 50), L_box=rng.uniform(3, 12),
        L_j=rng.uniform(0.5, 2), amp_F=rng.uniform(0, 50000),
    )
    s0 = j2.S0.copy()
    s0[[2, 5]] = rng.uniform(-np.pi, np.pi, 2)
    s0[9:] = rng.uniform(-3, 3, 3)
    params, _, traj, _ = run(j2, s0=s0, **changes)
    assert smallest_phi(j2, traj, params) > 0


# --- Physics -----------------------------------------------------------------------

def test_wall_signs_and_distances(j2):
    """At the center every phi is positive: 7 m for the facing mass, 9 m for the far one."""
    phi = np.reshape(j2.phi_func(np.zeros(12), j2.make_params()), (4, 4))
    expected = np.full((4, 4), 8.0)
    for wall in range(4):  # wall i and mass i lie in the same direction
        expected[wall, wall] = 7
        expected[wall, (wall + 2) % 4] = 9
    np.testing.assert_allclose(phi, expected, atol=1e-12)


def test_gradient_matches_finite_difference(j2):
    params = j2.make_params()
    s = np.random.default_rng(1).uniform(-1, 1, 12)
    numeric = np.zeros((16, 6))
    for k in range(6):
        e = np.zeros(12)
        e[k] = 1e-6
        numeric[:, k] = np.subtract(j2.phi_func(s + e, params), j2.phi_func(s - e, params)) / 2e-6
    np.testing.assert_allclose(j2.dphi_func(s, params), numeric, atol=1e-6)


@pytest.mark.parametrize("contact", [0, 5, 10, 15])
def test_impact_matches_full_symbolic_solve(j2, contact):
    """The fast formula agrees with the notebook's sym.solve on all seven equations."""
    sym = j2.sym
    params = j2.make_params()
    s = np.random.default_rng(contact).uniform(-1, 1, 12)
    D = j2.dphi_func(s, params)[contact]
    if D @ s[6:] > 0:
        s[6:] *= -1
    after = j2.impact_update(s, contact, params)
    known = dict(zip(j2.q_dum + j2.qd_dum + j2.param_syms, map(float, (*s, *params))))
    roots = sym.solve(j2.imp_list[contact].subs(known), [*j2.plus_list, j2.lambd], dict=True)
    best = max(roots, key=lambda root: root[j2.lambd])
    expected = [float(best[v]) for v in j2.plus_list]
    np.testing.assert_allclose(after[6:], expected, rtol=1e-9, atol=1e-12)
    assert D @ after[6:] == pytest.approx(-(D @ s[6:]))


def test_receding_contact_is_an_error_not_none(j2):
    params = j2.make_params()
    s = np.zeros(12)
    s[9] = -1.0  # moving away from wall 1
    with pytest.raises(RuntimeError):
        j2.impact_update(s, 0, params)


def test_energy_and_horizontal_momentum_without_shaking(j2):
    s0 = j2.S0.copy()
    s0[9:] = [1.5, 0, 0.7]
    params, _, traj, impacts = run(j2, s0=s0, amp_F=0)
    assert len(impacts) > 3
    energy = np.array([j2.energy_func(s, params) for s in traj.T])
    assert np.abs(energy - energy[0]).max() / abs(energy[0]) < 1e-6
    momentum = 4 * params[0] * traj[6] + 4 * params[1] * traj[9]
    assert np.abs(momentum - momentum[0]).max() / abs(momentum[0]) < 1e-6


# --- Related bugs listed in the prompt ---------------------------------------------

def test_body_is_explicit_when_lengths_match(j2):
    assert j2.side("box", 3, 1) == j2.side("jack", 3, 1)
    assert list(j2.side("box", 3, 1)[0:2, 3]) == [3, 0]  # wall 1 is offset in x only


def test_shaking_is_integrated_with_stage_times(j2):
    """Before any impact, box spin has an exact solution."""
    params, tvec, traj, impacts = run(j2, tspan=(0, 1))
    assert not impacts
    w = 2 * np.pi / 3
    inertia = 4 * params[0] * params[2] ** 2
    exact = -1.5 + params[4] / inertia / w * np.sin(w * tvec)
    assert np.abs(traj[8] - exact).max() < 1e-10


def test_time_array_matches_dt(j2):
    _, tvec, traj, _ = run(j2, tspan=(0, 0.1))
    np.testing.assert_allclose(np.diff(tvec), j2.DT, rtol=1e-9)
    np.testing.assert_array_equal(traj[:, 0], j2.S0)


def test_bad_start_and_repeat_cap_raise(j2):
    with pytest.raises(ValueError):
        run(j2, L_j=9)
    with pytest.raises(RuntimeError, match="not resolved"):
        j2.simulate(j2.dyn, j2.S0, j2.TSPAN, j2.DT, j2.make_params(), max_repeats=0)
