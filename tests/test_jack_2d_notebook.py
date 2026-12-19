"""Checks for the corrected 2D notebook, notebooks/jack_in_the_box_2d_corrected.ipynb.

The notebook's code is run directly, with the Parameters cell edited, at every value its
comments say was tested.
"""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import nbformat
import numpy as np
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "jack_in_the_box_2d_corrected.ipynb"
sys.path.insert(0, str(ROOT))


def cells():
    return [c.source for c in nbformat.read(NOTEBOOK, 4).cells if c.cell_type == "code"]


def run_notebook(**changes):
    """Run every code cell except the animation, with some parameters changed."""
    code = []
    for source in cells():
        if source.strip() == "animate(traj)":
            continue
        for name, value in changes.items():
            source, n = re.subn(rf"^{name} = [^#\n]+", f"{name} = {value!r}  ", source, flags=re.M)
            assert n <= 1
        code.append(source)
    space = {}
    exec(compile("\n".join(code), str(NOTEBOOK), "exec"), space)
    return SimpleNamespace(**space)


def smallest_gap(nb):
    return min(np.array(nb.phi_func(*s), dtype=float).min() for s in nb.traj.T)


def test_notebook_is_up_to_date():
    import make_2d_notebook

    built = [src for kind, src in make_2d_notebook.CELLS if kind == "code"]
    assert cells() == built, "run make_2d_notebook.py"


def test_matches_the_fixed_marimo_version():
    """Same equations and impact rules, so the same motion for the first 5 seconds."""
    import jack_2d

    nb = run_notebook(tspan=[0, 5])
    j2 = SimpleNamespace(**jack_2d.app.run()[1])
    _, flat, hits = j2.simulate(j2.dyn, j2.S0, (0, 5), j2.DT, j2.make_params())
    assert len(nb.impacts) == len(hits) > 0
    np.testing.assert_allclose(nb.traj, flat, atol=1e-6)


@pytest.mark.parametrize("name, value", [
    *[("m_jack", v) for v in (0.5, 1, 5, 20, 50)],
    *[("m_box", v) for v in (20, 50, 300)],
    *[("L_box", v) for v in (3, 5, 6, 10, 12)],
])
def test_jack_never_escapes(name, value):
    nb = run_notebook(**{name: value})
    assert smallest_gap(nb) > 0
    # Sideways momentum is conserved through every impact
    p_x = nb.tot_m_box * nb.traj[6] + nb.tot_m_jack * nb.traj[9]
    assert np.abs(p_x).max() < 1e-6 * max(1, np.abs(nb.tot_m_jack * nb.traj[9]).max())


def test_notebook_runs_as_a_notebook():
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK, 4)
    NotebookClient(nb, timeout=900, kernel_name="python3").execute()
    errors = [o for c in nb.cells for o in c.get("outputs", []) if o["output_type"] == "error"]
    assert errors == []
