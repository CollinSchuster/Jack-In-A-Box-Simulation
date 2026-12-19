<div align="center">

# Jack in the Box

**A rigid jack bouncing inside a shaken box, simulated from first principles in 2D and 3D.**

<a href="https://collinschuster.github.io/Jack-In-A-Box-Simulation/"><img src="https://img.shields.io/badge/▶_Open_the_live_simulation-15803D?style=for-the-badge" alt="Open the live simulation" height="42"></a>

Runs entirely in your browser. Nothing to install. The first load takes about 30 seconds.

[![Build and tests](https://github.com/CollinSchuster/Jack-In-A-Box-Simulation/actions/workflows/pages.yml/badge.svg)](https://github.com/CollinSchuster/Jack-In-A-Box-Simulation/actions/workflows/pages.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![SymPy](https://img.shields.io/badge/SymPy-symbolic_math-3B5526?logo=sympy&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-3D_view-000000?logo=threedotjs&logoColor=white)

<a href="https://collinschuster.github.io/Jack-In-A-Box-Simulation/"><img src="site/2d/media/jack_3d.gif" alt="Screen recording of the 3D app: a jack bounces inside a turning, transparent box while arrows show the shaking torque" width="820"></a>

<sub>The 3D app. Click the animation to open it, or <a href="3D-jack-in-the-box.mov">watch the recording</a>.</sub>

</div>

## Overview

This began as my final project for ME 314, a university course on the dynamics of mechanical systems:
a planar simulation in a Jupyter notebook. I later corrected it, extended it to three dimensions, and
turned it into an interactive website.

- **Physics derived, not scripted.** SymPy derives the equations of motion from the system's energy
  using the Euler–Lagrange equations.
- **The jack cannot escape.** A step that would put it through a wall is undone, and the impact is
  applied first. At every saved step, all 36 ball-to-wall gaps are positive.
- **Checked against conservation laws.** Each run reports whether momentum, angular momentum and
  energy behave as theory predicts.
- **No server.** Python runs in the browser through Pyodide, so the site is only static files.

## The two simulations

| | [3D simulation](https://collinschuster.github.io/Jack-In-A-Box-Simulation/) | [2D simulation](https://collinschuster.github.io/Jack-In-A-Box-Simulation/2d/) |
| :--- | :--- | :--- |
| **What it is** | An interactive app | The original project, corrected and written up |
| **Coordinates** | 12, with full rotation | 6, in a plane |
| **Wall constraints** | 36 | 16 |
| **What you can do** | Set masses, sizes, spin and shake strength, then press Play | Read the derivation and watch the result |
| **Source** | [`jack_3d.py`](jack_3d.py) | [Corrected notebook](notebooks/jack_in_the_box_2d_corrected.ipynb) |

<div align="center">

<a href="https://collinschuster.github.io/Jack-In-A-Box-Simulation/2d/"><img src="site/2d/media/jack_2d.gif" alt="Animation of the 2D simulation: a green jack bounces inside a turning red box" width="420"></a>

<sub>The 2D simulation. Click the animation to read the write-up, or <a href="site/2d/media/jack_2d.mp4">watch the video</a>.</sub>

</div>

## How it works

```mermaid
flowchart LR
    A["Derive the equations<br>(SymPy)"] --> B["Convert to fast<br>functions"]
    B --> C["Take a trial step<br>(RK4, 0.0025 s)"]
    C --> D{"Through<br>a wall?"}
    D -- "No: keep it" --> E["Save the frame"]
    D -- "Yes: undo it" --> F["Apply the impact"]
    F --> C
    E --> G["Draw it<br>(three.js, Plotly)"]
```

Between impacts, both bodies follow the forced Euler–Lagrange equations:

$$\frac{d}{dt}\frac{\partial L}{\partial \dot q} - \frac{\partial L}{\partial q} = F_{ext}$$

At an impact, momentum jumps along the gradient of the wall constraint $\phi$ while the energy $H$ is
unchanged. That gives the size of the jump in closed form, where $M$ is the mass matrix:

$$p^+ - p^- = \lambda \nabla\phi, \qquad H^+ = H^- \quad\Longrightarrow\quad \lambda = \frac{-2 \nabla\phi \cdot \dot q^-}{\nabla\phi M^{-1} \nabla\phi^T}$$

The website explains each step, from a plain-language summary to the full derivation.

## Run it yourself

You need Python 3.12.

```sh
git clone https://github.com/CollinSchuster/Jack-In-A-Box-Simulation.git
cd Jack-In-A-Box-Simulation
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/marimo run jack_3d.py
```

<details>
<summary><b>Build the website, run the tests and other commands</b></summary>

<br>

| Task | Command |
| :--- | :--- |
| Open the 3D app with its code | `.venv/bin/marimo edit jack_3d.py` |
| Build the website into `dist/` | `.venv/bin/python build_site.py` |
| Preview the built website | `.venv/bin/python serve_site.py` |
| Install the browser used by the tests | `.venv/bin/playwright install chromium` |
| Run every test (build the website first) | `.venv/bin/python -m pytest tests` |
| Regenerate the corrected notebook | `.venv/bin/python make_2d_notebook.py` |
| Regenerate the 2D video and graphs (needs ffmpeg) | `.venv/bin/python make_2d_media.py` |

</details>

### The 2D notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CollinSchuster/Jack-In-A-Box-Simulation/blob/main/notebooks/jack_in_the_box_2d_corrected.ipynb)

Change the values in the **Parameters** cell, then run every cell. Each change from the
original is marked `# CORRECTION:` with its reason.

## Testing

Automated tests cover the physics (no escapes, conservation laws, agreement between the 2D and 3D
models) and click through the website in a real browser. Every push to `main` builds and tests the
site, and publishes it to GitHub Pages only if everything passes.

## Project layout

| Path | Contents |
| :--- | :--- |
| [`jack_3d.py`](jack_3d.py) | The 3D app: physics, 3D view, graphs and explanations |
| [`jack_2d.py`](jack_2d.py) | The 2D model, used to check the 3D one |
| [`notebooks/`](notebooks) | The corrected 2D notebook |
| [`site/2d/`](site/2d) | The 2D write-up, with its video and graphs |
| [`tests/`](tests) | Physics and browser tests |
| [`build_site.py`](build_site.py), [`serve_site.py`](serve_site.py) | Build and preview the website |
| [`.github/workflows/pages.yml`](.github/workflows/pages.yml) | Tests, builds and publishes the website |
