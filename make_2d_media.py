"""Render the 2D page's video and graphs from the corrected notebook's own simulation.

Writes site/2d/media/jack_2d.mp4, poster.png and graphs.png. Needs ffmpeg on the PATH.
The files are committed, so the website build does not need ffmpeg.
Run with: .venv/bin/python make_2d_media.py
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "notebooks" / "jack_in_the_box_2d_corrected.ipynb"
MEDIA = ROOT / "site" / "2d" / "media"
FPS = 30


def run_notebook():
    """Run the notebook's code cells, except the Plotly animation, and return its names."""
    code = [c.source for c in nbformat.read(NOTEBOOK, 4).cells
            if c.cell_type == "code" and c.source.strip() != "animate(traj)"]
    space = {}
    exec(compile("\n".join(code), str(NOTEBOOK), "exec"), space)
    return space


def corners(L, x, y, theta, points):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[x + c * px - s * py, y + s * px + c * py] for px, py in points])


def video(nb):
    traj, tvec, dt = nb["traj"], nb["tvec"], nb["dt"]
    L_box, L_j = nb["L_box"], nb["L_j"]
    every = round(1 / (FPS * dt))
    reach = np.sqrt(2) * L_box + 1
    xs, ys = traj[0], traj[1]
    box_pts = [(L_box, L_box), (L_box, -L_box), (-L_box, -L_box), (-L_box, L_box), (L_box, L_box)]

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=125)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.92, bottom=0.08)
    ax.set_xlim(xs.min() - reach, xs.max() + reach)
    ax.set_ylim(ys.min() - reach, ys.max() + reach)
    ax.set_aspect("equal")
    ax.grid(color="#E5E7EB")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Box with Jack, corrected simulation")
    (box,) = ax.plot([], [], color="red", lw=2.5, label="Box")
    (arm1,) = ax.plot([], [], color="green", lw=2.5, label="Jack")
    (arm2,) = ax.plot([], [], color="green", lw=2.5)
    (masses,) = ax.plot([], [], "o", color="purple", ms=6, label="Jack's masses")
    clock = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", family="monospace")
    ax.legend(loc="upper right")

    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    MEDIA.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(MEDIA / "jack_2d.mp4"), dpi=125):
        for k in range(0, traj.shape[1], every):
            b = corners(L_box, *traj[0:3, k], box_pts)
            j = corners(L_j, *traj[3:6, k], [(L_j, 0), (-L_j, 0), (0, -L_j), (0, L_j)])
            box.set_data(b[:, 0], b[:, 1])
            arm1.set_data(j[0:2, 0], j[0:2, 1])
            arm2.set_data(j[2:4, 0], j[2:4, 1])
            masses.set_data(j[:, 0], j[:, 1])
            clock.set_text(f"t = {tvec[k]:5.2f} s")
            writer.grab_frame()
            if k == 0:
                fig.savefig(MEDIA / "poster.png", dpi=100)
    plt.close(fig)


def graphs(nb):
    traj, tvec = nb["traj"], nb["tvec"]
    colors = ["#2563EB", "#D97706", "#9333EA"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, dpi=110)
    for ax, (title, rows, unit) in zip(axes.ravel(), [
        ("Box position", [0, 1, 2], "m, rad"), ("Jack position", [3, 4, 5], "m, rad"),
        ("Box velocity", [6, 7, 8], "m/s, rad/s"), ("Jack velocity", [9, 10, 11], "m/s, rad/s"),
    ]):
        for name, r, color in zip(["x", "y", "θ"], rows, colors):
            ax.plot(tvec, traj[r], color=color, lw=1.6, label=name + (" rate" if r >= 6 else ""))
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(color="#E5E7EB")
        ax.legend(loc="lower left", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(MEDIA / "graphs.png")
    plt.close(fig)


def main():
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed to write the video")
    nb = run_notebook()
    video(nb)
    graphs(nb)
    for name in ("jack_2d.mp4", "poster.png", "graphs.png"):
        print(f"{name}: {(MEDIA / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
