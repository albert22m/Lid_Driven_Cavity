"""
Plot the fields written by the Fortran solver (output/*.bin).

Usage:
    python3 plot.py p        # pressure + isolines
    python3 plot.py mag      # velocity magnitude + streamlines
    python3 plot.py u        # u velocity
    python3 plot.py v        # v velocity

Options:
    --dir DIR    folder with the .bin files        (default: output)
    --img DIR    folder where the PNGs are saved   (default: DIR/img)
    --t T        time shown in the title           (default: t_end from meta.txt)
    --L L        domain size, Lx = Ly = L          (default: Lx from meta.txt)
    --show       open a window instead of only saving the PNG

t_end and Lx are read from DIR/meta.txt, written by the Fortran solver.
Use --t / --L only to override them.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "legend.fontsize": 11,
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
})

parser = argparse.ArgumentParser(description="Plot Fortran lid-driven cavity results")
parser.add_argument("field", choices=["p", "u", "v", "mag"],
                    help="p = pressure, u, v = velocity components, mag = |U|")
parser.add_argument("--dir", default="output")
parser.add_argument("--img", default=None,
                    help="folder for the PNGs (default: <dir>/img)")
parser.add_argument("--t", type=float, default=None,
                    help="time shown in the title (default: read from meta.txt)")
parser.add_argument("--L", type=float, default=None,
                    help="domain size (default: read from meta.txt)")
parser.add_argument("--show", action="store_true")
args = parser.parse_args()
if args.img is None:
    args.img = os.path.join(args.dir, "img")

if not args.show:
    plt.switch_backend("Agg")


def read_meta(directory):
    """Read key = value pairs written by write_metadata -> dict of floats."""
    meta = {}
    path = os.path.join(directory, "meta.txt")
    if not os.path.exists(path):
        print(f"warning: {path} not found, using defaults (use --t / --L)")
        return meta
    with open(path) as f:
        for line in f:
            if "=" in line:
                key, value = line.split("=", 1)
                meta[key.strip()] = float(value)
    return meta


meta = read_meta(args.dir)
if args.t is None:
    args.t = meta.get("t_end")
if args.L is None:
    args.L = meta.get("Lx", 1.0)
t_str = f"{args.t:.1f}" if args.t is not None else "?"


def read_field(name):
    """Read a Fortran stream file written by write_field -> array [i, j]."""
    path = os.path.join(args.dir, f"{name}.bin")
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}  (run ./cavity first)")
    data = np.fromfile(path, dtype=np.float64)
    n = int(round(np.sqrt(data.size)))
    if n * n != data.size:
        sys.exit(f"{path}: {data.size} values is not a square grid")
    return data.reshape((n, n), order="F")


def setup_axes(title):
    plt.title(title, fontsize=20)
    plt.xlabel("$x$", fontsize=16)
    plt.ylabel("$y$", fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, args.L)
    plt.ylim(0, args.L)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()


# ---------------------------------------------------------------- data
if args.field == "mag":
    u, v = read_field("u"), read_field("v")
    field = np.sqrt(u**2 + v**2)
else:
    field = read_field(args.field)

n = field.shape[0]
x = np.linspace(0.0, args.L, n)
y = np.linspace(0.0, args.L, n)
X, Y = np.meshgrid(x, y, indexing="ij")

plt.figure(figsize=(14, 12))

# ---------------------------------------------------------------- plots
if args.field == "mag":
    mesh = plt.pcolormesh(X, Y, field, shading="gouraud", cmap="viridis")
    cbar = plt.colorbar(mesh, fraction=0.046, pad=0.04)
    cbar.set_label("Velocity Magnitude $(U)$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    strm = plt.streamplot(
        x[::2], y[::2], u.T[::2, ::2], v.T[::2, ::2],
        color="white", linewidth=1, density=1.0,
        arrowsize=1, arrowstyle="->",
        broken_streamlines=False
    )

    strm.lines.set_alpha(0.5)
    strm.arrows.set_alpha(0.5)
    setup_axes(f"Velocity magnitude $(t = {t_str})$")
    out = "velocity_magnitude.png"

elif args.field == "p":
    mesh = plt.pcolormesh(X, Y, field, shading="gouraud", cmap="coolwarm")
    cbar = plt.colorbar(mesh, fraction=0.046, pad=0.04)
    cbar.set_label("Pressure $(p)$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    lines = plt.contour(X, Y, field, levels=20, colors="black", linewidths=0.5)
    plt.clabel(lines, inline=True, fontsize=10, fmt="%.2f")
    setup_axes(f"Pressure Field $(t = {t_str})$")
    out = "pressure_isolines.png"

else:
    title = {"u": "Horizontal velocity", "v": "Vertical velocity"}[args.field]
    vmax = np.abs(field).max() or 1.0
    mesh = plt.pcolormesh(X, Y, field, shading="gouraud", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    cbar = plt.colorbar(mesh, fraction=0.046, pad=0.04)
    cbar.set_label(f"${args.field}$", fontsize=16)
    cbar.set_ticks(np.linspace(-vmax, vmax, 7))
    cbar.ax.yaxis.set_major_formatter("{x:.2f}")
    cbar.ax.tick_params(labelsize=14)

    levels = np.linspace(-vmax, vmax, 15)
    lines = plt.contour(X, Y, field, levels=levels, colors="black", linewidths=0.5, alpha=0.7)
    plt.clabel(lines, inline=True, fontsize=9, fmt="%.2f")

    setup_axes(f"{title} $(t = {t_str})$")
    out = f"{args.field}_velocity.png"

# ---------------------------------------------------------------- output
os.makedirs(args.img, exist_ok=True)
path = os.path.join(args.img, out)
plt.savefig(path, dpi=100)
print(f"saved {path}")
if args.show:
    plt.show()
