#!/usr/bin/env python3
"""
validate.py  --  Verify the cavity solver against Ghia, Ghia & Shin (1982)
==========================================================================

Compares the computed centerline velocity profiles against the benchmark
tabulated data from:

    U. Ghia, K. N. Ghia, C. T. Shin, "High-Re Solutions for Incompressible
    Flow Using the Navier-Stokes Equations and a Multigrid Method",
    Journal of Computational Physics 48, 387-411 (1982).

Reference values are for Re = 100:
  * u-velocity along the vertical centerline  x = 0.5  (vs y)
  * v-velocity along the horizontal centerline y = 0.5  (vs x)

Outputs:
    output/validation_Re100.png   overlay plot (computed vs Ghia)
    prints RMS / max error to stdout
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

# -------------------------------------------------- Ghia et al. (1982), Re=100
# u along vertical centerline (x = 0.5)
GHIA_Y = np.array([0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
                   0.4531, 0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609,
                   0.9688, 0.9766, 1.0000])
GHIA_U = np.array([0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150,
                   -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151,
                   0.68717, 0.73722, 0.78871, 0.84123, 1.00000])
# v along horizontal centerline (y = 0.5)
GHIA_X = np.array([0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266,
                   0.2344, 0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531,
                   0.9609, 0.9688, 1.0000])
GHIA_V = np.array([0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077,
                   0.17507, 0.17527, 0.05454, -0.24533, -0.22445, -0.16914,
                   -0.10313, -0.08864, -0.07391, -0.05906, 0.00000])


def main():
    d = np.load(os.path.join(OUT, "fields.npz"))
    u, v, N = d["u"], d["v"], int(d["N"])
    y = np.linspace(0, 1, N)
    x = np.linspace(0, 1, N)
    mid = N // 2  # exact center (N odd)

    u_vert = u[mid, :]    # u along x = 0.5 vs y
    v_horiz = v[:, mid]   # v along y = 0.5 vs x

    # interpolate the computed solution onto the Ghia sample locations
    u_at_ghia = np.interp(GHIA_Y, y, u_vert)
    v_at_ghia = np.interp(GHIA_X, x, v_horiz)

    u_rms = np.sqrt(np.mean((u_at_ghia - GHIA_U) ** 2))
    v_rms = np.sqrt(np.mean((v_at_ghia - GHIA_V) ** 2))
    u_max = np.max(np.abs(u_at_ghia - GHIA_U))
    v_max = np.max(np.abs(v_at_ghia - GHIA_V))

    print("Validation against Ghia, Ghia & Shin (1982), Re = 100")
    print("-" * 55)
    print(f"  u-profile (x=0.5):  RMS error = {u_rms:.4f}   max error = {u_max:.4f}")
    print(f"  v-profile (y=0.5):  RMS error = {v_rms:.4f}   max error = {v_max:.4f}")
    print(f"  psi_min (computed) = {float(d['psi_min']):.5f}   "
          f"Ghia primary-vortex psi = -0.10342")

    # ----------------------------------------------------------------- plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(u_vert, y, "-", lw=2, color="#1f77b4", label="This solver")
    ax[0].plot(GHIA_U, GHIA_Y, "o", ms=6, mfc="none", mec="#d62728",
               mew=1.6, label="Ghia et al. (1982)")
    ax[0].set_xlabel("u-velocity"); ax[0].set_ylabel("y")
    ax[0].set_title("u along vertical centerline (x = 0.5)")
    ax[0].grid(alpha=0.3); ax[0].legend()

    ax[1].plot(x, v_horiz, "-", lw=2, color="#1f77b4", label="This solver")
    ax[1].plot(GHIA_X, GHIA_V, "o", ms=6, mfc="none", mec="#d62728",
               mew=1.6, label="Ghia et al. (1982)")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("v-velocity")
    ax[1].set_title("v along horizontal centerline (y = 0.5)")
    ax[1].grid(alpha=0.3); ax[1].legend()

    fig.suptitle("Lid-driven cavity, Re = 100 — verification vs benchmark",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = os.path.join(OUT, "validation_Re100.png")
    fig.savefig(out_png, dpi=130)
    print("\nwrote", out_png)


if __name__ == "__main__":
    main()
