#!/usr/bin/env python3
"""
solver.py  --  Lid-driven cavity flow, 2D incompressible Navier-Stokes
======================================================================

Objective
---------
Solve the classic lid-driven cavity benchmark at Re = 100 and verify the
solver against the reference data of Ghia, Ghia & Shin (1982).

Method
------
Vorticity-streamfunction formulation on a uniform N x N grid of the unit
square. The flow is incompressible (div u = 0), enforced exactly by the
streamfunction.

    omega = -laplacian(psi)            (definition of vorticity)
    u =  d(psi)/dy ,   v = -d(psi)/dx  (velocity from streamfunction)

    d(omega)/dt + u d(omega)/dx + v d(omega)/dy = (1/Re) laplacian(omega)
                                                  (vorticity transport)

Time-marched in pseudo-time to steady state with explicit Euler. The
streamfunction Poisson equation laplacian(psi) = -omega is solved every
step with a pre-factored sparse LU (scipy), and wall vorticity is set with
Thom's formula. The moving lid (top wall) drives the flow at U = 1.

Boundary conditions
-------------------
All four walls are no-slip and no-penetration (psi = 0 on the boundary).
The top wall translates at u = U = 1; the other three are stationary.

Outputs (written to ./output/)
-------------------------------
    cavity_Re100.vtk    legacy VTK field for ParaView (u, omega, psi, p, speed)
    centerlines.csv     velocity along the geometric centerlines
    fields.npz          raw arrays for the validation script

Dependencies: numpy, scipy.
"""

import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------- parameters
RE = 100.0          # Reynolds number  (U * L / nu,  with U = L = 1)
N = 129             # grid points per side (matches Ghia's 129x129 grid)
U_LID = 1.0         # lid velocity
MAX_STEPS = 200000  # safety cap
TOL = 1e-6          # steady-state tolerance on max|d(omega)/dt|
REPORT_EVERY = 2000

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

h = 1.0 / (N - 1)
nu = 1.0 / RE

# explicit-stability time step: diffusion limit (1/Re) and convective limit
dt_diff = 0.25 * h * h * RE
dt_conv = h / U_LID
dt = 0.6 * min(dt_diff, dt_conv)

# ---------------------------------------------- sparse Poisson (Dirichlet)
# Interior grid is (N-2)x(N-2). Build 2D Laplacian with psi = 0 on walls.
m = N - 2
main = np.ones(m)
T = sp.diags([main[:-1], -2.0 * main, main[:-1]], [-1, 0, 1], format="csr")
I = sp.identity(m, format="csr")
# ordering: index = (i-1)*m + (j-1), i is x (outer), j is y (inner)
L2 = (sp.kron(T, I) + sp.kron(I, T)) / (h * h)
poisson = spla.splu(L2.tocsc())   # pre-factor once, reuse every step


def solve_streamfunction(omega):
    """Solve laplacian(psi) = -omega for the interior; psi = 0 on walls."""
    rhs = -omega[1:-1, 1:-1].reshape(-1)   # (i,j) flatten, i outer
    psi_int = poisson.solve(rhs)
    psi = np.zeros((N, N))
    psi[1:-1, 1:-1] = psi_int.reshape(m, m)
    return psi


# ---------------------------------------------------------------- main loop
def run():
    omega = np.zeros((N, N))
    psi = np.zeros((N, N))

    t0 = time.time()
    step = 0
    resid = 1.0
    while step < MAX_STEPS and resid > TOL:
        # 1) streamfunction from current vorticity
        psi = solve_streamfunction(omega)

        # 2) wall vorticity via Thom's formula (psi = 0 on every wall)
        omega[:, -1] = -2.0 * psi[:, -2] / h**2 - 2.0 * U_LID / h   # top (lid)
        omega[:, 0] = -2.0 * psi[:, 1] / h**2                       # bottom
        omega[0, :] = -2.0 * psi[1, :] / h**2                       # left
        omega[-1, :] = -2.0 * psi[-2, :] / h**2                     # right

        # 3) velocities (central differences) on the interior
        u = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)     # dpsi/dy
        v = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)    # -dpsi/dx

        # 4) vorticity transport, explicit Euler
        w = omega
        dwdx = (w[2:, 1:-1] - w[:-2, 1:-1]) / (2 * h)
        dwdy = (w[1:-1, 2:] - w[1:-1, :-2]) / (2 * h)
        lap = (w[2:, 1:-1] + w[:-2, 1:-1] + w[1:-1, 2:] + w[1:-1, :-2]
               - 4.0 * w[1:-1, 1:-1]) / (h * h)
        rhs = -u * dwdx - v * dwdy + nu * lap

        omega[1:-1, 1:-1] += dt * rhs

        resid = np.max(np.abs(rhs))
        step += 1
        if step % REPORT_EVERY == 0:
            print(f"step {step:7d}  t={step*dt:8.3f}  "
                  f"max|dw/dt|={resid:.3e}  ({time.time()-t0:5.1f}s)",
                  flush=True)

    # final consistent streamfunction
    psi = solve_streamfunction(omega)
    converged = resid <= TOL
    print(f"\nfinished: step={step}  resid={resid:.3e}  "
          f"converged={converged}  dt={dt:.2e}  walltime={time.time()-t0:.1f}s",
          flush=True)
    return psi, omega, converged


def compute_pressure(psi, omega):
    """Solve the pressure-Poisson eqn  lap(p) = 2(u_x v_y - u_y v_x),
    Neumann BCs, mean(p)=0.  One-off solve, used for visualization only."""
    u = np.zeros((N, N))
    v = np.zeros((N, N))
    u[:, -1] = U_LID
    u[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)
    v[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
    ux = np.gradient(u, h, axis=0)
    uy = np.gradient(u, h, axis=1)
    vx = np.gradient(v, h, axis=0)
    vy = np.gradient(v, h, axis=1)
    f = 2.0 * (ux * vy - uy * vx)

    # Neumann (zero-flux) Laplacian on the full grid, built with Kronecker
    # products. 1D operator has -1 on the end diagonals (one missing neighbour).
    main = -2.0 * np.ones(N)
    main[0] = main[-1] = -1.0
    off = np.ones(N - 1)
    Tn = sp.diags([off, main, off], [-1, 0, 1], format="csr")
    Ifull = sp.identity(N, format="csr")
    A = (sp.kron(Tn, Ifull) + sp.kron(Ifull, Tn)) / (h * h)  # ordering i*N+j
    b = f.reshape(-1).copy()
    # pin one node to remove the null space (Neumann -> p defined up to const)
    A = A.tolil()
    A.rows[0] = [0]; A.data[0] = [1.0]
    b[0] = 0.0
    p = spla.spsolve(A.tocsr(), b).reshape(N, N)
    p -= p.mean()
    return p, u, v


def write_vtk(path, u, v, omega, psi, p):
    speed = np.sqrt(u * u + v * v)

    def flat(a):  # x-fastest ordering for VTK (i is x, j is y)
        return a.T.ravel()   # transpose -> (j,i), ravel C-order -> i fastest

    n = N * N
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 3.0\n")
        fh.write("Lid-driven cavity Re=100 (vorticity-streamfunction)\n")
        fh.write("ASCII\nDATASET STRUCTURED_POINTS\n")
        fh.write(f"DIMENSIONS {N} {N} 1\n")
        fh.write("ORIGIN 0 0 0\n")
        fh.write(f"SPACING {h:.8f} {h:.8f} 1\n")
        fh.write(f"POINT_DATA {n}\n")
        for name, arr in (("vorticity", omega), ("streamfunction", psi),
                          ("pressure", p), ("speed", speed)):
            fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            np.savetxt(fh, flat(arr), fmt="%.6e")
        fh.write("VECTORS velocity float\n")
        vec = np.column_stack([flat(u), flat(v), np.zeros(n)])
        np.savetxt(fh, vec, fmt="%.6e")


def write_centerlines(psi, u, v):
    """Velocity along the geometric centerlines for Ghia comparison."""
    mid = N // 2  # x = 0.5 and y = 0.5 (N odd -> exact center)
    y = np.linspace(0, 1, N)
    x = np.linspace(0, 1, N)
    u_vert = u[mid, :]   # u along vertical line x=0.5, vs y
    v_horiz = v[:, mid]  # v along horizontal line y=0.5, vs x
    import csv
    with open(os.path.join(OUT, "centerlines.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["y", "u_at_x0.5"])
        for yy, uu in zip(y, u_vert):
            w.writerow([f"{yy:.5f}", f"{uu:.6f}"])
        w.writerow([])
        w.writerow(["x", "v_at_y0.5"])
        for xx, vv in zip(x, v_horiz):
            w.writerow([f"{xx:.5f}", f"{vv:.6f}"])


if __name__ == "__main__":
    print(f"Lid-driven cavity: Re={RE}, grid={N}x{N}, dt={dt:.2e}")
    psi, omega, converged = run()
    p, u, v = compute_pressure(psi, omega)
    # full-grid velocities for output (interior + lid BC)
    U = np.zeros((N, N)); V = np.zeros((N, N))
    U[:, -1] = U_LID
    U[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)
    V[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)

    write_vtk(os.path.join(OUT, "cavity_Re100.vtk"), U, V, omega, psi, p)
    write_centerlines(psi, U, V)
    np.savez(os.path.join(OUT, "fields.npz"),
             psi=psi, omega=omega, u=U, v=V, p=p, N=N, Re=RE, h=h,
             psi_min=float(psi.min()), converged=converged)
    print("psi_min (primary vortex strength):", psi.min())
    print("wrote VTK, centerlines.csv, fields.npz to", OUT)
