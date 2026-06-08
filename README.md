# Lid-Driven Cavity Flow at Re = 100 — a Validated CFD Study

A small, end-to-end computational fluid dynamics project: a 2-D
incompressible Navier–Stokes solver written from scratch, run to steady
state, **verified against the standard benchmark of Ghia, Ghia & Shin
(1982)**, and post-processed in ParaView.

The point of the project is not the picture — it is that the simulation is
*correct*, and that correctness is demonstrated quantitatively against
published reference data.

## Objective

Compute the steady flow inside a square cavity whose top wall slides at a
constant speed, at Reynolds number Re = 100, and verify the solver by
reproducing the centerline velocity profiles tabulated in Ghia et al.
(1982) — the canonical verification case for incompressible flow codes.

## The physics

A square box of fluid is sealed on all four sides. The top wall (the "lid")
is dragged sideways at a constant speed; the other three walls are
stationary. Viscous drag from the lid sets the whole cavity churning, and at
Re = 100 the flow settles into a single large recirculating vortex with
weaker counter-rotating eddies tucked into the bottom corners. It is a
deceptively simple geometry that exercises every part of a Navier–Stokes
solver, which is exactly why it became the field's reference test.

## Method

The solver uses the **vorticity–streamfunction formulation** on a uniform
129 × 129 grid of the unit square — the same grid resolution Ghia et al.
used. Incompressibility is enforced exactly through the streamfunction, so
there is no pressure–velocity coupling to iterate.

    omega = -∇²psi                         (vorticity definition)
    u =  ∂psi/∂y ,  v = -∂psi/∂x           (velocity from streamfunction)
    ∂omega/∂t + u ∂omega/∂x + v ∂omega/∂y = (1/Re) ∇²omega   (transport)

Each pseudo-time step (i) solves the streamfunction Poisson equation
∇²psi = −omega with a **pre-factored sparse LU decomposition** (computed once
with SciPy and reused every step), (ii) sets the wall vorticity with **Thom's
formula**, (iii) forms the velocities by central differences, and (iv)
advances the interior vorticity with explicit Euler. The march continues
until the steady-state residual max|∂omega/∂t| falls below 1 × 10⁻⁶, which
took ~29,000 steps (about 27 s of wall time).

Boundary conditions: all walls no-slip and no-penetration (psi = 0 on the
boundary); the lid translates at u = 1. Pressure is recovered afterward from
a Neumann pressure-Poisson solve, for visualization only.

## Results and verification

The computed solution matches the Ghia benchmark essentially to plotting
accuracy:

| Quantity | This solver | Ghia et al. (1982) |
|---|---|---|
| u-profile along x = 0.5 | RMS error 0.0020, max 0.0043 | reference |
| v-profile along y = 0.5 | RMS error 0.0043, max 0.0084 | reference |
| Primary-vortex psi (minimum) | −0.1033 | −0.1034 |
| Primary-vortex center (x, y) | (0.617, 0.734) | (0.6172, 0.7344) |

`output/validation_Re100.png` overlays the computed centerline profiles on
the Ghia data points — every tabulated point sits on the computed curve.
`output/flow_preview.png` shows the vorticity field, streamlines, and
streamfunction contours (with the corner eddies visible).

**Finding:** a from-scratch vorticity–streamfunction solver on the benchmark
grid reproduces the Ghia et al. (1982) Re = 100 reference data to within an
RMS error of ~0.4% of the lid speed, and recovers the primary-vortex
strength and location to within the reference table's own precision. The
solver is verified.

## Project layout

```
cavity-cfd-project/
├── solver.py              # the Navier–Stokes solver (numpy + scipy)
├── validate.py            # compares output to Ghia et al. (1982)
├── visualize.py           # ParaView pipeline + screenshot export
├── preview.py             # quick matplotlib preview (no ParaView needed)
├── output/
│   ├── cavity_Re100.vtk   # field for ParaView (velocity, vorticity, psi, p, speed)
│   ├── centerlines.csv    # centerline velocity profiles
│   ├── fields.npz         # raw arrays
│   ├── validation_Re100.png
│   └── flow_preview.png
└── README.md
```

## How to run

```bash
# 1. run the simulation (needs numpy + scipy)   ~30 s
python3 solver.py

# 2. verify against the benchmark (needs matplotlib)
python3 validate.py

# 3a. visualize in ParaView, headless:
pvbatch visualize.py
#  3b. or in the GUI: File > Open > output/cavity_Re100.vtk, Apply,
#      colour by 'vorticity', then Filters > Common > Stream Tracer.
```

If `pvbatch` isn't on your PATH, call it by full path — on macOS it lives
inside the app bundle, e.g.
`/Applications/ParaView-*/Contents/bin/pvbatch visualize.py`.

## What to say about it (for an application)

> I wrote a 2-D incompressible Navier–Stokes solver (vorticity–streamfunction,
> sparse-LU Poisson) and verified it against the Ghia et al. (1982)
> lid-driven-cavity benchmark at Re = 100, matching the published centerline
> profiles to within 0.4% RMS and recovering the primary-vortex strength and
> location to the reference precision. Results are post-processed in ParaView.

## Limitations & natural next steps

This is a single steady case at a modest Reynolds number. Honest extensions
that would strengthen it: run Re = 400 and Re = 1000 (Ghia tabulates both,
so the verification continues to hold you accountable); perform a
grid-refinement study to show the error converging with mesh size; or move
to a transient case — **flow past a cylinder**, where you can measure the
vortex-shedding frequency (Strouhal number) and compare it to the
experimental correlation. Any of these is a good "part 2."

## Reference

U. Ghia, K. N. Ghia, and C. T. Shin, "High-Re Solutions for Incompressible
Flow Using the Navier–Stokes Equations and a Multigrid Method," *Journal of
Computational Physics* **48**, 387–411 (1982).
