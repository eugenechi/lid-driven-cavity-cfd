import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load("output/fields.npz")
psi, omega, u, v = d["psi"], d["omega"], d["u"], d["v"]
N = int(d["N"]); x = np.linspace(0,1,N); y = np.linspace(0,1,N)
X, Y = np.meshgrid(x, y)              # for plotting (j,i)
# arrays are [i,j] (x,y); transpose to [j,i] for imshow/streamplot
U = u.T; V = v.T; W = omega.T; PSI = psi.T
fig, ax = plt.subplots(1,2, figsize=(12,5.6))
# left: vorticity + streamlines
im = ax[0].pcolormesh(X, Y, W, cmap="coolwarm", vmin=-5, vmax=5, shading="auto")
spd = np.sqrt(U**2+V**2)
ax[0].streamplot(x, y, U, V, color="k", density=1.6, linewidth=0.6, arrowsize=0.6)
ax[0].set_title("Vorticity + streamlines"); ax[0].set_aspect("equal")
ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
fig.colorbar(im, ax=ax[0], shrink=0.85, label="vorticity")
# right: streamfunction contours (shows primary vortex + corner eddies)
levels = np.concatenate([np.linspace(PSI.min(),0,12), np.linspace(1e-6,PSI.max() if PSI.max()>0 else 1e-5,6)])
cs = ax[1].contour(X, Y, PSI, levels=np.sort(np.unique(levels)), colors="navy", linewidths=0.7)
ax[1].contour(X, Y, PSI, levels=[-0.1,-0.07,-0.03,-1e-7], colors="navy", linewidths=0.7)
ax[1].set_title("Streamfunction contours"); ax[1].set_aspect("equal")
ax[1].set_xlabel("x"); ax[1].set_ylabel("y")
# mark primary vortex center
i0,j0 = np.unravel_index(np.argmin(psi), psi.shape)
ax[1].plot(x[i0], y[j0], "r*", ms=12)
ax[1].text(x[i0]+0.02, y[j0], f"primary vortex\n(psi_min={psi.min():.4f})", color="red", fontsize=8, va="center")
fig.suptitle("Lid-driven cavity, Re=100 — solver output", fontweight="bold")
fig.tight_layout()
fig.savefig("output/flow_preview.png", dpi=130)
print("psi_min", psi.min(), "at (x,y)=", round(x[i0],3), round(y[j0],3))
print("saved output/flow_preview.png")
