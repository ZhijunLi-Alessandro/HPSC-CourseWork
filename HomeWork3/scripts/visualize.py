import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys

def load_solution(filename, nx, ny):
    """Read a raw binary file of float64 numbers and reshape to (nx, ny)."""
    data = np.fromfile(filename, dtype=np.float64)
    expected = nx * ny
    if data.size != expected:
        sys.exit(f"Error: expected {expected} values, got {data.size} in '{filename}'.")
    return data.reshape((nx, ny), order='C')

u_SOR = load_solution("data/solution_SOR.dat", 1024, 2048)
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(u_SOR, origin='lower', cmap="seismic",
                extent=(0, 2047, 0, 1023), aspect='equal')
cbar = plt.colorbar(im, ax=ax, label='u')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title(f'Solution on {2048} x {1024} grid (Red-Black SOR)')

X = np.arange(0, 2048)
Y = np.arange(0, 1024)
ax.contour(X, Y, u_SOR, levels=50, colors='white', linewidths=0.5)
plt.savefig("scripts/plot/SOR_result.png", dpi=150, bbox_inches='tight')
print(f"Figure saved to scripts/plot/SOR_result.png")

u_CG = load_solution("data/solution_CG.dat", 2048, 1024).transpose(1, 0)
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(u_CG, origin='lower', cmap="seismic",
                extent=(0, 2047, 0, 1023), aspect='equal')
cbar = plt.colorbar(im, ax=ax, label='u')
ax.set_xlabel('y')
ax.set_ylabel('x')
ax.set_title(f'Solution on {1024} x {2048} grid (CG)')

X = np.arange(0, 2048)
Y = np.arange(0, 1024)
ax.contour(X, Y, u_CG, levels=50, colors='white', linewidths=0.5)
plt.savefig("scripts/plot/CG_result.png", dpi=150, bbox_inches='tight')
print(f"Figure saved to scripts/plot/CG_result.png")