from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

file = "/Users/pavelfursov/Desktop/Supercomp/solution_800_p4_t8.csv"

data = np.genfromtxt(file, delimiter=",", names=True)

x = np.unique(data["x"])
y = np.unique(data["y"])
X, Y = np.meshgrid(x, y)

W = np.full(X.shape, np.nan)

ix = np.searchsorted(x, data["x"])
iy = np.searchsorted(y, data["y"])
W[iy, ix] = data["w"]

# Область определения задачи.
inside = X**2 + (np.abs(Y) - 2)**2 < 9
W[~inside] = np.nan

fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X, Y, W,
    cmap="coolwarm",
    rcount=min(len(y), 250),
    ccount=min(len(x), 250),
    linewidth=0,
    antialiased=True
)

# Плоскость для изображения области под графиком.
w_min = np.nanmin(W)
w_max = np.nanmax(W)
z_base = w_min - 0.15 * max(w_max - w_min, 1)

# Граница: x = ±sqrt(9 - (|y| - 2)^2), -5 <= y <= 5.
yb = np.linspace(-5, 5, 1001)
xb = np.sqrt(np.maximum(0, 9 - (np.abs(yb) - 2)**2))
zb = np.full_like(yb, z_base)

ax.plot(xb, yb, zb, color="red", linewidth=2,
        label="Граница области D")
ax.plot(-xb, yb, zb, color="red", linewidth=2)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("u(x, y)")
ax.set_title(
    "Численное решение\n"
    r"$D=\{(x,y): x^2+(|y|-2)^2<9\}$"
)

ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-5.5, 5.5)
ax.set_zlim(z_base, w_max + 0.05 * max(w_max - w_min, 1))
ax.set_box_aspect((7, 11, 7))
ax.view_init(elev=20, azim=-30)
ax.legend(loc="upper left")

fig.colorbar(surface, ax=ax, shrink=0.6, pad=0.1,
             label="Значение решения")

plt.savefig("/Users/pavelfursov/Desktop/Supercomp/solution_mpi_3d_h.png",
            dpi=600, bbox_inches="tight")
plt.show()