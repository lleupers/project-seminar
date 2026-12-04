"""
displays poses in matlib
"""

import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---- your data: shape (T, N, 3) ----
data = torch.load("poses/train/000000.pt")
T, N, _ = data.shape
data = data.detach().cpu().numpy()  # -> (T, N, 3) numpy

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection="3d")

# Fix axis limits from the whole sequence so the view doesn't jump
mins = data.min(axis=(0, 1))
maxs = data.max(axis=(0, 1))
pad = 0.05 * (maxs - mins + 1e-9)
ax.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
ax.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
ax.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")

scatter = ax.scatter(data[0, :, 0], data[0, :, 1], data[0, :, 2], s=20)


def update(frame):
    scatter._offsets3d = (
        data[frame, :, 0],
        data[frame, :, 1],
        data[frame, :, 2],
    )
    ax.set_title(f"t = {frame}")
    return (scatter,)


ani = FuncAnimation(fig, update, frames=T, interval=40, blit=False)
plt.tight_layout()
plt.show()

# Save:
# ani.save("anim.gif", writer="pillow", fps=25)
# ani.save("anim.mp4", writer="ffmpeg", fps=25)
