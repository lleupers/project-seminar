"""
displays sequences of poses as animations in matlib
AI-generated
"""

import argparse
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation
from dataset import pose_generator

DEFAULT_TENSOR_PATH = "poses/train/01April_2010_Thursday_heute_default-0.pt"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize a pose tensor (T, N, 3) in 3D."
    )
    parser.add_argument(
        "--tensor",
        "-t",
        type=str,
        default=DEFAULT_TENSOR_PATH,
        help="Path to the .pt tensor file",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ---- your data: shape (T, N, 3) ----
    # pose_gen = pose_generator(50)
    # data, word = next(pose_gen)
    data = torch.load(args.tensor)
    if type(data) is tuple:
        data = data[0]
    T, N, _ = data.shape
    data = data.detach().cpu().numpy()  # -> (T, N, 3) numpy

    # Split the 88 keypoints into body parts
    parts = {
        "Mouth": slice(0, 40),
        "Arms": slice(40, 48),
        "Left hand": slice(48, 69),  # nice
        "Right hand": slice(69, 90),
    }

    fig = plt.figure(figsize=(12, 10))

    axes = []
    scatters = []

    for i, (name, sl) in enumerate(parts.items()):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        sub = data[:, sl, :]  # (T, n_points, 3)

        # Fix axis limits from the whole sequence for this part
        mins = sub.min(axis=(0, 1))
        maxs = sub.max(axis=(0, 1))
        pad = 0.05 * (maxs - mins + 1e-9)
        ax.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
        ax.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
        ax.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(f"{name} [{sl.start}:{sl.stop}]")

        sc = ax.scatter(sub[0, :, 0], sub[0, :, 1], sub[0, :, 2], s=20)
        axes.append(ax)
        scatters.append(sc)

    def update(frame):
        for (name, sl), ax, sc in zip(parts.items(), axes, scatters):
            sub = data[frame, sl, :]
            sc._offsets3d = (sub[:, 0], sub[:, 1], sub[:, 2])
            ax.set_title(f"{name} [{sl.start}:{sl.stop}]  t = {frame}")
        return scatters

    ani = FuncAnimation(fig, update, frames=T, interval=40, blit=False)
    plt.tight_layout()
    plt.show()

    # Save:
    # ani.save("anim.gif", writer="pillow", fps=25)
    # ani.save("anim.mp4", writer="ffmpeg", fps=25)


if __name__ == "__main__":
    main()
