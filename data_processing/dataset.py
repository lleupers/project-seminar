import glob
import torch
import torch.nn.functional as F
import random

from random import randint


def resize_time_series(x, target_length):
    """
    x: [T, F1, F2]
    returns: [target_length, F1, F2]
    """
    T, F1, F2 = x.shape

    # 1) Move time to the last dim, flatten F1*F2 into a single "channel" axis
    x_t = x.permute(1, 2, 0).contiguous()  # [F1, F2, T]
    x_flat = x_t.reshape(1, F1 * F2, T)  # [1, F1*F2, T]  <- L = T

    # 2) Interpolate only the length (time) dimension
    x_res = F.interpolate(
        x_flat,
        size=target_length,
        mode="linear",
        align_corners=False,
    )  # [1, F1*F2, target_length]

    # 3) Unflatten and move time back to dim 0
    x_out = x_res.reshape(F1, F2, target_length).permute(2, 0, 1).contiguous()
    return x_out  # [target_length, F1, F2]


def get_num_windows(time_series, window_size, stride):
    if window_size < 1 or stride < 1:
        raise ValueError("window size and stride can't be zero")
    T = time_series.shape[0]
    if window_size <= 0 or T < window_size:
        return 0
    return (T - window_size) // stride


def iterate_sliding_window(time_series, window_size, stride):
    n = get_num_windows(time_series, window_size, stride)
    for i in range(n):
        start = i * stride
        window = time_series[start : start + window_size]
        yield window.clone()


def choose_window(time_series, words, window_size):
    T = time_series.shape[0]
    i = random.randint(len(words))
    word = words[i]
    start = end = i
    while (words[start] == word) and (start > 0):
        start -= 1
    while (words[end] == word) and (end < T):
        end += 1

    if end - start != window_size:
        midpoint = end - start // 2
        start = min(midpoint - (window_size // 2), 0)
        end = start + window_size
    if end >= T:
        raise ValueError("Time series too short!")
    return time_series[start:end], word


def pose_generator(
    window_size: int,
    frame_low: int = 25,
    frame_high: int = 25,
    dataset_path: str = "./poses/train",
    training_steps: int = 800000,
    num_repeats: int = 10,
):
    """A generator yielding poses

    Args:
        window_size (int): Number of timesteps the window encompasses
        padding (int, optional): How often the first and last frame are repeated. Defaults to 0.
        frame_low (int, optional): Lowest possible framerate. Framerate is picked from a uniform random distribution. Defaults to 25.
        frame_high (int, optional): Highest possible framerate. Framerate is picked from a uniform random distribution. Defaults to 25.
        dataset_path (str, optional): Path to Dataset. Defaults to "./poses/train".

    Yields:
        torch.Tensor: Tensor of poses shaped [window_size, 88, 3]
    """
    files = glob.glob(f"{dataset_path}/*.pt")
    for _ in range(training_steps // num_repeats):
        pose_file = random.choice(files)
        time_series, words = torch.load(pose_file)
        for _ in range(num_repeats):
            if frame_low == frame_high:
                framerate = frame_low
            else:
                framerate = randint(frame_low, frame_high)

            new_window_size = int((window_size / framerate) * 25)
            window, word = choose_window(time_series, words, new_window_size)
            window = resize_time_series(window, window_size)
            yield window, word
