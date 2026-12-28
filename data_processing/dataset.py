import glob
import torch
import torch.nn.functional as F
import random


def resize_time_series(x: torch.Tensor, target_length: int) -> torch.Tensor:
    """Takes a tensor of shape [X, Y, Z] and interpolates it into [target_length, Y, Z]
    This function was AI-generated

    Args:
        x (torch.Tensor): 3D-Tensor
        target_length (int): Target length for resizing

    Returns:
        torch.Tensor: Resized tensor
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


def choose_window(
    time_series: torch.Tensor, words: list[str], window_size: int
) -> torch.Tensor:
    """generator that returns randomly chosen slices centered on a sign

    Args:
        time_series (torch.Tensor): Sequence of poses of [frames, pose, vectors]
        words (list[str]): list of words of which pose belongs to which sign
        window_size (int): size of the window to be returned

    Raises:
        ValueError: if the time series is shorter than the window size

    Returns:
        torch.Tensor: Tensor of size [window_size, number of vectors in pose, 3]
    """
    T = time_series.shape[0]
    i = random.randint(0, len(words) - 1)
    word = words[i]
    start = end = i
    while (start > 0) and (words[start] == word):
        start -= 1
    while (end < T) and (words[end] == word):
        end += 1

    if end - start != window_size:
        midpoint = end - start // 2
        start = max(midpoint - (window_size // 2), 0)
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
    """A windows of pose sequences signifying signs, along with words. Framerate can be sampled randomly. To be used with pytorch IterableDataset

    Args:
        window_size (int): Length of windows
        frame_low (int, optional): lowest possible framerate to be sampled. Defaults to 25.
        frame_high (int, optional): highest possible framerate to be sampled. Defaults to 25.
        dataset_path (str, optional): path to processed rwth dataset. Defaults to "./poses/train".
        training_samples (int, optional): Number of training samples in epoch. Defaults to 800000.
        num_repeats (int, optional): Number of times windows from the same video should be sampled. Defaults to 10.

    Yields:
        torch.Tensor: Sequence of poses of length window_size
    """

    files = glob.glob(f"{dataset_path}/*.pt")
    for _ in range(training_steps // num_repeats):
        pose_file = random.choice(files)
        time_series, words = torch.load(pose_file)
        for _ in range(num_repeats):
            if frame_low == frame_high:
                framerate = frame_low
            else:
                framerate = random.randint(frame_low, frame_high)

            new_window_size = int((window_size / framerate) * 25)
            window, word = choose_window(time_series, words, new_window_size)
            window = resize_time_series(window, window_size)
            yield window, word


# The three helpers below were removed in 36dc4e1 but are still imported by
# autoencoder/dataset.py and autoencoder/export.py. Restored unchanged.


def pad_sequence(time_series: torch.Tensor, window_size: int):
    """
    pad a sequence of poses

    Args:
        time_series (torch.Tensor): a sequence of poses
        window_size (int): final window size after padding
    """
    T = time_series.shape[0]
    pad_size1 = (window_size - T) // 2
    pad_size2 = window_size - pad_size1 - T

    pad1 = time_series[0].unsqueeze(0).repeat(pad_size1, 1, 1)
    pad2 = time_series[-1].unsqueeze(0).repeat(pad_size2, 1, 1)

    window = torch.cat([pad1, time_series, pad2])

    return window


def get_num_windows(time_series, window_size, stride, padding):
    real_window = window_size - 2 * padding
    T = time_series.shape[0]
    if real_window <= 0 or T < real_window:
        return 0
    return (T - real_window) // stride + 1


def iterate_sliding_window(time_series, window_size, stride, padding):
    real_window = window_size - 2 * padding
    T = time_series.shape[0]
    n = get_num_windows(time_series, window_size, stride, padding)
    for i in range(n):
        start = i * stride
        real = time_series[start : start + real_window]
        if padding > 0:
            left = real[0:1].repeat(padding, 1, 1)
            right = real[-1:].repeat(padding, 1, 1)
            window = torch.cat([left, real, right], dim=0)
        else:
            window = real
        yield (window.clone(), window.clone())
