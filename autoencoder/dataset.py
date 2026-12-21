from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from data_processing.dataset import iterate_sliding_window

FPS = 25
WINDOW_SIZE = 9 * FPS


def index_signdict_clips(data_dir):
    """Find SignDict pose tensors and derive glosses from their filenames.

    Args:
        data_dir (str or Path): Directory containing the SignDict pose tensors.

    Returns:
        list[tuple[Path, str]]: Sorted tensor paths paired with uppercase glosses.
            Filenames may end in one or two numeric IDs after the gloss.
    """
    clips = []
    for path in sorted(Path(data_dir).glob("*.pt")):
        if path.is_file():
            parts = path.stem.rsplit("_", 2) # example: "GLOSS_123_456" -> ["GLOSS", "123", "456"]
            while len(parts) > 1 and parts[-1].isdecimal():
                parts.pop() # remove numeric IDs from the end -> ["GLOSS"]
            clips.append((path, "_".join(parts).strip().upper()))
    return clips


class PoseDataset(IterableDataset):
    """Stream complete, nonoverlapping windows from saved pose tensors.

    Args:
        files (Iterable of str or Path): Pose files containing [frames, 88, 3]
            tensors. Use a sequence for shuffling or multiple loader workers.
        shuffle (bool): Shuffle file order while keeping each file's windows in order.
        with_source (bool): Include the file path and zero-based start frame.
        window_size (int, optional): Frames per window. Defaults to WINDOW_SIZE.
    """

    def __init__(self, files, shuffle=False, with_source=False, *, window_size=None):
        self.files = files
        self.shuffle = shuffle
        self.with_source = with_source
        self.window_size = WINDOW_SIZE if window_size is None else window_size
        if not isinstance(self.window_size, int) or self.window_size < 1:
            raise ValueError("window_size must be a positive integer.")

    def __iter__(self):
        """Iterate over complete pose windows.

        Yields:
            torch.Tensor or tuple[torch.Tensor, str, int]: A float32 window
                shaped [window_size, 88, 3]. If with_source is enabled, yield
                the window, source path, and zero-based start frame as a tuple.

        Raises:
            ValueError: If a file does not contain a tensor shaped [frames, 88, 3].
        """
        files = self.files
        worker = get_worker_info()
        if worker:
            # Give each worker a disjoint set of files to avoid duplicate windows.
            files = files[worker.id::worker.num_workers]
        if self.shuffle:
            files = [files[i] for i in torch.randperm(len(files)).tolist()]

        for path in files:
            poses = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(poses, torch.Tensor) or poses.shape[1:] != (88, 3):
                raise ValueError(f"{path}: expected a tensor shaped [T, 88, 3]")
            windows = iterate_sliding_window(poses, self.window_size, stride=self.window_size, padding=0)
            for index, (window, _) in enumerate(windows):
                window = window.float()
                yield (window, str(path), index * self.window_size) if self.with_source else window
