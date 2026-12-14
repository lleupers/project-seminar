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
            A trailing numeric entry ID is removed when present.
    """
    clips = []
    for path in sorted(Path(data_dir).glob("*.pt")):
        if path.is_file():
            gloss, separator, entry_id = path.stem.rpartition("_")
            label = gloss if separator and entry_id.isdecimal() else path.stem
            clips.append((path, label.strip().upper()))
    return clips


class PoseDataset(IterableDataset):
    """Stream complete, nonoverlapping windows from saved pose tensors.

    Args:
        files (Iterable of str or Path): Pose files containing [frames, 88, 3]
            tensors. Use a sequence for shuffling or multiple loader workers.
        shuffle (bool): Shuffle file order while keeping each file's windows in order.
        with_source (bool): Include the file path and zero-based start frame.
    """

    def __init__(self, files, shuffle=False, with_source=False):
        self.files = files
        self.shuffle = shuffle
        self.with_source = with_source

    def __iter__(self):
        """Iterate over complete pose windows.

        Yields:
            torch.Tensor or tuple[torch.Tensor, str, int]: A float32 window
                shaped [WINDOW_SIZE, 88, 3]. If with_source is enabled, yield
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
            windows = iterate_sliding_window(poses, WINDOW_SIZE, stride=WINDOW_SIZE, padding=0)
            for index, (window, _) in enumerate(windows):
                window = window.float()
                yield (window, str(path), index * WINDOW_SIZE) if self.with_source else window
