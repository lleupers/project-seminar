# Sliding-Window Pose Datasets with `torch.utils.data.IterableDataset`

This README explains how to turn the `pose_generator` in `dataset.py` into a PyTorch
`IterableDataset` and feed it into a `DataLoader` for training.

---

## 1. What's in the zip

```
poses/
├── train/
│   ├── 00000.pt
│   ├── 00001.pt
│   └── ...
└── test/
    ├── 00000.pt
    └── ...
```

Every `.pt` file is a single `torch.Tensor` of shape **`[time_steps, 88, 3]`** — a
sequence of 3D poses, each made of 88 3D vectors (one per joint/keypoint).

`pose_generator` loads those files and yields **sliding windows** of shape
**`[window_size, 88, 3]`** instead of whole sequences.

---

## 2. Quick start

```python
import torch
from torch.utils.data import IterableDataset, DataLoader

from dataset import pose_generator


class PoseWindowDataset(IterableDataset):
    """Wraps the pose_generator as a PyTorch IterableDataset."""

    def __init__(self, dataset_path, window_size, stride, padding=0):
        super().__init__()
        self.dataset_path = dataset_path
        self.window_size = window_size
        self.stride = stride
        self.padding = padding

    def __iter__(self):
        return pose_generator(
            window_size=self.window_size,
            stride=self.stride,
            padding=self.padding,
            dataset_path=self.dataset_path,
        )


train_ds = PoseWindowDataset("./poses/train", window_size=64, stride=8, padding=2)

loader = DataLoader(train_ds, batch_size=32, num_workers=0)

for batch in loader:
    print(batch.shape)   # torch.Size([32, 64, 88, 3])
    break
```

> ⚠️ Keep `num_workers=0` until you read section 6 — with `num_workers > 0` you will
> silently get **duplicated samples** unless you shard the files.

---

## 3. `pose_generator` reference

```python
pose_generator(window_size, stride, padding=0, dataset_path="./poses/train")
```

| Argument       | Type  | Meaning |
|----------------|-------|---------|
| `window_size`  | `int` | Number of timesteps per yielded window (the **total** length, padding included). |
| `stride`       | `int` | Step between consecutive windows in *real* frames. `stride=1` ⇒ windows advance by 1 timestep (maximum overlap); `stride=window_size` ⇒ non-overlapping windows. |
| `padding`      | `int` | Frames repeated on **each side** of a window. The first real pose is repeated `padding` times at the start, the last real pose `padding` times at the end. |
| `dataset_path` | `str` | Folder containing `*.pt` files. Files are processed in **sorted** order, so iteration is reproducible. |

**Yields:** a `torch.Tensor` of shape `[window_size, 88, 3]`.

**Key detail — how `window_size` and `padding` interact:**

```
real_window = window_size - 2 * padding
```

Every yielded window is exactly `window_size` long:
`padding` repeated start frames + `real_window` real frames + `padding` repeated end frames.

So `window_size=64, padding=2` ⇒ 60 real frames per window. If you want *64 real
frames plus 2 padding frames on each side*, pass `window_size=68, padding=2`.

Number of windows per file:

```
n = (T - real_window) // stride + 1     if T >= real_window else 0
```

A file shorter than `real_window` yields **nothing** — make sure your `window_size`
is smaller than your shortest sequence.

---

## 4. Using it directly (no `DataLoader`)

If you just want to iterate windows for a quick sanity check:

```python
from dataset import pose_generator

for i, window in enumerate(pose_generator(window_size=64, stride=8, padding=0,
                                          dataset_path="./poses/train")):
    print(i, window.shape, window.dtype)
    if i == 2:
        break
```

---

## 5. `DataLoader` options

```python
loader = DataLoader(
    train_ds,
    batch_size=32,
    num_workers=0,        # see section 6
    drop_last=True,       # last batch may be < 32 otherwise
    pin_memory=True,      # if you train on GPU
)
```

Notes specific to `IterableDataset`:

* **`shuffle=True` is not supported** — `DataLoader` raises a `ValueError`. See
  section 7 for shuffling strategies.
* **There is no `len()`.** If you need "steps per epoch" for a scheduler, either
  count windows once (cheap loop, or compute from file lengths) or use
  `max_steps`-style training.
* Each yielded item goes through the default collate, giving batches of shape
  `[B, window_size, 88, 3]`.

---

## 6. Multiple workers (important)

`pose_generator` always iterates over **all** files in `dataset_path`. If you launch
`DataLoader(..., num_workers=4)`, each worker runs the generator from scratch and you
get **every window 4 times per epoch**.

To parallelise correctly, shard the files by worker:

```python
import glob
import torch
from torch.utils.data import IterableDataset, get_worker_info

from dataset import iterate_sliding_window


class ShardedPoseDataset(IterableDataset):
    def __init__(self, dataset_path, window_size, stride, padding=0, shuffle_files=False):
        super().__init__()
        self.dataset_path = dataset_path
        self.window_size = window_size
        self.stride = stride
        self.padding = padding
        self.shuffle_files = shuffle_files

    def __iter__(self):
        files = sorted(glob.glob(f"{self.dataset_path}/*.pt"))

        if self.shuffle_files:
            g = torch.Generator()
            worker = get_worker_info()
            g.manual_seed(worker.seed if worker is not None else 0)
            files = [files[i] for i in torch.randperm(len(files), generator=g).tolist()]

        worker = get_worker_info()
        if worker is not None:
            files = files[worker.id :: worker.num_workers]   # disjoint shards

        for path in files:
            ts = torch.load(path, map_location="cpu", weights_only=True)
            yield from iterate_sliding_window(
                ts, self.window_size, self.stride, self.padding
            )
```

Then:

```python
loader = DataLoader(
    ShardedPoseDataset("./poses/train", 64, 8, padding=2, shuffle_files=True),
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    prefetch_factor=4,
    drop_last=True,
)
```

This is the recommended setup for real training. (`pose_generator` itself stays
handy for single-process debugging and for tests.)

---

## 7. Shuffling & sampling

Because `IterableDataset` streams, there are three practical options:

1. **Shuffle file order per epoch** (`shuffle_files=True` above) — cheap, gives
   file-level randomness. Combined with `num_workers > 0` and per-worker seeds,
   each epoch sees a different order.
2. **Shuffle inside a buffer** — keep an internal `deque` of `k` windows, sample
   randomly from it each time you yield (`torch.utils.data.IterableDataset`
   buffered-shuffle pattern). More randomness, more memory.
3. **Pre-compute an index** — do a first pass that records `(file, start)` for every
   window, then build a `Dataset`/`Sampler`. Loses the streaming benefit but gives
   full shuffling and `len()`.

For most pose-training setups, option 1 is enough.

---

## 8. Gotchas checklist

| Symptom | Cause / fix |
|---|---|
| Windows are shorter/longer than expected | `window_size` is the **total** length including `padding`. Use `window_size = desired_real_frames + 2*padding`. |
| A whole file contributes 0 windows | File is shorter than `real_window = window_size - 2*padding`. Lower `window_size`/`padding` or drop short files. |
| Sample counts scale with `num_workers` | Each worker iterates all files. Shard by file (section 6). |
| `shuffle=True` raises | Not supported for `IterableDataset`. See section 7. |
| `TypeError` on `torch.load(..., weights_only=True)` | Old PyTorch. Upgrade, or drop `weights_only=True` (files are plain tensors from a trusted source). |
| Data lives in the same process and is slow | Move `.pt` loading into workers (`num_workers>0` + sharding), keep `pin_memory=True` for GPU training. |

---

## 9. Minimal end-to-end example

```python
import torch
from torch.utils.data import DataLoader

from dataset import pose_generator


class PoseWindowDataset(torch.utils.data.IterableDataset):
    def __init__(self, path, window_size, stride, padding=0):
        super().__init__()
        self.path, self.window_size, self.stride, self.padding = (
            path, window_size, stride, padding,
        )

    def __iter__(self):
        return pose_generator(self.window_size, self.stride, self.padding, self.path)


train_loader = DataLoader(
    PoseWindowDataset("./poses/train", window_size=64, stride=8, padding=2),
    batch_size=32, num_workers=0, drop_last=True,
)

model = torch.nn.Linear(88 * 3, 88 * 3)  # placeholder
optim = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    for batch in train_loader:                 # [B, 64, 88, 3]
        B, W, J, C = batch.shape
        x = batch.view(B, W, J * C)
        target = x
        loss = torch.nn.functional.mse_loss(model(x), target)
        optim.zero_grad()
        loss.backward()
        optim.step()
```

That's it — `pose_generator` gives you the streaming window logic, `IterableDataset`
gives you the `DataLoader` plumbing, and section 6 gives you correct multi-worker
behaviour.