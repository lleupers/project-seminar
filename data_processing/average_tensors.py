#!/usr/bin/env python3
"""Average all PyTorch tensors in a folder and save the result as a .pt file.

Tensors must share all dimensions except dim 0 (the "batch" dimension).
The script concatenates along dim 0 and takes the mean over it, producing a
single tensor of shape (D1, D2, ...). Memory-efficient: uses a running sum.
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Average all .pt tensors in a folder (mean over dim 0)."
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default="./dictionary_tensors/train",
        help="Folder containing .pt files",
    )
    parser.add_argument(
        "--output", type=Path, default="./mean_pose.pt", help="Output .pt file path"
    )
    args = parser.parse_args()

    files = sorted(args.folder.glob("*.pt"))
    if not files:
        raise SystemExit(f"No .pt files found in {args.folder}")

    total = None
    count = 0
    ref_tail = None

    for f in tqdm(files):
        tensor = torch.load(f, map_location="cpu")
        if not torch.is_tensor(tensor):
            raise TypeError(f"{f.name}: expected a Tensor, got {type(tensor).__name__}")

        if ref_tail is None:
            ref_tail = tensor.shape[1:]
        elif tensor.shape[1:] != ref_tail:
            raise ValueError(
                f"{f.name}: shape {tuple(tensor.shape)} incompatible with "
                f"expected (*, {tuple(ref_tail)})"
            )

        partial = tensor.sum(dim=0)
        total = partial if total is None else total + partial
        count += tensor.shape[0]

    averaged = total / count

    print(
        f"Averaged {len(files)} file(s) "
        f"({count} total items) -> shape {tuple(averaged.shape)}, "
        f"dtype {averaged.dtype}"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(averaged, args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
