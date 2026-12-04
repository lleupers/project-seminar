import glob
import torch
from torch.utils.data import Dataset


class HandDataset(Dataset):
    """Dataset for hand autoencoder.
    Takes a filepath to a folder of .pt files and returns them both as data and target for use in an autoencoder
    Args:
        Dataset (str): Path to folder of .pt-files
    """

    def __init__(
        self,
        dataset_path: str = "./poses/train",
    ):
        self.files = glob.glob(f"{dataset_path}/*.pt")

    def __len__(self) -> int:
        """Returns length of the dataset

        Returns:
            int: length of the dataset
        """
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.tensor, torch.tensor]:
        """Returns two tensors for training an autoencoder

        Args:
            idx (int): index of sample

        Returns:
            tuple[torch.tensor, torch.tensor]: two tensors
        """
        sample_path = self.files[idx]
        pose = torch.load(sample_path)
        return (pose, pose)
