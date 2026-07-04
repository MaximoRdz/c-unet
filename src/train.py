"""Custom dataset."""
import sys
import os

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

import albumentations as A


class SegmentationDataset(Dataset):
    def __init__(self, images_dir: Path, masks_dir: Path, transforms: A.core.composition.Compose):
        self.images = list(images_dir.glob("*.jpg|*.png"))
        self.masks  = list(masks_dir.glob("*.jpg|*.png"))
        
        assert len(self.images) == len(self.masks)

        self.transforms = transforms

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        transformed = self.transforms(image=self.images[idx], mask=self.masks[idx])
        return transformed["image"], transformed["mask"]




if __name__ == "__main__":
    dataset_path = Path(r"C:\datasets\brisc2025")
    segmentation_task = dataset_path / "segmentation_task" / "train"

    images_path = segmentation_task / "images"
    masks_path = segmentation_task / "masks"

    sample_path = list(images_path.iterdir())[0]
    sample_image = np.array(Image.open(sample_path).convert("L"))
    
    dpi = 100
    image_ratio = 1200 / dpi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(image_ratio, image_ratio/2), dpi=dpi)
    ax1.imshow(sample_image)
    ax1.set_title(f"Image size: {sample_image.shape}\n(dtype {sample_image.dtype} min {sample_image.min():.2f} max {sample_image.max():.2f})")
 
    ax2.hist(sample_image.ravel(), bins=256)
    ax2.set_title(f"Image hist")
    plt.tight_layout()
    plt.show()

    """
    nnunet approach for preprocessing:
        - cropping to nonzero values
        - resampling to median voxel space
        - normalization

    nnunet approach for data augmentation:
        to be continue...
    """

    transforms = A.Compose(
                [
                    load
                    resize

                    A.ToTensorV2(),
                ]
            )
