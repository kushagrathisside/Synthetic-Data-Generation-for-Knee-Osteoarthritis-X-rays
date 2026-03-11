import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

from enhancements import (
    histogram_equalization,
    clahe_enhancement,
    gaussian_denoise,
    sharpen,
    unsharp_mask
)


VALID_EXT = [".png", ".jpg", ".jpeg", ".bmp"]


def apply_enhancement(img, method):

    if method == "hist_eq":
        return histogram_equalization(img)

    elif method == "clahe":
        return clahe_enhancement(img)

    elif method == "denoise":
        return gaussian_denoise(img)

    elif method == "sharpen":
        return sharpen(img)

    elif method == "unsharp":
        return unsharp_mask(img)

    return img


class KneeDataset(Dataset):

    def __init__(
        self,
        root_dir,
        enhancement="none",
        img_size=256
    ):

        self.root_dir = root_dir
        self.enhancement = enhancement
        self.img_size = img_size

        self.samples = []
        self.classes = []

        # collect class folders
        for name in sorted(os.listdir(root_dir)):

            path = os.path.join(root_dir, name)

            if os.path.isdir(path):

                self.classes.append(name)

        # map class → index
        self.class_to_idx = {
            cls: int(cls) for cls in self.classes
        }

        # collect samples
        for cls in self.classes:

            class_dir = os.path.join(root_dir, cls)

            label = self.class_to_idx[cls]

            for file in os.listdir(class_dir):

                if any(file.lower().endswith(ext) for ext in VALID_EXT):

                    img_path = os.path.join(class_dir, file)

                    self.samples.append((img_path, label))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {root_dir}"
            )

        print(f"Loaded dataset: {len(self.samples)} images")
        print(f"Classes: {self.classes}")

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx):

        img_path, label = self.samples[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise RuntimeError(f"Failed to load image: {img_path}")

        # resize
        img = cv2.resize(img, (self.img_size, self.img_size))

        # enhancement
        img = apply_enhancement(img, self.enhancement)

        # normalize [-1,1]
        img = img.astype(np.float32) / 127.5 - 1.0

        # convert to tensor
        img = torch.from_numpy(img).unsqueeze(0)

        label = torch.tensor(label).long()

        return img, label