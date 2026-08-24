from pathlib import Path

import pandas as pd
import SimpleITK as sitk
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


class CustomDataset(Dataset):
    """Paired echocardiographic image/mask dataset used by CardioMassNet.

    Expected labels file columns: ``Name`` and ``Label``. ``Name`` is the image
    stem (for example, ``case001`` for ``case001.png``). ``Label`` is an integer
    class index. Set the label mapping to match the study's source label table.
    """

    def __init__(self, image_folder, mask_folder, label_file):
        self.image_folder = Path(image_folder)
        self.mask_folder = Path(mask_folder)

        label_data = pd.read_excel(label_file)
        required = {"Name", "Label"}
        if not required.issubset(label_data.columns):
            raise ValueError(f"Label file must contain columns: {sorted(required)}")

        self.labels = {
            str(row["Name"]).strip(): int(row["Label"])
            for _, row in label_data.iterrows()
        }
        self.image_files = sorted(self.image_folder.glob("*.png"))
        if not self.image_files:
            raise FileNotFoundError(f"No PNG images found in {self.image_folder}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        mask_path = self.mask_folder / f"{image_path.stem}.nii"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask: {mask_path}")
        if image_path.stem not in self.labels:
            raise KeyError(f"Missing label for image: {image_path.name}")

        image = Image.open(image_path).convert("RGB")
        image = pil_to_tensor(image).float() / 255.0

        mask_img = sitk.ReadImage(str(mask_path), sitk.sitkFloat32)
        mask = torch.from_numpy(sitk.GetArrayFromImage(mask_img)).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        elif mask.ndim == 3 and mask.shape[0] != 1:
            raise ValueError(
                f"Expected a single-slice/single-channel mask for {mask_path.name}; "
                f"got shape {tuple(mask.shape)}"
            )

        if tuple(mask.shape[-2:]) != tuple(image.shape[-2:]):
            raise ValueError(
                f"Image/mask spatial mismatch for {image_path.name}: "
                f"image={tuple(image.shape)}, mask={tuple(mask.shape)}"
            )

        label = torch.tensor(self.labels[image_path.stem], dtype=torch.long)
        return {"image": image, "label": label, "mask": mask, "filename": image_path.name}
