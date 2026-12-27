from pathlib import Path
import csv

import pandas as pd
import SimpleITK as sitk
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


SPLITS = {
    "train": "Training cohort",
    "dev": "Development validation cohort",
    "temporal": "Internal temporal test cohort",
    "external": "External test cohort",
}


def read_release_records(data_root, metadata_file, split):
    """Read one predefined cohort from the released metadata."""
    root = Path(data_root)

    metadata = Path(metadata_file)
    if not metadata.is_absolute():
        metadata = root / metadata

    requested = SPLITS.get(split, split)
    if requested not in SPLITS.values():
        raise ValueError(
            f"Unknown split: {split!r}. "
            f"Choose from {list(SPLITS)} or the exact cohort name."
        )

    with metadata.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"case_id", "split", "label"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Metadata must contain columns: {sorted(required)}"
            )

        rows = list(reader)

    seen = set()
    records = []

    for row in rows:
        case_id = row["case_id"].strip()
        cohort = row["split"].strip()
        label_text = row["label"].strip()

        valid_id = (
            case_id.startswith("CMTTE")
            and len(case_id) == 11
            and case_id[5:].isascii()
            and case_id[5:].isdigit()
        )
        if not valid_id:
            raise ValueError(f"Invalid case_id: {case_id!r}")

        if case_id in seen:
            raise ValueError(f"Duplicate case_id: {case_id}")
        seen.add(case_id)

        if cohort not in SPLITS.values():
            raise ValueError(
                f"Unknown cohort for {case_id}: {cohort!r}"
            )

        if label_text not in {"0", "1"}:
            raise ValueError(
                f"Invalid binary label for {case_id}: {label_text!r}"
            )

        if cohort != requested:
            continue

        image_path = root / "images" / case_id / "0.png"
        mask_path = root / "masks" / case_id / "0.nii"

        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask: {mask_path}")

        records.append(
            {
                "case_id": case_id,
                "image_path": image_path,
                "mask_path": mask_path,
                "label": int(label_text),
            }
        )

    if not records:
        raise ValueError(f"No cases found for cohort: {requested}")

    return sorted(records, key=lambda item: item["case_id"])


class CustomDataset(Dataset):
    """
    Paired image/mask dataset with two loading modes.

    Zenodo mode:
        CustomDataset(
            data_root="path/to/CardioMassTTE-1151",
            metadata_file="metadata_all.csv",
            split="train",
        )

    Legacy mode:
        CustomDataset(image_folder, mask_folder, label_file)

    Released label mapping:
        0 = non-thrombus
        1 = thrombus

    Clinical information, acquisition dates, views, and annotation audit
    fields are not used as model inputs.
    """

    def __init__(
        self,
        image_folder=None,
        mask_folder=None,
        label_file=None,
        *,
        data_root=None,
        metadata_file="metadata_all.csv",
        split=None,
    ):
        if data_root is not None:
            if any(
                value is not None
                for value in (image_folder, mask_folder, label_file)
            ):
                raise ValueError(
                    "Use Zenodo mode or legacy mode, not both."
                )

            if split is None:
                raise ValueError(
                    "Zenodo mode requires an explicit split."
                )

            self.records = read_release_records(
                data_root, metadata_file, split
            )

        else:
            if any(
                value is None
                for value in (image_folder, mask_folder, label_file)
            ):
                raise ValueError(
                    "Legacy mode requires image_folder, "
                    "mask_folder, and label_file."
                )

            label_data = pd.read_excel(label_file)

            if not {"Name", "Label"}.issubset(label_data.columns):
                raise ValueError(
                    "Legacy label file must contain Name and Label."
                )

            names = label_data["Name"].astype(str).str.strip()
            if names.duplicated().any():
                raise ValueError(
                    "Duplicate Name in the legacy label table."
                )

            labels = dict(zip(names, label_data["Label"]))
            self.records = []

            for image_path in sorted(
                Path(image_folder).glob("*.png")
            ):
                mask_path = (
                    Path(mask_folder) / f"{image_path.stem}.nii"
                )

                if image_path.stem not in labels:
                    raise KeyError(
                        f"Missing label for {image_path.name}"
                    )
                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Missing mask: {mask_path}"
                    )

                label_value = labels[image_path.stem]
                if label_value not in (0, 1):
                    raise ValueError(
                        f"Invalid binary label for {image_path.name}"
                    )

                self.records.append(
                    {
                        "case_id": image_path.stem,
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "label": int(label_value),
                    }
                )

            if not self.records:
                raise FileNotFoundError(
                    f"No PNG images found in {image_folder}"
                )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]

        with Image.open(record["image_path"]) as source:
            image = pil_to_tensor(
                source.convert("RGB")
            ).float() / 255.0

        mask_image = sitk.ReadImage(
            str(record["mask_path"]),
            sitk.sitkFloat32,
        )
        mask = torch.from_numpy(
            sitk.GetArrayFromImage(mask_image)
        ).float()

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        if mask.ndim != 3 or mask.shape[0] != 1:
            raise ValueError(
                f"Expected a single-slice mask for "
                f"{record['case_id']}; got {tuple(mask.shape)}"
            )

        if tuple(mask.shape[-2:]) != tuple(image.shape[-2:]):
            raise ValueError(
                f"Image/mask spatial mismatch for "
                f"{record['case_id']}: "
                f"image={tuple(image.shape)}, "
                f"mask={tuple(mask.shape)}"
            )

        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(
                f"Non-binary mask for {record['case_id']}"
            )

        label = torch.tensor(
            record["label"],
            dtype=torch.long,
        )

        return {
            "image": image,
            "mask": mask,
            "label": label,
            "filename": record["image_path"].relative_to(
                record["image_path"].parent.parent
            ).as_posix(),
            "case_id": record["case_id"],
        }
