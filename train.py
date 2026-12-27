import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CustomDataset
from model import CardioMassNet


class DiceLoss(nn.Module):
    def forward(self, predicted, target):
        smooth = 1e-5
        intersection = torch.sum(predicted * target)
        union = torch.sum(predicted) + torch.sum(target)
        return 1.0 - (
            (2.0 * intersection + smooth) / (union + smooth)
        )


def dice_coefficient(predicted, target):
    smooth = 1e-5
    intersection = torch.sum(predicted * target)
    union = torch.sum(predicted) + torch.sum(target)
    return (2.0 * intersection + smooth) / (union + smooth)


def calculate_iou(predicted, target):
    smooth = 1e-5
    intersection = torch.sum(predicted * target)
    union = (
        torch.sum(predicted)
        + torch.sum(target)
        - intersection
    )
    return (intersection + smooth) / (union + smooth)


def train_net(
    train_image_folder=None,
    train_mask_folder=None,
    val_image_folder=None,
    val_mask_folder=None,
    label_file=None,
    output_dir="out",
    epochs=150,
    batch_size=12,
    alpha=0.2,
    lr=3.5e-4,
    weight_decay=1e-5,
    data_root=None,
    metadata_file="metadata_all.csv",
):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if data_root is not None:
        # Only these two cohorts are loaded during training.
        train_dataset = CustomDataset(
            data_root=data_root,
            metadata_file=metadata_file,
            split="train",
        )
        val_dataset = CustomDataset(
            data_root=data_root,
            metadata_file=metadata_file,
            split="dev",
        )
    else:
        # Backward compatibility with flat PNG/NIfTI folders
        # and an Excel label table.
        train_dataset = CustomDataset(
            train_image_folder,
            train_mask_folder,
            label_file,
        )
        val_dataset = CustomDataset(
            val_image_folder,
            val_mask_folder,
            label_file,
        )

    train_ids = {
        record["case_id"] for record in train_dataset.records
    }
    val_ids = {
        record["case_id"] for record in val_dataset.records
    }
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(
            "Training/validation case overlap: "
            + ", ".join(sorted(overlap)[:10])
        )

    print(f"Training cases: {len(train_dataset)}")
    print(
        "Development validation cases: "
        f"{len(val_dataset)}"
    )
    print(
        f"Loss = {alpha} * classification_loss "
        f"+ {1 - alpha} * segmentation_loss"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = CardioMassNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    criterion_seg = DiceLoss()
    criterion_cls = nn.CrossEntropyLoss()

    output_dir = Path(output_dir)
    result_dir = output_dir / "result"
    picture_dir = output_dir / "picture"
    checkpoint_dir = output_dir / "checkpoints"

    for directory in (
        result_dir,
        picture_dir,
        checkpoint_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_val_epoch = None

    history = {
        key: []
        for key in [
            "train_loss",
            "val_loss",
            "train_acc",
            "val_acc",
            "train_dice",
            "val_dice",
            "train_iou",
            "val_iou",
            "lr",
        ]
    }

    for epoch in range(epochs):
        model.train()

        train_loss = 0.0
        correct = 0
        total = 0
        dice_sum = 0.0
        iou_sum = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            seg_outputs, logits = model(images)

            cls_loss = criterion_cls(logits, labels)
            seg_loss = criterion_seg(seg_outputs, masks)
            loss = (
                alpha * cls_loss
                + (1.0 - alpha) * seg_loss
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            dice_sum += dice_coefficient(
                seg_outputs.detach(), masks
            ).item()
            iou_sum += calculate_iou(
                seg_outputs.detach(), masks
            ).item()

            predicted = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (
                predicted == labels
            ).sum().item()

        n_train = len(train_loader)
        history["train_loss"].append(
            train_loss / n_train
        )
        history["train_acc"].append(correct / total)
        history["train_dice"].append(
            dice_sum / n_train
        )
        history["train_iou"].append(
            iou_sum / n_train
        )

        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0
        dice_sum = 0.0
        iou_sum = 0.0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                masks = batch["mask"].to(device)

                seg_outputs, logits = model(images)

                cls_loss = criterion_cls(logits, labels)
                seg_loss = criterion_seg(
                    seg_outputs, masks
                )
                loss = (
                    alpha * cls_loss
                    + (1.0 - alpha) * seg_loss
                )

                val_loss += loss.item()
                dice_sum += dice_coefficient(
                    seg_outputs, masks
                ).item()
                iou_sum += calculate_iou(
                    seg_outputs, masks
                ).item()

                predicted = logits.argmax(dim=1)
                total += labels.size(0)
                correct += (
                    predicted == labels
                ).sum().item()

        n_val = len(val_loader)
        history["val_loss"].append(
            val_loss / n_val
        )
        history["val_acc"].append(correct / total)
        history["val_dice"].append(
            dice_sum / n_val
        )
        history["val_iou"].append(iou_sum / n_val)

        # Select the final checkpoint using development
        # validation loss only.
        if history["val_loss"][-1] < best_val_loss:
            best_val_loss = history["val_loss"][-1]
            best_val_epoch = epoch + 1

            state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                state,
                result_dir / "best_val_model.pth",
            )

        # This is a training diagnostic checkpoint,
        # not the checkpoint selected for final evaluation.
        if history["train_loss"][-1] < best_train_loss:
            best_train_loss = history["train_loss"][-1]

            state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                state,
                result_dir / "best_train_model.pth",
            )

        torch.save(
            model.state_dict(),
            checkpoint_dir / f"epoch{epoch + 1}.pth",
        )

        scheduler.step()
        history["lr"].append(
            scheduler.get_last_lr()[0]
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train loss "
            f"{history['train_loss'][-1]:.4f} | "
            f"dev loss "
            f"{history['val_loss'][-1]:.4f} | "
            f"train acc "
            f"{history['train_acc'][-1]:.4f} | "
            f"dev acc "
            f"{history['val_acc'][-1]:.4f} | "
            f"dev soft Dice "
            f"{history['val_dice'][-1]:.4f}"
        )

    pd.DataFrame(history).to_excel(
        result_dir / "training_history.xlsx",
        index=False,
    )

    for key, ylabel, filename in [
        ("lr", "Learning rate", "lr.png"),
        ("train_loss", "Loss", "loss.png"),
        ("train_dice", "Soft Dice", "dice_score.png"),
        ("train_iou", "Soft IoU", "iou.png"),
        ("train_acc", "Accuracy", "accuracy.png"),
    ]:
        plt.figure()

        if key == "lr":
            plt.plot(history[key])
        else:
            val_key = key.replace("train_", "val_")
            plt.plot(
                history[key],
                label="Training",
            )
            plt.plot(
                history[val_key],
                label="Development validation",
            )
            plt.legend()

        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(
            picture_dir / filename,
            dpi=200,
        )
        plt.close()

    print(
        f"Selected epoch: {best_val_epoch}; "
        f"development validation loss: "
        f"{best_val_loss:.6f}"
    )
    print(
        "Checkpoint for final evaluation: "
        f"{result_dir / 'best_val_model.pth'}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train CardioMassNet using the training cohort "
            "and select checkpoints using development validation."
        )
    )

    # Final Zenodo release mode.
    parser.add_argument(
        "--data-root",
        help=(
            "Extracted dataset root containing images/, "
            "masks/, and metadata_all.csv"
        ),
    )
    parser.add_argument(
        "--metadata",
        default="metadata_all.csv",
        help=(
            "CSV path relative to --data-root, "
            "or an absolute CSV path"
        ),
    )

    # Legacy loading mode.
    parser.add_argument("--train-images")
    parser.add_argument("--train-masks")
    parser.add_argument("--val-images")
    parser.add_argument("--val-masks")
    parser.add_argument("--labels")

    parser.add_argument(
        "--output-dir", default="out"
    )
    parser.add_argument(
        "--epochs", type=int, default=150
    )
    parser.add_argument(
        "--batch-size", type=int, default=12
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="Classification-loss weight",
    )
    parser.add_argument(
        "--lr", type=float, default=3.5e-4
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
    )

    args = parser.parse_args()

    legacy = [
        args.train_images,
        args.train_masks,
        args.val_images,
        args.val_masks,
        args.labels,
    ]

    if args.data_root:
        if any(value is not None for value in legacy):
            parser.error(
                "Do not mix --data-root with legacy "
                "folder/label arguments."
            )
    elif not all(value is not None for value in legacy):
        parser.error(
            "Provide --data-root, or all five legacy "
            "folder/label arguments."
        )

    if args.epochs < 1 or args.batch_size < 1:
        parser.error(
            "--epochs and --batch-size must be positive."
        )
    if not 0.0 <= args.alpha <= 1.0:
        parser.error(
            "--alpha must be between 0 and 1."
        )

    return args


if __name__ == "__main__":
    args = parse_args()

    train_net(
        train_image_folder=args.train_images,
        train_mask_folder=args.train_masks,
        val_image_folder=args.val_images,
        val_mask_folder=args.val_masks,
        label_file=args.labels,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        alpha=args.alpha,
        lr=args.lr,
        weight_decay=args.weight_decay,
        data_root=args.data_root,
        metadata_file=args.metadata,
    )
