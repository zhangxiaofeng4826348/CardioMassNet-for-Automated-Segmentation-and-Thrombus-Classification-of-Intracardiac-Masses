import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
        return 1.0 - (2.0 * intersection + smooth) / (union + smooth)


def dice_coefficient(predicted, target):
    smooth = 1e-5
    intersection = torch.sum(predicted * target)
    union = torch.sum(predicted) + torch.sum(target)
    return (2.0 * intersection + smooth) / (union + smooth)


def calculate_iou(predicted, target):
    smooth = 1e-5
    intersection = torch.sum(predicted * target)
    union = torch.sum(predicted) + torch.sum(target) - intersection
    return (intersection + smooth) / (union + smooth)


def train_net(train_image_folder, train_mask_folder, val_image_folder, val_mask_folder,
              label_file, output_dir="out", epochs=150, batch_size=12,
              alpha=0.1, lr=3.5e-4, weight_decay=1e-5):
    train_dataset = CustomDataset(train_image_folder, train_mask_folder, label_file)
    val_dataset = CustomDataset(val_image_folder, val_mask_folder, label_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = CardioMassNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion_seg = DiceLoss()
    criterion_cls = nn.CrossEntropyLoss()

    output_dir = Path(output_dir)
    result_dir = output_dir / "result"
    picture_dir = output_dir / "picture"
    checkpoint_dir = output_dir / "checkpoints"
    for d in (result_dir, picture_dir, checkpoint_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_val_state = None
    best_train_state = None
    history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc",
                                "train_dice", "val_dice", "train_iou", "val_iou", "lr"]}

    for epoch in range(epochs):
        model.train()
        train_loss = correct = total = dice_sum = iou_sum = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            masks = batch["mask"].to(device)
            seg_outputs, logits = model(images)
            optimizer.zero_grad()
            cls_loss = criterion_cls(logits, labels)
            seg_loss = criterion_seg(seg_outputs, masks)
            loss = alpha * cls_loss + (1 - alpha) * seg_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            dice_sum += dice_coefficient(seg_outputs, masks).item()
            iou_sum += calculate_iou(seg_outputs, masks).item()
            predicted = logits.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        n_train = len(train_loader)
        history["train_loss"].append(train_loss / n_train)
        history["train_acc"].append(correct / total)
        history["train_dice"].append(dice_sum / n_train)
        history["train_iou"].append(iou_sum / n_train)

        model.eval()
        val_loss = correct = total = dice_sum = iou_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                masks = batch["mask"].to(device)
                seg_outputs, logits = model(images)
                cls_loss = criterion_cls(logits, labels)
                seg_loss = criterion_seg(seg_outputs, masks)
                loss = alpha * cls_loss + (1 - alpha) * seg_loss
                val_loss += loss.item()
                dice_sum += dice_coefficient(seg_outputs, masks).item()
                iou_sum += calculate_iou(seg_outputs, masks).item()
                predicted = logits.argmax(dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        n_val = len(val_loader)
        history["val_loss"].append(val_loss / n_val)
        history["val_acc"].append(correct / total)
        history["val_dice"].append(dice_sum / n_val)
        history["val_iou"].append(iou_sum / n_val)

        if history["val_loss"][-1] < best_val_loss:
            best_val_loss = history["val_loss"][-1]
            best_val_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if history["train_loss"][-1] < best_train_loss:
            best_train_loss = history["train_loss"][-1]
            best_train_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.save(model.state_dict(), checkpoint_dir / f"epoch{epoch + 1}.pth")
        scheduler.step()
        history["lr"].append(scheduler.get_last_lr()[0])
        print(f"Epoch {epoch+1}/{epochs} | train loss {history['train_loss'][-1]:.4f} | "
              f"val loss {history['val_loss'][-1]:.4f} | train acc {history['train_acc'][-1]:.4f} | "
              f"val acc {history['val_acc'][-1]:.4f} | val Dice {history['val_dice'][-1]:.4f}")

    pd.DataFrame(history).to_excel(result_dir / "training_history.xlsx", index=False)
    torch.save(best_val_state, result_dir / "best_val_model.pth")
    torch.save(best_train_state, result_dir / "best_train_model.pth")

    for key, ylabel, filename in [
        ("lr", "Learning rate", "lr.png"),
        ("train_loss", "Loss", "loss.png"),
        ("train_dice", "Dice score", "dice_score.png"),
        ("train_iou", "IoU", "iou.png"),
        ("train_acc", "Accuracy", "accuracy.png"),
    ]:
        plt.figure()
        if key == "lr":
            plt.plot(history[key])
        else:
            val_key = key.replace("train_", "val_")
            plt.plot(history[key], label="Train")
            plt.plot(history[val_key], label="Validation")
            plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(picture_dir / filename, dpi=200)
        plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="Train CardioMassNet")
    p.add_argument("--train-images", required=True)
    p.add_argument("--train-masks", required=True)
    p.add_argument("--val-images", required=True)
    p.add_argument("--val-masks", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output-dir", default="out")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3.5e-4)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train_net(a.train_images, a.train_masks, a.val_images, a.val_masks, a.labels,
              a.output_dir, a.epochs, a.batch_size, a.alpha, a.lr)
