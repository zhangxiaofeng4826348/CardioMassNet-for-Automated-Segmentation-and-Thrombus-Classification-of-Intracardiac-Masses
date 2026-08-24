import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from model import CardioMassNet


def load_model(weights, device):
    model = CardioMassNet().to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser(description="CardioMassNet single-image inference")
    p.add_argument("--image", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--mask-out", default="predicted_mask.npy")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = Image.open(args.image).convert("RGB")
    tensor = (pil_to_tensor(image).float() / 255.0).unsqueeze(0).to(device)
    model = load_model(args.weights, device)
    with torch.no_grad():
        seg, logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        pred = int(np.argmax(probs))
        mask = seg[0, 0].cpu().numpy()
    np.save(args.mask_out, mask)
    print({"predicted_class_index": pred, "class_probabilities": probs.tolist(), "mask_file": args.mask_out})


if __name__ == "__main__":
    main()
