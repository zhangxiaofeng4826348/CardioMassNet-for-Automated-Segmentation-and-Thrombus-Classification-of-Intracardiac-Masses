# CardioMassNet

Source code for **CardioMassNet**, a multitask deep-learning framework for automated segmentation of intracardiac masses on transthoracic echocardiography and binary classification of thrombus versus non-thrombus.

## Repository scope

This repository contains model, training, inference, and reader-study interface code. **No clinical images, patient identifiers, clinical spreadsheets, or source study records are included in this code repository.** Publicly shared de-identified imaging data, if applicable, should be deposited separately in the data repository cited by the associated manuscript.

## Architecture

CardioMassNet uses a U-Net-style encoder-decoder with skip connections. Global max-pooled features from nine encoder/decoder depths are concatenated into a 1472-dimensional representation for binary classification, while the decoder simultaneously produces a lesion segmentation mask.

## Training configuration used in the manuscript

- Epochs: 150
- Batch size: 12
- Optimizer: AdamW
- Initial learning rate: 3.5e-4
- Weight decay: 1e-5
- Scheduler: cosine annealing
- Segmentation loss: Dice loss
- Classification loss: cross-entropy loss
- Multitask weighting: `0.1 * classification_loss + 0.9 * segmentation_loss`

## Installation

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

For exact CUDA/PyTorch builds, install the appropriate PyTorch package for your system before installing the remaining requirements.

## Expected data structure

Training data are **not distributed in this repository**. The loader expects paired PNG images and NIfTI masks with the same filename stem:

```text
data/
├── train_images/
│   ├── case001.png
│   └── ...
├── train_masks/
│   ├── case001.nii
│   └── ...
├── val_images/
├── val_masks/
└── labels.xlsx
```

`labels.xlsx` must contain:

| Name | Label |
|---|---:|
| case001 | 0 or 1 |

**Important:** the numerical class mapping must match the source label table used for the study. Verify the mapping before training or inference; it is intentionally not inferred from filenames or image content.

## Training

```bash
python train.py \
  --train-images data/train_images \
  --train-masks data/train_masks \
  --val-images data/val_images \
  --val-masks data/val_masks \
  --labels data/labels.xlsx \
  --output-dir out
```

The default command uses the manuscript training hyperparameters listed above. Validation loading is deterministic with `shuffle=False`.

## Inference

```bash
python inference.py \
  --image path/to/image.png \
  --weights weights/best_val_model_final.pth \
  --mask-out predicted_mask.npy
```

The script reports the predicted **class index** and class probabilities and saves the segmentation probability mask. Interpret the class index only after confirming the label mapping used by the corresponding checkpoint.

## Reader-study interface

`window/main.py` contains the graphical interface used to collect reader responses. It expects a local `image/` folder next to the script. Clinical images are not included here.

## Checkpoints

The `weights/` directory contains the two checkpoint files supplied with the original code package. **Before public release, the authors should confirm that the checkpoint intended for citation is the exact checkpoint associated with the reported manuscript results and document its role/version.**

## Data availability

Do not place clinical source data in this GitHub repository. The manuscript should cite the dedicated data repository for any publicly released, de-identified external-cohort images and separately describe access restrictions for non-public clinical data.

## Citation

Please cite the associated CardioMassNet manuscript once bibliographic details are available.

## License

No software license has been assigned in this prepared package. The authors should select an appropriate open-source license before public release.
