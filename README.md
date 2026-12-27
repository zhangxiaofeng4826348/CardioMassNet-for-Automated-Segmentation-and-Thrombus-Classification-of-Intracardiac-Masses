# CardioMassNet

Source code for **CardioMassNet**, a multitask deep-learning framework for intracardiac mass segmentation and thrombus/non-thrombus classification using echocardiographic images.

## Repository scope

This repository contains the CardioMassNet model, training and single-image inference scripts, and an auxiliary reader-study interface.

The complete CardioMassTTE-1151 dataset, including reference masks and case-level metadata, is distributed separately through Zenodo. The auxiliary reader-study interface is separate from the dataset benchmark training and inference workflow.

This repository does not currently include MTANet or Mask R-CNN implementations, a complete cohort-level evaluation script, or pretrained checkpoints.

## Architecture

CardioMassNet uses a U-Net-style encoder–decoder with skip connections and separate segmentation and classification heads.

The classification head applies global max pooling to feature maps from four encoder stages, the bottleneck, and four decoder stages. The pooled vectors are concatenated into a 1,472-dimensional representation, followed by dropout with a rate of 0.3, a 512-unit fully connected layer with LeakyReLU activation, and a final fully connected layer producing two class logits.

The segmentation head applies a 1 × 1 convolution followed by sigmoid activation to the final decoder feature map.

Neither the predicted segmentation mask nor the reference mask is supplied as an input to the classification head.

## Installation

Create and activate a Python environment:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Use a PyTorch installation compatible with your operating system and, where applicable, your CUDA environment.

## Dataset and directory structure

Download and extract CardioMassTTE-1151 from the Zenodo repository cited in the associated manuscript.

The extracted dataset root should contain:

```text
CardioMassTTE-1151/
├── images/
│   ├── CMTTE000001/
│   │   └── 0.png
│   └── ...
├── masks/
│   ├── CMTTE000001/
│   │   └── 0.nii
│   └── ...
├── metadata_all.csv
├── cohort_split.csv
├── data_dictionary.csv
├── README.md
└── checksums.sha256
```

The data root is the extracted directory containing `images/`, `masks/`, and `metadata_all.csv`, not the ZIP file itself.

### Metadata and labels

The loader uses three fields from `metadata_all.csv`:

| Field | Purpose |
|---|---|
| `case_id` | Links each image to its reference mask and label |
| `split` | Specifies the predefined cohort |
| `label` | Supplies the binary classification target |

Label mapping:

- `0`: non-thrombus
- `1`: thrombus

Clinical information, acquisition dates, imaging views, diagnostic reference methods, and image annotation audit findings are not used as model inputs.

The loader checks for duplicate case identifiers, invalid cohort names, invalid binary labels, missing image–mask pairs, image–mask dimension mismatches, and non-binary masks.

### Input handling

The released images are 512 × 512-pixel PNGs containing identical greyscale values in all three RGB channels.

The loader reads each image as RGB and divides the 8-bit pixel values by 255 to produce floating-point inputs in [0, 1]. It reads the paired binary NIfTI mask without resizing or changing its geometry.

The loader does not repeat the cropping, resizing, greyscale conversion, or min–max normalization performed during dataset preparation.

## Cohort assignments and model selection

| Cohort | Exact `split` value | Patients | Role |
|---|---|---:|---|
| Training | `Training cohort` | 727 | Model fitting |
| Development validation | `Development validation cohort` | 172 | Checkpoint selection |
| Internal temporal test | `Internal temporal test cohort` | 185 | Final evaluation |
| External test | `External test cohort` | 67 | Final evaluation |

In metadata-based loading mode, `train.py` loads only the training and development validation cohorts.

The checkpoint with the lowest development validation loss is selected for final evaluation. The internal temporal test and external test cohorts are not loaded by this training command.

Development validation performance should be interpreted as a development result because this cohort is used for checkpoint selection.

## Training configuration

Default training settings:

- Epochs: 150
- Batch size: 12
- Optimizer: AdamW
- Initial learning rate: 3.5e-4
- Weight decay: 1e-5
- Scheduler: cosine annealing
- Segmentation loss: Dice loss
- Classification loss: cross-entropy loss
- Joint loss: `0.2 * classification_loss + 0.8 * segmentation_loss`

The `--alpha` argument controls the classification-loss weight:

```text
loss = alpha * classification_loss
       + (1 - alpha) * segmentation_loss
```

## Training

Run the following command from the code directory:

```powershell
python train.py --data-root "D:\ICMSNET\CardioMassTTE-1151\CardioMassTTE-1151" --alpha 0.2 --output-dir out
```

Replace `--data-root` with the path to your extracted dataset.

By default, the loader reads `metadata_all.csv` inside that directory. To specify another metadata file:

```powershell
python train.py --data-root "PATH_TO_EXTRACTED_DATA" --metadata "metadata_all.csv" --alpha 0.2 --output-dir out
```

The metadata argument accepts a path relative to the data root or an absolute path.

Validation loading uses `shuffle=False`. Training loading uses `shuffle=True`.

### Training outputs

```text
out/
├── checkpoints/
│   ├── epoch1.pth
│   └── ...
├── result/
│   ├── best_val_model.pth
│   ├── best_train_model.pth
│   └── training_history.xlsx
└── picture/
    ├── lr.png
    ├── loss.png
    ├── dice_score.png
    ├── iou.png
    └── accuracy.png
```

- `best_val_model.pth`: checkpoint selected by the lowest development validation loss; use this for final evaluation.
- `best_train_model.pth`: checkpoint with the lowest training loss, retained as a training diagnostic.
- `epoch*.pth`: individual epoch checkpoints.

The Dice and IoU values recorded in the training history are soft, batch-level monitoring metrics. They do not replace a separate case-level final evaluation.

The current training script does not implement geometric data augmentation. Exact reproduction of an experiment that used augmentation also requires the corresponding augmentation procedure and settings.

## Inference

After training, run single-image inference using an existing checkpoint:

```powershell
python inference.py --image "PATH_TO_DATA/images/CMTTE000001/0.png" --weights "out/result/best_val_model.pth" --mask-out predicted_mask.npy
```

The script reports:

- Predicted class index
- Probabilities for classes 0 and 1
- Path to the saved segmentation probability map

The output `.npy` file contains segmentation probabilities, not a thresholded binary mask.

Pretrained checkpoints are not included in the current repository. The example above uses a checkpoint generated by the training script. For any separately obtained checkpoint, confirm its class mapping and provenance before interpreting predictions.

## Loading held-out cohorts

The dataset class can load the internal temporal test or external test cohort for use in a separate evaluation script:

```python
from dataset import CustomDataset

temporal_dataset = CustomDataset(
    data_root="PATH_TO_EXTRACTED_DATA",
    split="temporal",
)

external_dataset = CustomDataset(
    data_root="PATH_TO_EXTRACTED_DATA",
    split="external",
)
```

Supported aliases are `train`, `dev`, `temporal`, and `external`. Exact cohort names from the metadata are also accepted.

Do not use held-out test cohorts for checkpoint selection or hyperparameter tuning.

## Legacy data loading

The loader retains support for flat image and mask directories with an Excel label table containing `Name` and `Label` columns.

```text
data/
├── train_images/
│   └── case001.png
├── train_masks/
│   └── case001.nii
├── val_images/
├── val_masks/
└── labels.xlsx
```

Example command:

```bash
python train.py --train-images data/train_images --train-masks data/train_masks --val-images data/val_images --val-masks data/val_masks --labels data/labels.xlsx --alpha 0.2 --output-dir out
```

Do not combine legacy folder arguments with `--data-root`.

## Reader-study interface

`window/main.py` provides an auxiliary graphical interface for collecting reader responses. It is separate from model training and inference.

The interface expects an `image/` directory next to `window/main.py`. The repository-root `image/` directory is not automatically loaded by the current interface.

Reader-study files are not used by the metadata-based training command.

## Data availability

The complete CardioMassTTE-1151 dataset is distributed through the Zenodo repository cited in the associated manuscript.

The release includes images, reference masks, clinical metadata, diagnostic labels and reference methods, PACS-verified acquisition dates, imaging views, annotation audit findings, predefined cohort assignments, a data dictionary, a README, and SHA256 checksums.

Use the specific dataset version cited by the manuscript when attempting to reproduce reported results.

## Reproducibility

This code provides the CardioMassNet architecture, training workflow, and single-image inference.

Adapting the loader to the final metadata does not establish that existing checkpoints reproduce manuscript results on revised images or masks. Reproduction requires the corresponding dataset version, checkpoint or training run, preprocessing and augmentation settings, and final evaluation procedure.

## Citation

Associated manuscript:

**A multicenter echocardiographic dataset for intracardiac mass segmentation and thrombus classification**

Please cite the final publication and the specific Zenodo dataset version used in your work when their bibliographic details are available.

## License

This project is licensed under the MIT License. See LICENSE for details.
