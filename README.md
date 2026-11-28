# Pet Image Segmentation — U-Net

Three-class pixel segmentation (pet / background / boundary) on the Oxford-IIIT Pet trimap
dataset, progressing from a baseline U-Net to a modernised 256x256 model.

## Result

| Model | Input / batch | Test pixel accuracy | Test loss |
|---|---|---|---|
| Baseline U-Net | 128 / 64 | 87.88% | 0.3412 |
| Baseline + flip augmentation + early stopping | 128 / 64 | 87.31% | 0.3585 |
| Modern U-Net (BatchNorm, bottleneck dropout, flip) | 256 / 16 | **90.79%** | 0.2466 |

A 256x256 / batch-32 attempt ran out of GPU memory and is kept in the notebook as
documented evidence of the memory limit.

## Contents

| Path | Description |
|---|---|
| `notebooks/U-Net for Pet Image Segmentation.ipynb` | Six segmentation experiments |
| `reports/U-Net_ Pet Image Segmentation.pdf` | Generated report with figures |
| `reports/U-Net_ Pet Image Segmentation.md` | Markdown source of the report |
| `reports/images/unet/` | Prediction examples and confusion matrices extracted from the notebook |

## Approach

* Masks are shifted from `{1,2,3}` to `{0,1,2}` and resized with nearest-neighbour
  interpolation; images are scaled to `[0,1]`.
* Encoder: 64 -> 128 -> 256 -> 512 double-conv blocks with max pooling; bottleneck 1024.
* Decoder: transposed convolutions with skip concatenations; final 1x1 convolution with
  3-way softmax; sparse categorical cross-entropy.
* Modern variant adds `BatchNormalization` after every convolution, `Dropout(0.3)` at the
  bottleneck, horizontal-flip augmentation of image and mask, early stopping and
  `ReduceLROnPlateau`.

## Notes and caveats

* The test split is also used as the validation set (`validation_data=test_batches`), so the
  reported scores are not fully held out.
* Pixel accuracy is dominated by the large background class; the confusion matrices in the
  report are the more informative measure, and the boundary class is the hardest.
* Dice/IoU per class would be a better next metric.

## Running

The notebook installs `tensorflow-datasets` and `matplotlib`, then downloads Oxford-IIIT Pet
through TFDS. About 120 s per epoch at 256x256 / batch 16 on the GPU used.
