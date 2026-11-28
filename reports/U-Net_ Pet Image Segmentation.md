# U-Net: Pet Image Segmentation

## Introduction

This report covers the segmentation experiments on the Oxford-IIIT Pet dataset. The
task is a three-class, pixel-wise prediction: **pet**, **background** and **boundary**.
The notebook progresses from a baseline U-Net at 128x128 to a modernised U-Net at
256x256 with batch normalisation, bottleneck dropout and augmentation.

Notebook: `notebooks/U-Net for Pet Image Segmentation.ipynb`.

## Dataset and Preprocessing Strategy

* `tfds.load('oxford_iiit_pet')` provides RGB images and a trimap segmentation mask.
* Masks use labels `{1, 2, 3}`; they are shifted by `-1` to `{0, 1, 2}` to match a
  three-unit softmax.
* Images are resized with bilinear interpolation; masks use
  `ResizeMethod.NEAREST_NEIGHBOR` so class ids are not blended.
* Images scaled to `[0, 1]` by dividing by 255.
* Training pipeline: cache, shuffle (buffer 1,000), batch, prefetch.
* Baseline resolution **128x128, batch 64**; later experiments move to
  **256x256** with batch 32 (OOM) and finally **batch 16**.
* Augmentation introduced in the later runs: random horizontal flip applied to both the
  image and its mask.

The validation set in every run is the TFDS `test` split (`validation_data=test_batches`,
`validation_steps = test_images // batch // 5`). The same split is then used for the
final evaluation, so the reported test score is **not fully held out**: it also drove
early stopping and learning-rate reduction.

## Architecture

### Baseline U-Net (experiments 1-4)

```python
def double_conv_block(x, n_filters):
    x = tf.keras.layers.Conv2D(n_filters, 3, padding="same",
                               activation="relu",
                               kernel_initializer="he_normal")(x)
    x = tf.keras.layers.Conv2D(n_filters, 3, padding="same",
                               activation="relu",
                               kernel_initializer="he_normal")(x)
    return x

def downsample_block(x, n_filters):
    f = double_conv_block(x, n_filters)
    p = tf.keras.layers.MaxPool2D(2)(f)
    return f, p

def upsample_block(x, conv_features, n_filters):
    x = tf.keras.layers.Conv2DTranspose(n_filters, 3, strides=2, padding="same")(x)
    x = tf.keras.layers.concatenate([x, conv_features])
    x = double_conv_block(x, n_filters)
    return x
```

Encoder filters: 64 -> 128 -> 256 -> 512, bottleneck 1024. The decoder mirrors the
encoder with transposed convolutions and skip concatenations, and ends in a 1x1
convolution with 3-way softmax.

### Modern U-Net (experiments 5-6)

* Convolutions use `use_bias=False` followed by `BatchNormalization` and ReLU.
* `Dropout(0.3)` is added at the bottleneck.
* Input resolution raised to 256x256.
* Horizontal-flip augmentation on image and mask.
* `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)` and
  `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)`, up to 40 epochs.

## Experiments and Results

| # | Notebook cell | Input / batch | Key changes | Epochs run | Test / validation accuracy | Test loss |
|---|---|---|---|---|---|---|
| 1 | 1 | 128 / 64 | Baseline U-Net | 15 | 86.69% (validation) | - |
| 2 | 2 | 128 / 64 | Baseline, confusion matrix added | 15 | 87.97% (validation) | - |
| 3 | 3 | 128 / 64 | Baseline, explicit test evaluation | 15 | **87.88%** | 0.3412 |
| 4 | 4 | 128 / 64 | Flip augmentation, early stopping, ReduceLROnPlateau | 19 (of 40) | 87.31% | 0.3585 |
| 5 | 5 | 256 / 32 | BatchNorm + bottleneck dropout at 256 | 0 (OOM) | - | - |
| 6 | 6 | 256 / 16 | BatchNorm, dropout, flip, early stopping, ReduceLROnPlateau | 22 (of 40) | **90.79%** | 0.2466 |

Experiment 5 raised the resolution to 256x256 but kept batch 32 and crashed with:

```
OOM when allocating tensor with shape[32,64,256,256] ...
Node: 'Modern_U-Net/batch_normalization_16/FusedBatchNormV3'
```

Reducing the batch to 16 (experiment 6) fixed the memory problem and produced the best
result: **90.79% pixel accuracy, loss 0.2466**.

Training curves for the successful runs end at approximately 93.9% training accuracy and
90.9% validation accuracy, with validation loss bottoming around 0.25.

### Figures

Baseline prediction example:

![U-Net baseline - input, true mask, predicted mask](images/unet/cell01_fig0.png)

Baseline confusion matrix (128x128):

![U-Net baseline - confusion matrix](images/unet/cell02_fig3.png)

Final prediction example (256x256, batch 16):

![Modern U-Net - input, true mask, predicted mask](images/unet/cell06_fig1.png)

Final confusion matrix (256x256, batch 16, 90.79%):

![Modern U-Net - final confusion matrix](images/unet/cell06_fig3.png)

## Observations and Conclusion

* Pixel accuracy improves from **87.88%** for the plain 128x128 U-Net to **90.79%** for
  the 256x256 modern U-Net. Batch normalisation, bottleneck dropout, flip augmentation
  and the higher resolution all contribute to that jump, while the loss drops from
  0.3412 to 0.2466.
* Resolution is the main memory constraint. At 256x256, batch 32 exceeds the GPU memory
  once batch normalisation is added (`[32, 64, 256, 256]` activations); batch 16 trains
  comfortably at about 120 s per epoch (230 steps).
* Pixel accuracy is dominated by the large background class, so it flatters the model.
  The confusion matrices (attached) are the more informative view: the boundary class is
  the hardest, which is expected because boundaries are thin and partially ambiguous
  even for human annotators.
* The test split is reused as the validation set in all runs, including for early
  stopping. A stricter protocol would carve a separate validation split out of `train`
  and evaluate once on `test`.
* A useful next step is to report Dice/IoU per class in addition to pixel accuracy, and
  to try a loss that weights the boundary class more heavily.
