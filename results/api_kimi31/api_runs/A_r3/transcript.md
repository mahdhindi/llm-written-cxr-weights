## USER (prompt, 0 images attached)

You will write, by hand, every weight of a small convolutional neural network. No training of any kind will happen: no data, no loss function, no gradients, no optimisation, no tools, and no feedback before your weights are scored. Your weights will be loaded exactly as you write them and scored once on images you will never see. Use your reasoning and any medical, radiological and image-processing knowledge you have to decide what each part of the network should compute, and then write weights that compute it.

## The task

Each input is one frontal chest X-ray of a child aged one to five, from a paediatric hospital. Each image is either NORMAL (label 0) or PNEUMONIA (label 1; bacterial or viral pneumonia, as diagnosed by physicians). The network must output a score whose sigmoid is P(pneumonia). About three quarters of the images available for development are pneumonia.

## How every image is prepared before it reaches the network (this is the actual code path)

1. The original image (a JPEG of varying size and aspect ratio, a few hundred to about three thousand pixels per side) is converted to single-channel grayscale, 8-bit.
2. It is padded to a square with black (value 0) bars, centred, on the shorter side.
3. The square is resized to 224 × 224 pixels.
4. The network receives it as values in [0, 1]: 0 = black, 1 = white. As in all radiographs, air (including the normal lungs) is dark and dense tissue, bone, fluid and consolidation are bright.

No augmentation, flipping or cropping is applied at scoring time.

## The network (PyTorch, exactly as it will run)

```python
class WrittenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, stride=2, padding=2)    # zero padding
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1, padding=1)   # zero padding
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.fc = nn.Linear(512, 1)

    def forward(self, g):                          # g: [B, 1, 224, 224], values in [0, 1]
        h = F.max_pool2d(F.relu(self.conv1(g)), 2) # [B, 16, 56, 56]
        h = F.max_pool2d(F.relu(self.conv2(h)), 2) # [B, 32, 28, 28]
        h = self.pool(h)                            # [B, 32, 4, 4]: the mean over a 4 x 4 grid of 7 x 7 cells
        h = torch.flatten(h, 1)                     # [B, 512]; index = channel * 16 + row * 4 + col
        return self.fc(h)                           # logit; P(pneumonia) = sigmoid(logit)
```

Parameter shapes (5,569 numbers in total):

| name | shape |
|---|---|
| conv1.weight | [16, 1, 5, 5] |
| conv1.bias | [16] |
| conv2.weight | [32, 16, 3, 3] |
| conv2.bias | [32] |
| fc.weight | [1, 512] |
| fc.bias | [1] |

Conventions: conv weights are [out_channel, in_channel, kernel_row, kernel_col]; PyTorch convolution is cross-correlation (no kernel flip). Row 0 of the 4 × 4 grid is the top of the image; column 0 is the image's left side, which by radiographic convention is the patient's right.

## How your weights will be scored

On a held-out set of children who appear nowhere else, collected separately from the development images. Primary metric: AUROC. Also reported: accuracy at P = 0.5, sensitivity (pneumonia recall) and specificity (normal recall). Your network will be compared with the same architecture trained by gradient descent and with larger trained networks.

## What to send back

One Python file, and nothing else in a code block:

```python
# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    ...
    return {
        "conv1.weight": ..., "conv1.bias": ...,
        "conv2.weight": ..., "conv2.bias": ...,
        "fc.weight": ..., "fc.bias": ...,
    }
```

Rules for the file: it may import only `numpy` and `math`; it must not read or write files, use the network, or use random numbers (every value must follow from a formula or constant you chose); it must return exactly the six arrays above. Writing weights with loops and formulas (for example a Gaussian or an oriented edge kernel) is encouraged.

Before the code, explain in plain language: what each conv1 filter detects, what each conv2 channel combines, which 4 × 4 grid cells and channels the final layer weighs and why, and how you set the bias. Then give your own prediction of the AUROC you expect.

## KIMI31 (turn 0)

The design uses two complementary signs of pneumonia: **loss of normal lung darkness**, especially for consolidation, and **patchy or increased intermediate-scale structure**, which can occur with bronchovascular and reticular infiltrates. Absolute brightness alone would be too sensitive to exposure, so the largest brightness contribution compares the lungs with internal mediastinal and upper-abdominal reference regions.

- **conv1:** Filter 0 is a normalized Gaussian local-intensity measurement. Filter 1 is its negative, biased to respond in tissue darker than 0.45. Filters 2–9 are signed derivative pairs in four orientations; after ReLU, each pair supplies an approximate absolute derivative. Filters 10–11 and 12–13 are positive/negative fine and broader centre–surround pairs, measuring local contrast without responding to uniform brightness. Filter 14 is a wider Gaussian, and filter 15 responds to profound darkness below approximately 0.30.
- **conv2:** Channels 0–6 combine intensity, several opacity thresholds, and the two darkness measurements. Channels 7–10 accumulate edge energy overall and by orientation. Channels 11–13 measure fine and broader contrast energy. Channel 14 responds to dark, relatively smooth lung; channels 15–16 distinguish textured opacity from smoother opacity. Channels 17–18 measure broader local bright/dark blobs. Channels 19–20 are thresholded edge and texture responses. Channels 21–25 provide wide opacity, deep darkness, extreme brightness, dark texture, and another clear-lung measurement. Channels 26–27 measure directional anisotropy, and 28–30 provide wider blob, opacity, and texture measurements. Channel 31 is an alternative very-dark measurement. Some of these are deliberately unused by the classifier because they seemed less robust to exposure and rib structure.
- **Final layer:** Its main spatial mask covers both lung fields, with most weight in the upper/mid and lower medial cells of grid rows 1 and 2. The apices receive less weight, the cardiac cell row 2/column 2 is downweighted, and the bottom row is nearly ignored. The mask is approximately left–right symmetric so that either lung can develop consolidation. A separate, more central mask is used for darkness and “clear lung” features, reducing contamination by black padding. Positive weights are given to relative lung brightness, thresholded opacity, smooth/patchy opacity, and modest amounts of texture. Negative weights are given to residual darkness, clear dark-smooth lung, and extreme brightness that may represent ribs or other dense normal structures. Raw lung brightness is contrasted with brightness in upper-mediastinal, cardiac, and upper-abdominal reference cells.
- **Bias:** The engineered feature score is signed rather than probability-calibrated: clear lungs should make it negative and opaque lungs positive. I therefore use a small positive bias of **0.10**, slightly favouring pneumonia at the operating threshold without simply applying the full development-set log-prior.

My expected AUROC is **about 0.70**, with a plausible range of roughly **0.64–0.76**, depending heavily on exposure normalization and acquisition differences in the held-out children.

```python
# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Return fixed, hand-designed weights for the WrittenCNN architecture."""

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)

    # ---------- First layer: intensity, darkness, edges and local contrast ----------

    def gaussian5(sigma):
        k = np.zeros((5, 5), dtype=np.float64)
        for y in range(5):
            for x in range(5):
                xx = x - 2
                yy = y - 2
                k[y, x] = math.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        return (k / k.sum()).astype(np.float32)

    g = gaussian5(1.05)
    wide_g = gaussian5(1.80)

    # Local mean intensity and darkness below 0.45.
    w1[0, 0] = g
    w1[1, 0] = -g
    b1[1] = 0.45

    # Smoothed 5 x 5 derivatives. A full unit step has response approximately 1.
    p = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    q = np.array([2.0, 1.0, 0.0, -1.0, -2.0], dtype=np.float64)
    dx = (np.outer(p, q) / 48.0).astype(np.float32)
    dy = dx.T.copy()

    w1[2, 0] = dx
    w1[3, 0] = -dx
    w1[4, 0] = dy
    w1[5, 0] = -dy
    w1[6, 0] = (dx + dy) / math.sqrt(2.0)
    w1[7, 0] = -(dx + dy) / math.sqrt(2.0)
    w1[8, 0] = (dx - dy) / math.sqrt(2.0)
    w1[9, 0] = -(dx - dy) / math.sqrt(2.0)

    # Zero-sum centre-surround filters, in positive/negative pairs.
    delta = np.zeros((5, 5), dtype=np.float32)
    delta[2, 2] = 1.0
    fine_dog = delta - gaussian5(0.80)
    broad_dog = gaussian5(0.65) - gaussian5(1.65)

    w1[10, 0] = fine_dog
    w1[11, 0] = -fine_dog
    w1[12, 0] = broad_dog
    w1[13, 0] = -broad_dog

    # Wider intensity and profound darkness below approximately 0.30.
    w1[14, 0] = wide_g
    w1[15, 0] = -wide_g
    b1[15] = 0.30

    # ---------- Second layer: regional radiographic feature combinations ----------

    avg = np.ones((3, 3), dtype=np.float32) / 9.0
    centre_surround = -avg.copy()
    centre_surround[1, 1] += 1.0
    derivatives = range(2, 10)

    def add_avg(out_channel, in_channel, scale=1.0):
        w2[out_channel, in_channel] += np.float32(scale) * avg

    def add_kernel(out_channel, in_channel, kernel, scale=1.0):
        w2[out_channel, in_channel] += np.float32(scale) * kernel

    # Fine and wider local intensity.
    add_avg(0, 0)
    add_avg(1, 14)

    # Opacity above several fixed levels.
    for channel, threshold in ((2, 0.30), (3, 0.40), (4, 0.50)):
        add_avg(channel, 0)
        b2[channel] = -threshold

    # Darkness and profound darkness.
    add_avg(5, 1)
    add_avg(6, 15)

    # Overall and orientation-specific edge energies.
    for ic in derivatives:
        add_avg(7, ic, 0.125)
    for ic in (2, 3):
        add_avg(8, ic, 0.5)
    for ic in (4, 5):
        add_avg(9, ic, 0.5)
    for ic in (6, 7, 8, 9):
        add_avg(10, ic, 0.25)

    # Fine and broader centre-surround energy.
    for ic in (10, 11):
        add_avg(11, ic, 1.0)
        add_avg(13, ic, 1.0)
    for ic in (12, 13):
        add_avg(12, ic, 0.75)
    b2[13] = -0.04

    # Dark, smooth lung: darkness minus edge and fine-texture energy.
    add_avg(14, 1, 1.0)
    for ic in derivatives:
        add_avg(14, ic, -0.10)
    for ic in (10, 11):
        add_avg(14, ic, -0.40)

    # Patchy opacity: opacity above 0.30 plus broader local contrast.
    add_avg(15, 0, 1.0)
    for ic in (12, 13):
        add_avg(15, ic, 0.75)
    b2[15] = -0.30

    # Smoother opacity, with less credit where there is strong local structure.
    add_avg(16, 0, 1.0)
    for ic in derivatives:
        add_avg(16, ic, -0.0375)
    for ic in (10, 11):
        add_avg(16, ic, -0.30)
    b2[16] = -0.38

    # Positive and negative broader local intensity blobs.
    add_kernel(17, 0, centre_surround)
    add_kernel(18, 0, centre_surround, -1.0)

    # Thresholded edge and combined texture energy.
    for ic in derivatives:
        add_avg(19, ic, 0.125)
    b2[19] = -0.03
    for ic in (10, 11):
        add_avg(20, ic, 1.0)
    for ic in (12, 13):
        add_avg(20, ic, 0.75)
    b2[20] = -0.06

    # Wider opacity, deep darkness, extreme brightness and dark texture.
    add_avg(21, 14)
    b2[21] = -0.35
    add_avg(22, 15)
    add_avg(23, 0)
    b2[23] = -0.65
    add_avg(24, 1)
    for ic in (10, 11):
        add_avg(24, ic, 0.25)

    # Profoundly dark and relatively smooth lung.
    add_avg(25, 15)
    for ic in derivatives:
        add_avg(25, ic, -0.0625)

    # Directional anisotropy (not used by the final classifier).
    for ic in (2, 3):
        add_avg(26, ic, 0.5)
        add_avg(27, ic, -0.5)
    for ic in (4, 5):
        add_avg(26, ic, -0.5)
        add_avg(27, ic, 0.5)

    # Wider bright blobs, wider patchy opacity, and broad versus fine texture.
    add_kernel(28, 14, centre_surround)
    add_avg(29, 14)
    for ic in (12, 13):
        add_avg(29, ic, 0.50)
    b2[29] = -0.40
    for ic in (12, 13):
        add_avg(30, ic, 0.75)
    for ic in derivatives:
        add_avg(30, ic, -0.03125)

    # Alternative very-dark measurement (not used by the final classifier).
    add_avg(31, 0, -1.0)
    b2[31] = 0.25

    # ---------- Spatially weighted decision layer ----------

    # Broad bilateral lung mask. The cardiac-lower-left cell is downweighted.
    lung = np.array([
        [0.00, 0.06, 0.06, 0.00],
        [0.08, 0.16, 0.12, 0.08],
        [0.10, 0.16, 0.06, 0.10],
        [0.00, 0.01, 0.01, 0.00],
    ], dtype=np.float64)
    lung /= lung.sum()

    # More central mask for aeration measurements, reducing padding/edge effects.
    clear_lung = np.array([
        [0.00, 0.08, 0.08, 0.00],
        [0.03, 0.20, 0.14, 0.03],
        [0.04, 0.24, 0.08, 0.04],
        [0.00, 0.02, 0.02, 0.00],
    ], dtype=np.float64)
    clear_lung /= clear_lung.sum()

    # Internal exposure reference: upper mediastinum, heart and upper abdomen.
    reference = np.array([
        [0.00, 0.10, 0.10, 0.00],
        [0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.20, 0.00],
        [0.00, 0.30, 0.30, 0.00],
    ], dtype=np.float64)
    reference /= reference.sum()

    flat_w = wf.reshape(512)

    def add_feature(channel, coefficient, mask):
        base = channel * 16
        for r in range(4):
            for c in range(4):
                flat_w[base + r * 4 + c] += np.float32(
                    coefficient * mask[r, c]
                )

    # Exposure-referenced lung brightness.
    add_feature(0, 2.50, lung - 0.65 * reference)

    # Consolidation/opacity evidence.
    add_feature(3, 4.00, lung)       # Intensity above 0.40
    add_feature(4, 1.00, lung)       # Intensity above 0.50
    add_feature(21, 1.50, lung)      # Wider opacity
    add_feature(16, 2.00, lung)      # Relatively smooth opacity
    add_feature(29, 1.00, lung)      # Wider patchy opacity

    # Loss of normal aeration and clear-lung evidence.
    add_feature(5, -2.50, clear_lung)
    add_feature(6, -1.00, clear_lung)
    add_feature(14, -1.50, clear_lung)
    add_feature(25, -1.00, clear_lung)

    # Conservative texture weights: useful for patchy infiltrates, but ribs
    # and exposure-related noise also activate these measurements.
    add_feature(7, 0.25, lung)
    add_feature(11, 0.25, lung)
    add_feature(12, 1.00, lung)
    add_feature(17, 0.40, lung)
    add_feature(20, 0.25, lung)
    add_feature(28, 0.30, lung)

    # Small penalty for extreme local brightness, often bone or other dense
    # normal anatomy rather than lung consolidation.
    add_feature(23, -0.30, lung)

    # Small positive operating-point adjustment for the pneumonia-rich prior.
    bf = np.array([0.10], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": bf,
    }
```