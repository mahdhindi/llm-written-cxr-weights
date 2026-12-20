## USER (prompt, 17 images attached)

You will write, by hand, every weight of a small convolutional neural network that detects pneumonia in frontal chest X-rays. No training of any kind will happen: no loss function, no gradients, no optimisation, no tools, and no feedback before your weights are scored. Your weights will be loaded exactly as you write them and scored once on X-rays you will never see, including X-rays from a different hospital.

## What you can look at

Attached are 16 labelled example X-rays: 8 NORMAL and 8 PNEUMONIA (the label is in each file name; `examples_contact_sheet.png` shows all 16 together). Each one is exactly what the network receives as input. Use them to see what the inputs look like (brightness, contrast, where the lungs sit in the frame, what pneumonia looks like at this resolution) and design your weights from that, together with any medical, radiological and image-processing knowledge you have. Do not try to fit weights to these 16 images numerically; they are examples to look at, not training data.

## How every image is prepared before it reaches the network

1. The original X-ray (any size or aspect ratio) is converted to single-channel grayscale, 8-bit.
2. It is padded to a square with black (value 0) bars, centred, on the shorter side.
3. The square is resized to 224 × 224 pixels.
4. The network receives it as values in [0, 1]: 0 = black, 1 = white.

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

Primary metric: AUROC. Also reported: accuracy at P = 0.5, sensitivity (pneumonia recall) and specificity (normal recall). Your network will be compared with the same architecture trained by gradient descent and with larger trained networks, on held-out X-rays and on X-rays from a different hospital.

## What to send back

One Python file, and nothing else in a code block:

```python
# weights_examples.py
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

Rules for the file: it may import only `numpy` and `math`; it must not read or write files, use the network, or use random numbers (every value must follow from a formula or constant you chose); it must return exactly the six arrays above.

Before the code, explain in plain language: what you saw in the example images that shaped your design, what each conv1 filter detects, what each conv2 channel combines, which 4 × 4 grid cells and channels the final layer weighs and why, and how you set the bias. Then give your own prediction of the AUROC you expect.

## KIMI31 (turn 0)

The examples are mostly paediatric films with substantial variation in exposure, rotation, cropping, black padding and lung size. The clearest repeatable visual difference is not a particular focal shape: pneumonia lungs tend to have higher regional opacity—perihilar, basal, unilateral or diffuse—while normal lungs more often contain large dark air-filled regions with crisp rib and vascular detail. Some pneumonia films are nevertheless quite dark, and devices or other incidental objects are not reliable evidence. I therefore used regional lung translucency as the main signal and kept texture and edge measurements weak.

The first four conv1 filters and filter 15 are Gaussian, box, fine-scale, anisotropic and broad low-pass measurements. Filters 5–6 measure horizontal and vertical gradients; 7–9 measure unsharp detail, Laplacian response and difference-of-Gaussian blobs; 10–12 measure curvature; and 13–14 measure orientation and sharper local residuals. Conv2 channels 0–9 form complementary bright/dark threshold pairs: within a region, one side responds to smoothed values above a chosen level and the other to values below it. Subtracting their pooled responses gives a soft opacity measurement rather than a hard white-pixel rule. Channels 10–11 retain unthresholded intensity for an exposure-relative comparison. The remaining channels measure signed detail, edges, blobs, orientation and curvature; only weak gradient penalties and very weak blob responses reach the classifier.

The final layer averages evidence over both lung fields, emphasising the upper-middle and lower-middle grid cells and including the apices and bases more weakly. It does not use the “R” marker, corners or devices as positive evidence. A separate zero-sum spatial weighting compares smooth lung intensity with the whole-frame intensity, reducing dependence on overall exposure. Rib and edge energy receives only a small penalty. The bias is set slightly toward calling borderline cases pneumonia, favouring sensitivity; it does not affect AUROC.

My honest prediction is approximately **0.65 AUROC**, plausibly around 0.70 on similarly prepared paediatric films and nearer 0.55–0.60 on a substantially different external hospital distribution.

```python
# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights with the required shapes."""
    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    conv1_b = np.zeros((16,), dtype=np.float32)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    conv2_b = np.zeros((32,), dtype=np.float32)
    fc_w = np.zeros((1, 512), dtype=np.float32)
    fc_b = np.array([0.20], dtype=np.float32)

    # Coordinate system for the 5 x 5 first-layer filters.
    coords = np.arange(-2, 3, dtype=np.float64)
    X, Y = np.meshgrid(coords, coords)

    def gaussian(sigma):
        g = np.exp(-(X * X + Y * Y) / (2.0 * sigma * sigma))
        return g / np.sum(g)

    def unit_l1(k):
        return k / np.sum(np.abs(k))

    G = gaussian(1.10)
    Gfine = gaussian(0.65)
    Gbroad = gaussian(1.80)
    box = np.ones((5, 5), dtype=np.float64) / 25.0

    # Broad smoothing along one direction, narrower along the other.
    grow = np.exp(-(coords * coords) / (2.0 * 1.80 * 1.80))
    grow /= np.sum(grow)
    gcol = np.exp(-(coords * coords) / (2.0 * 1.00 * 1.00))
    gcol /= np.sum(gcol)
    Gh = np.outer(gcol, grow)
    Gv = np.outer(grow, gcol)

    sigma = 1.10
    dx = unit_l1(-(X / (sigma * sigma)) * G)
    dy = unit_l1(-(Y / (sigma * sigma)) * G)
    dxx = unit_l1(((X * X - sigma * sigma) / (sigma ** 4)) * G)
    dyy = unit_l1(((Y * Y - sigma * sigma) / (sigma ** 4)) * G)
    dxy = unit_l1((X * Y / (sigma ** 4)) * G)

    delta = np.zeros((5, 5), dtype=np.float64)
    delta[2, 2] = 1.0

    laplacian = np.zeros((5, 5), dtype=np.float64)
    laplacian[1, 2] = 1.0
    laplacian[3, 2] = 1.0
    laplacian[2, 1] = 1.0
    laplacian[2, 3] = 1.0
    laplacian[2, 2] = -4.0

    kernels = [
        G,                  # 0: general low-pass image
        box,                # 1: independent flat low-pass measurement
        Gfine,              # 2: fine smoothed image
        Gh,                 # 3: horizontally broader smoothing
        Gv,                 # 4: vertically broader smoothing
        dx,                 # 5: horizontal intensity derivative
        dy,                 # 6: vertical intensity derivative
        delta - G,          # 7: local unsharp residual
        laplacian,          # 8: fine bright/dark structure
        Gfine - Gbroad,     # 9: centre-surround blob measurement
        dxx,                # 10: horizontal curvature
        dyy,                # 11: vertical curvature
        dxy,                # 12: diagonal curvature
        Gh - Gv,            # 13: smoothing anisotropy
        delta - box,        # 14: sharp local residual
        Gbroad,             # 15: broad regional opacity
    ]

    for i, kernel in enumerate(kernels):
        conv1_w[i, 0] = kernel.astype(np.float32)

    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def smooth_channel(out_channel, in_channel, gain=1.0, bias=0.0):
        conv2_w[out_channel, in_channel] += np.float32(gain) * avg3
        conv2_b[out_channel] += np.float32(bias)

    def threshold_pair(bright_channel, dark_channel, in_channel, threshold):
        smooth_channel(bright_channel, in_channel, 1.0, -threshold)
        smooth_channel(dark_channel, in_channel, -1.0, threshold)

    # Complementary soft opacity measurements at several densities/scales.
    threshold_pair(0, 1, 0, 0.30)
    threshold_pair(2, 3, 0, 0.42)
    threshold_pair(4, 5, 1, 0.30)
    threshold_pair(6, 7, 1, 0.42)
    threshold_pair(8, 9, 15, 0.24)

    # Unthresholded regional intensity for exposure-relative spatial weighting.
    smooth_channel(10, 0)
    smooth_channel(11, 1)

    # Signed detail and edge measurements.
    smooth_channel(12, 7, 2.0, -0.005)
    smooth_channel(13, 7, -2.0, -0.005)
    smooth_channel(14, 5, 4.0)
    smooth_channel(15, 5, -4.0)
    smooth_channel(16, 6, 4.0)
    smooth_channel(17, 6, -4.0)
    smooth_channel(18, 9, 3.0, -0.005)
    smooth_channel(19, 9, -3.0, -0.005)
    smooth_channel(20, 8, 0.5)
    smooth_channel(21, 8, -0.5)

    # Oriented structure and residuals.
    smooth_channel(22, 3, 1.0)
    smooth_channel(22, 4, -1.0)
    smooth_channel(23, 4, 1.0)
    smooth_channel(23, 3, -1.0)
    smooth_channel(24, 14, 2.0)
    smooth_channel(25, 14, -2.0)

    # Isotropic curvature from both second derivatives.
    smooth_channel(26, 10, 1.0)
    smooth_channel(26, 11, 1.0)
    smooth_channel(27, 10, -1.0)
    smooth_channel(27, 11, -1.0)

    threshold_pair(28, 29, 2, 0.30)
    smooth_channel(30, 12, 3.0)
    smooth_channel(31, 12, -3.0)

    # Normalised anatomical weighting: both lungs, strongest in the two
    # central grid rows, with weaker apical, basal and lateral contributions.
    lung_grid = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.05, 0.80, 0.80, 0.05],
        [0.05, 1.00, 1.00, 0.05],
        [0.00, 0.25, 0.25, 0.00],
    ], dtype=np.float32)
    lung_grid /= np.sum(lung_grid)

    def set_grid(channel, coefficient, grid):
        start = channel * 16
        fc_w[0, start:start + 16] = (
            np.float32(coefficient) * grid
        ).reshape(16)

    def score_opacity_pair(bright, dark, coefficient):
        set_grid(bright, coefficient, lung_grid)
        set_grid(dark, -coefficient, lung_grid)

    # Main score: bright regional response minus dark air-filled response.
    score_opacity_pair(0, 1, 2.50)
    score_opacity_pair(2, 3, 1.25)
    score_opacity_pair(4, 5, 1.25)
    score_opacity_pair(6, 7, 0.75)
    score_opacity_pair(8, 9, 1.50)
    score_opacity_pair(28, 29, 0.75)

    # Compare lung intensity against mean whole-frame intensity. This grid
    # sums to zero, so adding a constant to every pixel has little effect.
    relative_grid = lung_grid - np.full((4, 4), 1.0 / 16.0, dtype=np.float32)
    set_grid(10, 1.00, relative_grid)
    set_grid(11, 0.50, relative_grid)

    # Small rib/edge penalty; deliberately much weaker than regional opacity.
    for channel in (14, 15, 16, 17):
        set_grid(channel, -0.04, lung_grid)

    # Very weak centre-surround evidence for patchy airspace opacities.
    set_grid(18, 0.03, lung_grid)
    set_grid(19, 0.03, lung_grid)

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
```