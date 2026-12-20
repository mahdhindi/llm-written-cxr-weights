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

The examples show mostly paediatric AP films with substantial variation in exposure, rotation, inspiration and cropping. The lungs are reliably near the centre, while the mediastinum, heart, shoulders and abdomen are naturally bright. The pneumonia examples generally have hazier, whiter lung regions—often perihilar or in the lower zones—with less dark aerated lung and sometimes less crisp rib/vascular contrast. Several are unilateral or subtle, so I did not use a rule based on one focal location, cardiac size or a particular opacity shape.

The first layer uses 16 fixed filters:

- **0–1:** Gaussian and box local means, measuring exposure at slightly different scales.
- **2–3:** inverted local means with thresholds at 0.30 and 0.48, responding to deeply and moderately dark aerated lung.
- **4–5:** local means thresholded at 0.42 and 0.62, responding to soft and dense brightness.
- **6–9:** positive and negative smoothed horizontal and vertical derivatives. Their subsequent combination approximates edge magnitude without requiring an absolute-value operation.
- **10–11:** bright- and dark-centre centre–surround filters for fine local contrast.
- **12–15:** horizontal, vertical and two diagonal bright-line detectors, principally capturing ribs and other elongated structures.

The second layer forms smoothed measurements rather than attempting to recognise elaborate anatomical objects. Channels **0–7** are intensity, aeration and opacity measurements. Channels **8–12** are directional and isotropic gradient energies. Channels **13–15** are total, bright-centre and dark-centre high-frequency contrast. Channels **16–19** measure oriented and total line responses. Channels **20–23** combine these into general fine contrast, patchiness and rib-like structure. Channels **24–28** retain less-smoothed intensity, darkness, brightness and structural measurements. Channels **29–31** are deliberately unused.

The final layer primarily weighs the middle two rows, especially the lateral and lower lung cells. The top row receives little weight because of the neck, apices and padding; the bottom row is nearly ignored because of the abdomen and black bars. It positively weighs opacity channels and negatively weighs aerated-lung channels. A separate zero-sum measurement compares lateral lung brightness with the central mediastinal reference, providing some exposure invariance. Crisp gradient and rib-like texture receive modest negative weights because opacification can obscure them, while a small positive perihilar patchiness term avoids assuming that every pneumonia is completely homogeneous.

The bias is **−0.60**, placing the operating threshold between the anticipated normal-aerated and hazy-opacified scores, with a slight preference for sensitivity. It does not affect AUROC.

My honest prediction is approximately **0.70 AUROC** on held-out images from a similar source, with considerable uncertainty; I would expect something closer to **0.60–0.65** on a substantially different hospital’s images.

```python
# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights for WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)

    # Normalised binomial Gaussian and a broader, flat local average.
    q = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)
    gaussian = np.outer(q, q) / 256.0
    box = np.ones((5, 5), dtype=np.float32) / 25.0

    w1[0, 0] = gaussian
    w1[1, 0] = box

    # Thresholded darkness and brightness.
    w1[2, 0] = -gaussian
    b1[2] = 0.30
    w1[3, 0] = -gaussian
    b1[3] = 0.48
    w1[4, 0] = gaussian
    b1[4] = -0.42
    w1[5, 0] = gaussian
    b1[5] = -0.62

    # Smoothed derivatives. Positive and negative parts sum to 1 and -1.
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float32)
    gx = np.outer(q, d) / 48.0
    gy = gx.T
    w1[6, 0] = gx
    w1[7, 0] = -gx
    w1[8, 0] = gy
    w1[9, 0] = -gy

    # Zero-DC centre-surround filters.
    delta = np.zeros((5, 5), dtype=np.float32)
    delta[2, 2] = 1.0
    w1[10, 0] = delta - gaussian
    w1[11, 0] = gaussian - delta

    # Bright-line detectors, embedded in the centre of each 5 x 5 kernel.
    def embed3(a):
        z = np.zeros((5, 5), dtype=np.float32)
        z[1:4, 1:4] = np.asarray(a, dtype=np.float32)
        return z

    horizontal = np.array(
        [[-1, -1, -1],
         [ 2,  2,  2],
         [-1, -1, -1]], dtype=np.float32
    ) / 6.0
    diagonal = np.array(
        [[ 2, -1, -1],
         [-1,  2, -1],
         [-1, -1,  2]], dtype=np.float32
    ) / 6.0

    w1[12, 0] = embed3(horizontal)
    w1[13, 0] = embed3(horizontal.T)
    w1[14, 0] = embed3(diagonal)
    w1[15, 0] = embed3(np.fliplr(diagonal))

    # Three-by-three binomial smoothing for second-layer combinations.
    s = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    smooth = np.outer(s, s) / 16.0

    def smoothed_channel(out_channel, sources):
        for in_channel, multiplier in sources:
            w2[out_channel, in_channel] += multiplier * smooth

    def centre_channel(out_channel, sources):
        for in_channel, multiplier in sources:
            w2[out_channel, in_channel, 1, 1] += multiplier

    # Intensity and thresholded aeration/opacity.
    smoothed_channel(0, [(0, 1.0)])
    smoothed_channel(1, [(1, 1.0)])
    smoothed_channel(2, [(2, 1.0)])
    smoothed_channel(3, [(3, 1.0)])
    smoothed_channel(4, [(4, 1.0)])
    smoothed_channel(5, [(5, 1.0)])
    smoothed_channel(6, [(0, 1.0)])
    b2[6] = -0.32
    smoothed_channel(7, [(0, -1.0)])
    b2[7] = 0.32

    # Opposite derivative polarities approximate absolute edge responses.
    smoothed_channel(8, [(6, 0.5), (7, 0.5)])
    smoothed_channel(9, [(8, 0.5), (9, 0.5)])
    smoothed_channel(10, [(6, 0.25), (7, 0.25),
                          (8, 0.25), (9, 0.25)])
    smoothed_channel(11, [(6, 0.375), (7, 0.375),
                          (8, 0.125), (9, 0.125)])
    smoothed_channel(12, [(6, 0.125), (7, 0.125),
                          (8, 0.375), (9, 0.375)])

    # Fine centre-surround contrast.
    smoothed_channel(13, [(10, 0.5), (11, 0.5)])
    smoothed_channel(14, [(10, 1.0)])
    smoothed_channel(15, [(11, 1.0)])

    # Oriented and total bright-line responses.
    smoothed_channel(16, [(12, 1.0)])
    smoothed_channel(17, [(13, 1.0)])
    smoothed_channel(18, [(14, 0.5), (15, 0.5)])
    smoothed_channel(19, [(12, 0.25), (13, 0.25),
                          (14, 0.25), (15, 0.25)])

    # General fine structure, perihilar patchiness and rib-like responses.
    smoothed_channel(20, [(6, 0.125), (7, 0.125),
                          (8, 0.125), (9, 0.125),
                          (10, 0.25), (11, 0.25)])
    smoothed_channel(21, [(10, 0.25), (11, 0.25),
                          (12, 0.125), (13, 0.125),
                          (14, 0.125), (15, 0.125)])
    smoothed_channel(22, [(12, 0.5), (13, 0.5)])
    smoothed_channel(23, [(14, 0.5), (15, 0.5)])

    # Less-smoothed alternatives, preserving somewhat more local detail.
    centre_channel(24, [(0, 1.0)])
    centre_channel(25, [(0, -1.0)])
    b2[25] = 0.40
    centre_channel(26, [(4, 1.0)])
    centre_channel(27, [(2, 1.0)])
    smoothed_channel(28, [(6, 0.125), (7, 0.125),
                          (8, 0.125), (9, 0.125),
                          (12, 0.125), (13, 0.125),
                          (14, 0.125), (15, 0.125)])

    # Spatial masks. Row zero is the top and column zero is image-left.
    lung = np.array(
        [[0.15, 0.35, 0.35, 0.15],
         [0.75, 1.00, 1.00, 0.75],
         [0.90, 0.75, 0.75, 0.90],
         [0.05, 0.05, 0.05, 0.05]], dtype=np.float32
    )

    # More lateral weighting for dark, aerated and ribbed lung.
    aerated = np.array(
        [[0.10, 0.30, 0.30, 0.10],
         [1.00, 0.65, 0.65, 1.00],
         [1.00, 0.55, 0.55, 1.00],
         [0.00, 0.00, 0.00, 0.00]], dtype=np.float32
    )

    # Perihilar/central weighting for hazy and patchy opacity.
    central = np.array(
        [[0.00, 0.20, 0.20, 0.00],
         [0.25, 1.00, 1.00, 0.25],
         [0.35, 0.80, 0.80, 0.35],
         [0.00, 0.00, 0.00, 0.00]], dtype=np.float32
    )

    def add_masked(channel, mask, coefficient):
        weights = coefficient * mask / np.sum(mask)
        wf[0, channel * 16:(channel + 1) * 16] = weights.reshape(-1)

    # Absolute opacity in the lung region.
    add_masked(0, lung, 3.00)
    add_masked(6, lung, 1.00)
    add_masked(24, lung, 0.75)

    # Darkness is evidence for aerated, normal lung.
    add_masked(2, aerated, -2.00)
    add_masked(3, aerated, -4.00)
    add_masked(7, aerated, -1.00)
    add_masked(25, aerated, -0.75)
    add_masked(27, aerated, -0.50)

    # Soft perihilar opacity; dense brightness is downweighted because bones,
    # mediastinum and abdomen are also dense.
    add_masked(4, central, 1.50)
    add_masked(5, central, 0.25)
    add_masked(26, central, 0.25)

    # Crisp normal rib/vascular structure is modest evidence against pneumonia.
    add_masked(8, aerated, -0.40)
    add_masked(9, aerated, -0.40)
    add_masked(10, aerated, -1.50)
    add_masked(13, aerated, -0.40)
    add_masked(19, aerated, -0.60)
    add_masked(20, aerated, -0.30)

    # A small positive term allows streaky/patchy perihilar pneumonia.
    add_masked(21, central, 0.40)

    # Exposure-resistant lateral-lung versus central-mediastinal contrast.
    # The weights sum to zero: normally the centre is much brighter than the
    # lateral lungs; opacification makes this difference less negative.
    contrast = np.array(
        [[0.0,  0.0,  0.0, 0.0],
         [1.0, -1.0, -1.0, 1.0],
         [1.0, -1.0, -1.0, 1.0],
         [0.0,  0.0,  0.0, 0.0]], dtype=np.float32
    )
    wf[0, 1 * 16:2 * 16] = (2.00 * contrast / 4.0).reshape(-1)

    fc_bias = np.array([-0.60], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": fc_bias,
    }
```