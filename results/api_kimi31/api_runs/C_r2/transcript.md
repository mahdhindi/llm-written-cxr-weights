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

The examples are mostly paediatric AP films with substantial variation in exposure, inspiration, rotation, framing, and black padding. The clearest recurring distinction is not a particular focal shape: NORMAL films generally have darker, better-aerated lung fields with crisp rib and vascular structure, while PNEUMONIA films more often have hazy or patchy increased opacity, sometimes concentrated perihilarly or in one lower lung. Several pneumonia cases are subtle, and tubes, the heart, the diaphragm, and external markers can also be bright. I therefore made regional lung brightness the main signal, added weaker coarse-texture evidence, and avoided filters tied to markers, tubes, or exact rib orientation.

**Conv1:** channel 0 is a 5×5 box average and channel 15 a Gaussian average. Channels 1–4 are positive and negative x/y derivatives; 5–8 are the corresponding diagonal derivatives. Channels 9–10 are opposite-signed centre-surround residuals, and 11–14 are opposite-signed x/y second derivatives. The signed pairs become edge or residual magnitudes after ReLU. All conv1 biases are zero.

**Conv2:** channel 0 is smoothed local brightness \(J\). Channels 1–5 measure brightness above thresholds 0.18, 0.26, 0.34, 0.42, and 0.52; channels 6–7 measure darkness below 0.20 and 0.30. Channel 8 is pooled gradient energy, with thresholded versions in 9–10; channels 11–12 separate axial and diagonal energy. Channels 13–15 measure fine residual energy. Channels 16–21 are signed coarse centre-surround and coarse x/y contrast responses. Channels 22–23 detect relatively smooth bright opacity, 24 combines mid-grey brightness with mottling, and 25 measures texture disproportionate to brightness. Channels 26–27 detect extreme brightness/darkness, 28–29 threshold coarse contrast, and 30–31 detect strong gradient/residual activity.

The final layer mainly averages the opacity features over the two middle grid rows, especially the inner lung cells and lateral mid/lower lung cells. The top row and bottom row receive little weight because they are dominated by neck/shoulders and diaphragm/abdomen. The image-right central column is downweighted in the lower rows because it frequently contains heart rather than aerated lung. A small zero-sum brightness term compares lung brightness with the whole grid, providing limited exposure/framing compensation. Texture features receive much smaller weights than opacity features, so sharp normal ribs should not by themselves produce a pneumonia decision. The bias is a fixed operating point near mid-grey lung opacity, not fitted to the examples; it does not affect AUROC.

My honest prediction is approximately **0.72 AUROC** on similar held-out films, with a plausible range of roughly **0.65–0.80**, and somewhat lower performance—perhaps **0.60–0.70**—on films with substantially different exposure and framing from another hospital.

```python
# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights for WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)

    # Two stable local brightness estimates.
    w1[0, 0] = np.ones((5, 5), dtype=np.float32) / 25.0

    yy, xx = np.mgrid[-2:3, -2:3]
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * 1.15 * 1.15))
    gauss = gauss / gauss.sum()
    w1[15, 0] = gauss

    # Smoothed first derivatives, normalized by absolute weight sum.
    smooth = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    deriv = np.array([-1.0, -1.0, 0.0, 1.0, 1.0]) / 4.0
    dx = np.outer(smooth, deriv)
    dx = dx / np.abs(dx).sum()
    dy = dx.T

    w1[1, 0], w1[2, 0] = dx, -dx
    w1[3, 0], w1[4, 0] = dy, -dy

    diag_a = dx + dy
    diag_a = diag_a / np.abs(diag_a).sum()
    diag_b = dx - dy
    diag_b = diag_b / np.abs(diag_b).sum()
    w1[5, 0], w1[6, 0] = diag_a, -diag_a
    w1[7, 0], w1[8, 0] = diag_b, -diag_b

    # Fine isotropic residual and its opposite sign.
    g_fine = np.exp(-(xx * xx + yy * yy) / (2.0 * 0.9 * 0.9))
    g_fine = g_fine / g_fine.sum()
    delta = np.zeros((5, 5), dtype=np.float64)
    delta[2, 2] = 1.0
    residual = delta - g_fine
    residual = residual / np.abs(residual).sum()
    w1[9, 0], w1[10, 0] = residual, -residual

    # Directional second derivatives.
    second = np.array([0.0, 1.0, -2.0, 1.0, 0.0])
    d2x = np.outer(smooth, second)
    d2x = d2x / np.abs(d2x).sum()
    d2y = d2x.T
    w1[11, 0], w1[12, 0] = d2x, -d2x
    w1[13, 0], w1[14, 0] = d2y, -d2y

    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)

    # J: equally blended box/Gaussian brightness, smoothed over 3x3.
    jmix = np.zeros((16, 3, 3), dtype=np.float32)
    jmix[0] = 0.5 / 9.0
    jmix[15] = 0.5 / 9.0
    w2[0] = jmix

    # Soft upper brightness thresholds.
    upper_thresholds = [0.18, 0.26, 0.34, 0.42, 0.52]
    for channel, threshold in enumerate(upper_thresholds, start=1):
        w2[channel] = 4.0 * jmix
        b2[channel] = -4.0 * threshold

    # Soft lower darkness thresholds.
    for channel, threshold in [(6, 0.20), (7, 0.30)]:
        w2[channel] = -4.0 * jmix
        b2[channel] = 4.0 * threshold

    def energy(channel, sources, gain, bias=0.0):
        for source in sources:
            w2[channel, source] = gain / (len(sources) * 9.0)
        b2[channel] = bias

    # E: average rectified gradient energy over all four orientations.
    all_gradients = list(range(1, 9))
    energy(8, all_gradients, 12.0)
    energy(9, all_gradients, 12.0, -0.25)
    energy(10, all_gradients, 12.0, -0.60)
    energy(11, [1, 2, 3, 4], 12.0)
    energy(12, [5, 6, 7, 8], 12.0)

    # Fine residual energies.
    energy(13, [9, 10], 24.0)
    energy(14, [9, 10], 24.0, -0.20)
    energy(15, [11, 12, 13, 14], 24.0)

    # Coarse signed contrast, using J rather than raw pixels.
    centre_surround = -np.ones((3, 3), dtype=np.float32) / 9.0
    centre_surround[1, 1] = 8.0 / 9.0
    for channel, sign in [(16, 1.0), (17, -1.0)]:
        w2[channel, 0] = sign * 8.0 * 0.5 * centre_surround
        w2[channel, 15] = sign * 8.0 * 0.5 * centre_surround

    kx = np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]], dtype=np.float32
    ) / 8.0
    ky = kx.T
    for channel, kernel in [(18, kx), (19, -kx), (20, ky), (21, -ky)]:
        w2[channel, 0] = 8.0 * 0.5 * kernel
        w2[channel, 15] = 8.0 * 0.5 * kernel

    # Bright but relatively smooth opacity: 4*(J-t) - penalty*E.
    for channel, threshold, penalty in [(22, 0.30, 0.35),
                                        (23, 0.42, 0.25)]:
        w2[channel] = 4.0 * jmix
        for source in all_gradients:
            w2[channel, source] -= penalty * 12.0 / (8.0 * 9.0)
        b2[channel] = -4.0 * threshold

    # Mid-grey mottling and texture relative to local brightness.
    w2[24] = 2.0 * jmix
    for source in all_gradients:
        w2[24, source] += 0.5 * 12.0 / (8.0 * 9.0)
    b2[24] = -2.0 * 0.28 - 0.25

    w2[25] = -2.0 * jmix
    for source in all_gradients:
        w2[25, source] += 12.0 / (8.0 * 9.0)

    # Extreme intensity and strong local-activity features.
    w2[26] = 4.0 * jmix
    b2[26] = -4.0 * 0.65
    w2[27] = -4.0 * jmix
    b2[27] = 4.0 * 0.12

    for channel, sign in [(28, 1.0), (29, -1.0)]:
        w2[channel, 0] = sign * 8.0 * 0.5 * centre_surround
        w2[channel, 15] = sign * 8.0 * 0.5 * centre_surround
        b2[channel] = -0.15

    energy(30, all_gradients, 12.0, -0.80)
    energy(31, [9, 10, 11, 12, 13, 14], 24.0, -0.45)

    fc = np.zeros((1, 512), dtype=np.float32)

    # Regional lung map: middle rows dominate; lower central image-right
    # is downweighted because it frequently contains cardiac silhouette.
    lung = np.array(
        [[0.05, 0.10, 0.10, 0.05],
         [0.40, 1.00, 0.45, 0.65],
         [0.60, 0.90, 0.30, 0.70],
         [0.15, 0.25, 0.10, 0.15]], dtype=np.float32
    )
    lung = lung / lung.sum()

    # Slightly more central map for patchiness and coarse texture.
    texture = np.array(
        [[0.00, 0.10, 0.10, 0.00],
         [0.25, 1.00, 0.80, 0.25],
         [0.35, 1.00, 0.65, 0.35],
         [0.00, 0.20, 0.10, 0.00]], dtype=np.float32
    )
    texture = texture / texture.sum()

    def put(channel, scale, spatial_map):
        start = channel * 16
        fc[0, start:start + 16] = (scale * spatial_map).reshape(-1)

    # Lung-to-global brightness contrast; coefficients sum to zero.
    put(0, 1.0, 2.0 * lung - 2.0 / 16.0)

    # Main monotone opacity score.
    put(1, 0.50, lung)
    put(2, 3.00, lung)
    put(3, 3.00, lung)
    put(4, 2.00, lung)
    put(5, 1.00, lung)
    put(6, -0.50, lung)
    put(7, -2.00, lung)

    # Deliberately weaker patchiness/texture evidence.
    put(9, 0.15, texture)
    put(10, 0.25, texture)
    put(13, 0.05, texture)
    put(14, 0.20, texture)
    put(15, 0.05, texture)
    put(16, 0.10, texture)
    put(17, 0.10, texture)
    for channel in [18, 19, 20, 21]:
        put(channel, 0.04, texture)

    put(22, 0.40, lung)
    put(23, 0.60, lung)
    put(24, 0.25, texture)
    put(25, -0.10, texture)
    put(26, 0.05, lung)
    put(27, -0.50, lung)
    put(28, 0.08, texture)
    put(29, 0.08, texture)
    put(30, 0.05, texture)
    put(31, 0.08, texture)

    # Fixed operating point; global logit scaling/offset does not alter AUROC.
    fc_bias = np.array([-1.50], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc,
        "fc.bias": fc_bias,
    }
```