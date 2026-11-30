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

## ASTRA (turn 0)

I would score two findings together: **how bright the air spaces between ribs look** and **whether that brightness is accompanied by loss of distinct rib-to-interspace contrast**. In NORMAL examples 04 and 11, for instance, I can follow alternating light ribs and darker interspaces quite well. PNEUMONIA examples 03 and 10 have regions where the interspaces look filled in and the alternation is weaker. Neither sign is universal: 09 still has substantial dark lung, and parts of NORMAL 14 look fairly bright. That is why I would not use mean lung brightness alone. I would also avoid explicitly detecting the black bars, letters, or devices.

**First convolution.** Channels 0 and 1 measure smoothed brightness and its inverse. Max pooling the inverse gives a way to retain the *darker* part of a neighborhood, rather than always retaining the brightest part of a rib. Channels 2 and 3 measure excess brightness and excess darkness; they let the next layer discount structures in very bright tissue or near black background. Channels 4–11 are four pairs of edge filters, one pair each for horizontal, rising-diagonal, falling-diagonal, and vertical lines. Each pair detects both light-to-dark and dark-to-light transitions. Channels 12 and 13 detect small bright and dark spots; 14 and 15 detect thin horizontal bright ridges and dark grooves.

**Second convolution.**

- **0–5:** Six thresholds on the local interspace brightness estimate. Their final weights turn these into one soft vote: black is uninformative, dark gray is evidence for aeration, middle-to-light gray is evidence for opacity, and very bright tissue is again relatively uninformative.
- **6–7:** Two thresholds on smoothed local brightness, giving a capped bright-tissue reference. This offsets some of the opacity vote when the whole exposure is light.
- **8–15:** Four pairs measuring directed edge strength. Each favors an edge that continues along its direction over one with equally strong crosswise variation. The second channel in each pair caps the vote so that a single sharp outline cannot contribute in proportion to its full contrast.
- **16–23:** Four pairs measuring wider bright ridges and dark interspaces. These compare a line of samples with samples on its flanks. This measures rib-scale alternation rather than just sharp edges.
- **24–25 and 26–27:** Capped measures of fine spot contrast and thin horizontal stripe contrast, respectively. I give these smaller negative weights: fine detail alone does not imply a clear lung.
- **28–29:** Broader light and dark mottling, discounting responses explained by fine spots or sharp edges. These get a small positive vote.
- **30–31:** A capped joint vote for elevated interspace brightness *with weak edges*. Excess brightness suppresses this response so it is less easily triggered by solid white anatomy.

**Readout and bias.** I use rows 1 and 2 of the grid. The inner columns cover substantial lung but include the mediastinum; the outer columns include useful peripheral lung and ribs but also chest wall and background. I use all four, giving less opacity weight to row 2, column 2 because of the heart. For the exposure reference I use only the inner columns. Rows 0 and 3 have zero weight because the amount of neck, abdomen, and padding there varies appreciably. I set the bias by specifying a hypothetical borderline feature profile and subtracting its score, not by estimating a cutoff from the examples. The profile and its units are in the file.

My untested AUROC prediction is **0.75 on held-out same-source images and 0.65 at a different hospital**. Exposure processing and sharpness are my biggest concerns: both can change the two principal cues without a change in disease.

```python
# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return fixed cross-correlation kernels and a fixed spatial readout."""
    w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    u = np.zeros((32, 16, 3, 3), dtype=np.float64)
    d = np.zeros(32, dtype=np.float64)
    v = np.zeros((32, 4, 4), dtype=np.float64)

    def unit(k):
        return k / k.sum()

    def contrast(a, z):
        # Difference with unit positive mass, unit negative mass, zero DC.
        k = unit(a) - unit(z)
        return k / np.maximum(k, 0.0).sum()

    y, x = np.mgrid[-2:3, -2:3]
    r2 = x*x + y*y
    smooth = unit(np.exp(-r2 / (2.0 * 1.05**2)))

    w[0, 0] = smooth
    w[1, 0] = -smooth
    b[1] = 1.0
    w[2, 0] = smooth
    b[2] = -0.64
    w[3, 0] = -smooth
    b[3] = 0.14

    # Angles describe the line tangent, in coordinates with y down.
    angles = (0.0, -math.pi/4, math.pi/4, math.pi/2)
    for j, theta in enumerate(angles):
        t = x*math.cos(theta) + y*math.sin(theta)
        n = -x*math.sin(theta) + y*math.cos(theta)
        k = n * np.exp(-0.5*((n/1.12)**2 + (t/1.6)**2))
        k /= np.maximum(k, 0.0).sum()
        w[4+2*j, 0] = k
        w[5+2*j, 0] = -k

    spot = contrast(np.exp(-r2/(2*0.72**2)), np.exp(-r2/(2*1.7**2)))
    stripe = contrast(
        np.exp(-0.5*((x/1.6)**2 + (y/0.70)**2)),
        np.exp(-0.5*((x/1.6)**2 + (y/1.85)**2)),
    )
    w[12, 0], w[13, 0] = spot, -spot
    w[14, 0], w[15, 0] = stripe, -stripe

    # All readout masks sum to one, so gains below multiply regional means.
    lung = unit(np.array([
        [0,    0,    0,    0],
        [0.64, 1.00, 0.96, 0.64],
        [0.86, 1.06, 0.65, 0.88],
        [0,    0,    0,    0],
    ]))
    ribs = unit(np.array([
        [0,    0,    0,    0],
        [0.86, 1.00, 0.98, 0.86],
        [1.00, 1.00, 0.70, 1.00],
        [0,    0,    0,    0],
    ]))
    reference = unit(np.array([
        [0, 0,    0,    0],
        [0, 0.85, 0.95, 0],
        [0, 1.00, 1.20, 0],
        [0, 0,    0,    0],
    ]))

    blur = np.outer([0.25, 0.50, 0.25], [0.25, 0.50, 0.25])
    center = np.zeros((3, 3))
    center[1, 1] = 1.0

    def gate(c, strength=1.0):
        u[c, 2] -= strength * blur
        u[c, 3] -= 1.5 * strength * blur

    def cap_pair(c, cap, gain, mask):
        # ReLU(z) - ReLU(z-cap) clips to [0,cap]. Both hinges
        # select the same maximum z in the following max-pool.
        u[c+1] = u[c]
        d[c+1] = d[c] - cap
        v[c] = gain * mask
        v[c+1] = -gain * mask

    # Piecewise-linear vote on 1 - local average of pooled inverse light.
    # The slope changes are the coefficients of the ReLU hinge basis.
    knots = np.array([0.04, 0.16, 0.31, 0.52, 0.66, 0.82])
    votes = np.array([0.0, -1.0, -1.0, 0.90, 0.65, 0.0])
    slopes = np.r_[0.0, np.diff(votes)/np.diff(knots), 0.0]
    for c, knot in enumerate(knots):
        u[c, 1] = -blur
        d[c] = 1.0 - knot
        v[c] = (slopes[c+1] - slopes[c]) * lung

    u[6, 0] = blur
    d[6] = -0.54
    cap_pair(6, 0.28, -1.6, reference)

    yy, xx = np.mgrid[-1:2, -1:2]
    orthogonal = (3, 2, 1, 0)
    direction_gain = (0.42, 0.27, 0.27, 0.04)
    for j, theta in enumerate(angles):
        t = xx*math.cos(theta) + yy*math.sin(theta)
        n = -xx*math.sin(theta) + yy*math.cos(theta)
        along = np.exp(-0.5*(t/1.15)**2)
        on_line = np.abs(n) < 0.30
        line = unit(along * on_line)
        flank = unit(along * (~on_line))

        # Edge evidence consistent along a short line, in either polarity.
        c = 8 + 2*j
        p = 4 + 2*j
        q = 4 + 2*orthogonal[j]
        for offset in (0, 1):
            u[c, p+offset] += line
            u[c, q+offset] -= 0.55*line
        gate(c, 0.9)
        cap_pair(c, 0.105, -13.0*direction_gain[j], ribs)

        # Broader band contrast, using the midpoint of the local light
        # maximum and minimum. The constant in this midpoint cancels
        # against the zero-sum line-minus-flank stencil in the interior.
        k = line - flank
        for i, sign in enumerate((1.0, -1.0)):
            c = 16 + 2*j + i
            u[c, 0] = 0.5*sign*k
            u[c, 1] = -0.5*sign*k
            gate(c, 1.15)
            v[c] = -8.0*direction_gain[j]*ribs

    for c, src in ((24, 12), (26, 14)):
        u[c, src] = blur
        u[c, src+1] = blur
        gate(c, 0.95)
        cap_pair(c, 0.095, -4.0, ribs)

    ring = unit(np.ones((3, 3)) - center)
    for c, sign in ((28, 1.0), (29, -1.0)):
        k = sign*(center - ring)
        u[c, 0] = 0.5*k
        u[c, 1] = -0.5*k
        for p in range(4, 12):
            u[c, p] -= (0.32/4.0)*blur
        u[c, 12] -= 0.45*blur
        u[c, 13] -= 0.45*blur
        gate(c, 1.0)
        v[c] = 4.0*lung

    # Mid-gray or lighter interspaces without much directional modulation.
    u[30, 1] = -blur
    d[30] = 1.0 - 0.39
    for p in range(4, 12):
        u[30, p] -= (1.3/4.0)*blur
    gate(30, 3.0)
    cap_pair(30, 0.13, 3.6, lung)

    # Hypothetical decision boundary, in normalized feature units.
    # First term: neutral gray-level vote. Other values denote regional
    # mean contrast/excess, with directional banks averaged by their gains
    # and complementary ridge/valley polarities summed.
    borderline = (
        0.0
        - 1.6*0.055
        - 13.0*0.018
        - 8.0*0.024
        - 4.0*0.009
        - 4.0*0.014
        + 4.0*0.005
        + 3.6*0.034
    )
    logit_scale = 3.0
    return {
        "conv1.weight": w.astype(np.float32),
        "conv1.bias": b.astype(np.float32),
        "conv2.weight": u.astype(np.float32),
        "conv2.bias": d.astype(np.float32),
        "fc.weight": (logit_scale*v).reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([-logit_scale*borderline], dtype=np.float32),
    }
```