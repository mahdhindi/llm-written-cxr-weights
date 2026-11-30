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

```python
# weights_examples.py
#
# The ribs are conspicuous in the normal examples: in 04 and 05, for
# instance, I can follow a light rib across a darker intercostal space.
# In 03 and 10 there are areas where the lung looks gray even *between*
# ribs, and that pattern is harder to follow. But brightness alone looks
# unreliable: 09 has quite dark lung, and 14 has fairly prominent markings
# despite its normal label. I use two main cues: loss of dark lung and loss
# of distinct rib contours. Neither is specific to pneumonia.
#
# conv1, in channel order:
#   0,1: a smoothed brightness and its complement. After max pooling, these
#        give access to both the lighter and darker samples in a small area.
#   2,3: the two polarities of an edge with a horizontal tangent.
#   4,5: the same for a tangent sloping down to the right.
#   6,7: the same for a tangent sloping up to the right.
#   8,9: the same for a vertical tangent.
#   10-13: a thin light line against its two flanks, in those four orders
#          of orientation. Unlike an edge, a line can have nearly equal
#          brightness on its two sides.
#   14,15: small light and dark spots, measured against a blurred surround.
#
# conv2:
#   0-3 measure brightness above four successive cutoffs. The final layer
#       subtracts pairs to get a soft "not black" indicator and a brightness
#       ramp that stops increasing in very white tissue.
#   4-7 look for wider light bands in the smoothed image, one per direction.
#   8-15 look for edges that persist along their tangent, counting either
#       polarity. Each direction uses two cutoffs; their difference limits
#       how much credit a single very strong edge can get.
#   16-23 use the same paired-cutoff scheme for ribs: a thin bright crest
#       plus a rising edge on one flank and a falling edge on the other.
#   24-25 measure spot detail left over after discounting oriented edges.
#       This is a weak positive cue for mottling, not a general preference
#       for sharper films.
#   26-27 measure a "veil": elevated brightness that is *not* accompanied
#       by strong contours. Again the response is capped.
#   28-31 measure how much an edge in each direction stands out from edges
#       in the crossing direction. A distinct arc should score more highly
#       than equally strong but disorganized texture.
#
# Readout: for brightness and veil I emphasize the inner columns of rows
# 1 and 2, including both hila, but also count the outer parts of those
# rows. The not-black indicator gives dark but exposed lung a negative
# contribution without giving black padding the same vote. For ribs I give
# more relative weight to the outer columns, where there is less heart
# overlap. Rib evidence counts against pneumonia, particularly for the
# three nonvertical directions. I use the inner cells of rows 0 and 3 as
# partial references: a bright lung means more if the *whole film* isn't
# bright, and a blurred lung means less if everything is blurred. These
# cells are only rough references because of padding and anatomy.
#
# Bias: I chose an approximate neutral point in units of input contrast.
# It allows the lung brightness measures to fall a few hundredths below
# their references and allows modest, nonzero rib responses in a borderline
# film. The final gain changes the logit scale, not this decision point.
# This is a guess, not a calibrated probability or a clinical detector.
#
# My AUROC guesses are 0.76 on held-out films from the example source and
# 0.65 at another hospital. I have low confidence in particular in the
# latter: rib visibility also depends on exposure, processing, and age.

import numpy as np
import math


def make_weights():
    """Return the six fixed PyTorch parameter arrays in float32."""
    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    w2 = np.zeros((32, 16, 3, 3))
    b2 = np.zeros(32)
    read = np.zeros((32, 4, 4))

    def unit(a):
        return a / a.sum()

    def contrast(a):
        # Zero DC; a unit step perfectly separating the lobes gives 1.
        d = a - a.mean()
        return d / np.maximum(d, 0.0).sum()

    def coords(radius):
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        return y, x

    def axes(y, x, deg):
        a = math.radians(deg)
        t = x * math.cos(a) + y * math.sin(a)
        n = y * math.cos(a) - x * math.sin(a)
        return t, n

    def gauss(z, s):
        return np.exp(-0.5 * (z / s) ** 2)

    y, x = coords(2)
    rr = x * x + y * y
    lp = unit(np.exp(-rr / (2.0 * 1.18 ** 2)))
    w1[0, 0] = lp
    w1[1, 0] = -lp
    b1[1] = 1
    directions = (0, 37, -37, 90)
    for i, deg in enumerate(directions):
        t, n = axes(y, x, deg)
        window = gauss(t, 1.9)
        deriv = contrast(n * gauss(n, 1.15) * window)
        w1[2 + 2*i, 0] = deriv
        w1[3 + 2*i, 0] = -deriv
        crest = unit(window * gauss(n, 0.60))
        surround = unit(window * gauss(n, 1.65))
        w1[10 + i, 0] = contrast(crest - surround)
    spot = contrast(unit(np.exp(-rr / (2 * 0.64 ** 2))) -
                    unit(np.exp(-rr / (2 * 1.60 ** 2))))
    w1[14, 0] = spot
    w1[15, 0] = -spot

    y, x = coords(1)
    blur = unit(np.array([[1., 2., 1.],
                          [2., 4., 2.],
                          [1., 2., 1.]]))
    # L = 0.5 + U*h, midway between a dark local sample and a
    # neighborhood average of light samples. * denotes cross-correlation.
    U = np.zeros((16, 3, 3))
    U[1, 1, 1] = -0.5
    U[0] = 0.5 * blur
    for k, cut in enumerate((0.04, 0.16, 0.23, 0.59)):
        w2[k] = U
        b2[k] = 0.5 - cut

    def pair(k, kernel, intercept, start, width):
        # relu(z-start) - relu(z-start-width) is a clipped ramp.
        # Since each term is monotone in z, this also works with the
        # intervening spatial max pool, before spatial averaging.
        w2[k] = kernel
        w2[k+1] = kernel
        b2[k] = intercept - start
        b2[k+1] = intercept - start - width

    E = np.zeros((4, 16, 3, 3))
    for i, deg in enumerate(directions):
        t, n = axes(y, x, deg)
        along = gauss(t, 1.0)
        strip = unit(along * gauss(n, 0.40))
        flanks = unit(along * gauss(n, 1.45))
        w2[4+i, 0] = contrast(strip - flanks)
        b2[4+i] = -0.014

        rising = 2 + 2*i
        falling = rising + 1
        E[i, rising] = strip
        E[i, falling] = strip
        # Demand a little more edge contrast in brighter regions.
        pair(8+2*i, E[i] - 0.035*U, -0.035*0.5, 0.010, 0.140)

        ridge = np.zeros_like(U)
        ridge[10+i] = 0.48 * strip
        ridge[rising] = 0.26 * unit(along * gauss(n + 0.82, 0.48))
        ridge[falling] = 0.26 * unit(along * gauss(n - 0.82, 0.48))
        pair(16+2*i, ridge - 0.020*U, -0.020*0.5, 0.009, 0.120)

    mean_edge = E.mean(axis=0)
    irregular = -0.32 * mean_edge
    irregular[14] += blur
    irregular[15] += blur
    pair(24, irregular, 0.0, 0.007, 0.085)
    pair(26, U - 1.20*mean_edge, 0.5, 0.24, 0.30)
    for i, crossing in enumerate((3, 2, 1, 0)):
        w2[28+i] = E[i] - 0.70 * E[crossing]
        b2[28+i] = -0.013

    lung = unit(np.array([[0, 0, 0, 0],
                          [.48, 1., 1., .48],
                          [.75, 1., .88, .75],
                          [0, 0, 0, 0]]))
    ribs = unit(np.array([[0, 0, 0, 0],
                          [.82, 1., 1., .82],
                          [1., .88, .78, 1.],
                          [0, 0, 0, 0]]))
    ref = unit(np.array([[0, .65, .65, 0],
                         [0, 0, 0, 0],
                         [0, 0, 0, 0],
                         [0, 1., 1., 0]]))
    density_map = 1.05 * (lung - 0.72*ref)
    veil_map = 0.65 * (lung - 0.72*ref)
    edge_map = ribs - 0.25*ref

    def difference(k, grid):
        read[k] += grid
        read[k+1] -= grid

    difference(0, -(0.13*density_map + 0.105*veil_map) / (0.16 - 0.04))
    difference(2, density_map)
    difference(26, veil_map)
    for i, share in enumerate((0.36, 0.27, 0.27, 0.10)):
        grid = share * edge_map
        read[4+i] -= 0.90 * grid
        difference(8+2*i, -2.15 * grid)
        difference(16+2*i, -1.65 * grid)
        read[28+i] -= 0.75 * grid
    difference(24, 0.75 * (lung - 0.22*ref))

    # Hypothesized borderline values after spatial reference subtraction:
    # density -0.035, veil -0.025; broad band, edge, ridge, directional
    # dominance and irregular detail 0.015, 0.022, 0.015, 0.010, 0.006.
    offset = (1.05*0.035 + 0.65*0.025 + 0.90*0.015 + 2.15*0.022
              + 1.65*0.015 + 0.75*0.010 - 0.75*0.006)
    gain = 14.0
    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": (gain * read.reshape(1, 512)).astype(np.float32),
        "fc.bias": np.array([gain * offset], dtype=np.float32),
    }
```