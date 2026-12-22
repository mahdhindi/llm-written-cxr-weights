# Do the LLMs' explanations of their filters match the weights?

Frozen rules (committed before coding) and the post-hoc revision (two rule defects fixed; sensitivity only).

| model            |   filters |   type agrees (frozen) |   type agrees (revised) |   orientation claims |   orientation agrees |   orientation agrees (revised) |
|:-----------------|----------:|-----------------------:|------------------------:|---------------------:|---------------------:|-------------------------------:|
| Claude Fable 5.2 |        48 |                     47 |                      47 |                   22 |                   22 |                             22 |
| GPT-6 (chat)     |        48 |                     48 |                      48 |                   23 |                   23 |                             23 |
| GPT-6.2          |        48 |                     46 |                      48 |                   23 |                   23 |                             23 |
| Kimi K3.1 Pro    |        48 |                     38 |                      48 |                   16 |                   16 |                             16 |

## Filters whose stated type differs from the measured type (frozen rules)

| model            |   run |   filter | quote                                            | stated_type   | measured_type   | measured_type_revised   |
|:-----------------|------:|---------:|:-------------------------------------------------|:--------------|:----------------|:------------------------|
| Claude Fable 5.2 |     1 |       14 | thin bright ridge at rib width (centre-surround) | line          | blob            | blob                    |
| Kimi K3.1 Pro    |     1 |       12 | fine center-surround residual                    | blob          | brightness      | blob                    |
| Kimi K3.1 Pro    |     1 |       13 | fine center-surround residual, opposite sign     | blob          | brightness      | blob                    |
| GPT-6.2          |     2 |       14 | fine bright detail against a surrounding ring    | blob          | brightness      | blob                    |
| GPT-6.2          |     2 |       15 | fine dark detail against a surrounding ring      | blob          | brightness      | blob                    |
| Kimi K3.1 Pro    |     2 |        1 | positive fine centre-surround residual           | blob          | brightness      | blob                    |
| Kimi K3.1 Pro    |     2 |        2 | negative fine centre-surround residual           | blob          | brightness      | blob                    |
| Kimi K3.1 Pro    |     2 |        7 | positive diagonal derivative                     | edge          | blob            | edge                    |
| Kimi K3.1 Pro    |     2 |        8 | negative diagonal derivative                     | edge          | blob            | edge                    |
| Kimi K3.1 Pro    |     2 |        9 | positive diagonal derivative (other)             | edge          | blob            | edge                    |
| Kimi K3.1 Pro    |     2 |       10 | negative diagonal derivative (other)             | edge          | blob            | edge                    |
| Kimi K3.1 Pro    |     3 |        7 | diagonal derivative                              | edge          | blob            | edge                    |
| Kimi K3.1 Pro    |     3 |        8 | diagonal derivative, opposite sign               | edge          | blob            | edge                    |

## Stated channel and cell importance against measured

| model            |   run |   channels voted |   channel rho (stated vote vs AUROC drop) |   channels for 80% of drop |   top channel |   top channel drop | cell rho Kermany    |   border share Kermany |   AUROC Kermany | cell rho RSNA          |   border share RSNA |   AUROC RSNA |
|:-----------------|------:|-----------------:|------------------------------------------:|---------------------------:|--------------:|-------------------:|:--------------------|-----------------------:|----------------:|:-----------------------|--------------------:|-------------:|
| Claude Fable 5.2 |     1 |               18 |                                     0.046 |                         10 |            11 |              0.018 | 0.8891082296701424  |                  0.607 |           0.848 | 0.8648735930862883     |               0.665 |        0.77  |
| Claude Fable 5.2 |     2 |               18 |                                     0.255 |                          9 |            10 |              0.01  | 0.9763216726357223  |                  0.347 |           0.882 | 0.9627616494046706     |               0.295 |        0.809 |
| Claude Fable 5.2 |     3 |               22 |                                    -0.356 |                          9 |            15 |              0.003 | 0.9655203147214557  |                  0.384 |           0.846 | 0.9941158641121609     |               0.298 |        0.751 |
| GPT-6 (chat)     |     1 |                7 |                                     0.359 |                          2 |            15 |              0.012 | 0.9275204136012634  |                  0.456 |           0.876 | 0.9275204136012634     |               0.508 |        0.706 |
| GPT-6 (chat)     |     2 |                3 |                                    -0.866 |                          2 |            27 |              0.004 | uniform             |                  0.787 |           0.865 | uniform                |               0.795 |        0.75  |
| GPT-6 (chat)     |     3 |                1 |                                   nan     |                          1 |            12 |              0.338 | uniform             |                  0.753 |           0.838 | uniform                |               0.792 |        0.699 |
| GPT-6.2          |     1 |               32 |                                     0.373 |                         14 |            31 |              0.016 | 0.7890471402312755  |                  0.523 |           0.831 | 0.5676384323321041     |               0.635 |        0.708 |
| GPT-6.2          |     2 |               13 |                                     0.028 |                          4 |             7 |              0.011 | 0.22586660134680578 |                  0.868 |           0.853 | 0.24667010410243265    |               0.867 |        0.759 |
| GPT-6.2          |     3 |               19 |                                    -0.012 |                          7 |            28 |              0.015 | 0.5436384397591361  |                  0.779 |           0.858 | -0.0015895860811670642 |               0.801 |        0.738 |
| Kimi K3.1 Pro    |     1 |                4 |                                     0.8   |                          2 |            12 |              0.032 | uniform             |                  0.647 |           0.828 | uniform                |               0.765 |        0.685 |
| Kimi K3.1 Pro    |     2 |               12 |                                     0.169 |                          7 |            12 |              0.006 | uniform             |                  0.718 |           0.831 | uniform                |               0.776 |        0.672 |
| Kimi K3.1 Pro    |     3 |                2 |                                   nan     |                          2 |            31 |              0.006 | 0.9216353751380653  |                  0.531 |           0.88  | 0.5457051563317492     |               0.645 |        0.69  |
