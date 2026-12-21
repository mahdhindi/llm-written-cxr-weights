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
