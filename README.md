# Can an LLM Write a Medical Classifier's Weights?

[![arXiv](https://img.shields.io/badge/arXiv-2612.08165-b31b1b.svg)](https://arxiv.org/abs/2612.08165)

Code, prompts, full LLM transcripts, weight files and results for the paper

> M. Hindi, K. AlHassani, A. AlKaabi, F. Alnajjar, S. Bouktif. *Can an LLM Write a Medical Classifier's Weights? A Controlled Test of Weight-Space Programming on Pediatric Chest X-rays.* arXiv:2612.08165, 2026. [arxiv.org/abs/2612.08165](https://arxiv.org/abs/2612.08165)

An LLM (GPT-6 / GPT-6.2 Astra; one run with Claude Fable 5.2) writes or edits the weights of a pneumonia classifier for pediatric chest X-rays **by reasoning alone**: no gradient descent, no tools, no code execution. We test what the LLM needs (zero-shot, example images, practice scores, a per-channel report) and compare every result with matched random search, a mechanical selection rule, fixed filter banks, data-matched and full gradient training.

**Main findings.** With feedback, the LLM-written 5,569-parameter CNN reaches test AUROC 0.847 ± 0.015 (GPT-6.2, 3 runs), above matched random search and above the same CNN trained on the same 782 practice images (0.734), but below full training (0.882) and a textbook edge-filter bank read out by a selection rule (0.893). On a fine-tuned ResNet-50, editing the last layer with a feature report improved the network in every run (0.965 → 0.978 ± 0.004), while re-training that layer on the same images reached 0.982.

## Repository layout

| Path | Contents |
|---|---|
| `src/cxr/` | Python package: data preparation, the `WrittenCNN` architecture, scoring, rivals, API runner |
| `scripts/` | One-command pipelines (see *Reproduce*) |
| `astra/` | The prompts (identical for every LLM) and the GPT-6 Astra chat runs: transcripts, every weight file written, practice logs ([README](astra/README.md)) |
| `fable/` | The Claude Fable 5.2 run ([README](fable/README.md)) |
| `results/` | Test results of the GPT-6 chat runs and all baselines (`*.json` / `*.md`) |
| `results/api_gpt62/` | GPT-6.2 Astra API runs (3 per condition): scores, and in `api_runs/<C>_r<n>/` the full transcript, final weights and `run.json` (model ID, tokens, time) |
| `results/review/` | Additional checks: shortcuts, filter banks, data-matched training, probes, no-padding, paired bootstraps |
| `results/retrain/` | Scores of the fine-tuned ResNet-50 checkpoint used by the E/H runs |
| `data/` | Patient-grouped split (`index.csv`), data audit, download record. Images are **not** included. |
| `paper/` | LaTeX source (Springer LNCS), figures, PDF |

## Where each number in the paper comes from

| Paper | Files |
|---|---|
| Table 2, Fig. 2: conditions A–F | GPT-6: `results/written__astra-{zeroshot,examples,practice,examples-practice,diagnose-r1..3}.json`; GPT-6.2: `results/api_gpt62/written__astra-*-api_r{1,2,3}.json`; Fable: `results/written__fable-diagnose-r1.json` |
| Matched random search | `results/written__search{4,5,10,11}.json` |
| Trained / untrained CNN | `results/writtencnn__abl-none__frac-1__seed-{42,43}.json`, `results/written__untrained-seed{42,43}.json` |
| Table 3: non-LLM rivals | `results/review/checks_filterbank.md`, `checks_shortcuts.md`, `writtencnn__*__practicepool.json` (data-matched CNN) |
| Table 4, Fig. 3: G, E, H | GPT-6: `results/head_resnet50.*`, `edit_resnet50.*`, `edit_resnet50_H.*`; GPT-6.2: `results/api_gpt62/{head,edit}_resnet50*_api_r*.*`; probes and bootstraps: `results/review/checks_probe782.md`, `checks_bootstrap.md` |
| Shortcut check | `results/review/checks_shortcuts.md`, `checks_nopad.md`, `writtencnn__*__stretch.json` |

## Reproduce

Requirements: Python ≥ 3.10, a GPU (we used a Kaggle T4), and for new LLM runs an OpenAI API key. Everything is run from the repository root with `PYTHONPATH=src`.

```bash
git clone https://github.com/mahdhindi/llm-written-cxr-weights && cd llm-written-cxr-weights
pip install -r requirements.txt
export PYTHONPATH=src
```

**1. Data.** Download the Kermany pediatric chest X-ray dataset ([Kaggle mirror](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), CC BY 4.0; upstream [Mendeley Data v2](https://doi.org/10.17632/rscbjbr9sj.2)) and point `RAW` at it, or let the script fetch it (needs Kaggle credentials):

```bash
python scripts/download_data.py kaggle          # or: export RAW=/path/to/chest_xray
```

The first pipeline call builds the patient-grouped split and the 224 × 224 image cache (duplicates removed). The official test folder (618 unique images) is never used for training or for any practice feedback, with one stated exception: E and H (see *Notes on reproducibility*).

**2. Baselines and scoring of the GPT-6 chat runs** (~10 min):

```bash
FINAL=1 bash scripts/run_written.sh
```

**3. Additional checks** (filter banks, data-matched CNN, shortcuts, no padding, probes, bootstraps; no LLM; ~40 min on a T4):

```bash
bash scripts/run_review.sh
```

**4. New LLM runs through the API** (A, B, C, D, E, G, H × 3 runs; F with `CONDITIONS="F"`). About 6 h and ~15 M input tokens for all 24 runs:

```bash
export OPENAI_API_KEY=...            # never commit it
export ASTRA_MODEL=gpt-6.2-astra
bash scripts/run_api_repeats.sh       # or e.g. CONDITIONS="F" RUNS="1 2 3" bash scripts/run_api_repeats.sh
```

Each run resends the full conversation every call, logs the model ID and tokens, and scores the final weights once on the test folder. Finished runs are skipped, so the script can be re-run after an interruption.

**Other models (journal version).** The same runner drives Claude, Gemini and open-weight models via OpenRouter; each model's runs go to `api_runs/<tag>/` and its results get the tag in their labels:

```bash
PROVIDER=anthropic  MODEL=claude-fable-5-2         TAG=fable52 ANTHROPIC_API_KEY=...  bash scripts/run_api_repeats.sh
PROVIDER=google     MODEL=gemini-4-carbon           TAG=gemini4 GEMINI_API_KEY=...     bash scripts/run_api_repeats.sh
PROVIDER=openrouter MODEL=moonshotai/kimi-k3.1-pro TAG=kimi31  OPENROUTER_API_KEY=... bash scripts/run_api_repeats.sh
```

On Kaggle, paste `scripts/kaggle_cell_models.py` into a cell and set `WHICH`.

**External validation (journal version).** Every final network above, unchanged, scored on the RSNA Pneumonia Detection Challenge images (adults; "Lung Opacity" vs "Normal"), with the same rivals fitted on Kermany only: `python -m cxr.external prepare --rsna <folder>`, then `score` and `bootstrap`. On Kaggle: `scripts/kaggle_cell_external.py`.

**Condition R (journal version).** The LLM writes only the readout (256 weights + bias) on the 16 fixed filters of the edge-filter rival, with F's practice budget and a per-filter report (`src/cxr/readout.py`, `astra/PROMPT_R_readout.md`); runs are in `results/api_readout/`. On Kaggle: `scripts/kaggle_cell_readout.py`.

**On Kaggle:** create a notebook with GPU T4, add the dataset `paultimothymooney/chest-xray-pneumonia` as input, add `OPENAI_API_KEY` under *Add-ons → Secrets*, then:

```python
!git clone -q https://github.com/mahdhindi/llm-written-cxr-weights /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -q -r requirements.txt
import os, glob
from kaggle_secrets import UserSecretsClient
raw = [p for p in glob.glob("/kaggle/input/**/PNEUMONIA", recursive=True) if "/notebooks/" not in p][0]
os.environ.update(PYTHONPATH="src", RAW=raw.split("/chest_xray")[0],
                  ASTRA_MODEL="gpt-6.2-astra",
                  OPENAI_API_KEY=UserSecretsClient().get_secret("OPENAI_API_KEY"))
!bash scripts/run_review.sh && bash scripts/run_api_repeats.sh
```

Use *Save Version → Save & Run All* so the run continues with the browser closed.

**Score a single weight file:** `python -m cxr.written evaluate --weights astra/weights_zeroshot.py --label my-test`.

**Figures:** `python src/cxr/figure_ladder_both.py` and `python src/cxr/figure_resnet.py` (write to `paper/figures/`).

## Notes on reproducibility

- LLM outputs vary between runs; this is why every condition was repeated three times through the API with fixed settings. Exact model IDs and token counts are in each `run.json`.
- **E and H use half of the test folder for feedback, by design.** The fine-tuned ResNet-50 is near-perfect on our validation set (AUROC 0.9995), so feedback there would show nothing to fix. E and H therefore take feedback from one half of the test folder (306 images, 213 children) and are scored on the other half (312 images, 213 different children). The halves are split **by patient** (`cxr.edit.pools`, seed 0): no child appears in both. Their numbers measure adapting a trained network to the test-site distribution with 306 labelled images, and are compared only with rivals that use the same 306 images (re-trained last layer, threshold shift). They are not comparable to the full-test-folder numbers of A–G.

## Use of AI tools

The pipeline, analysis code and paper drafts were prepared with the help of Claude (Anthropic). All experimental results come from the code and transcripts in this repository.

## Citation

```bibtex
@misc{hindi2026llmweights,
  title         = {Can an {LLM} Write a Medical Classifier's Weights? A Controlled Test of Weight-Space Programming on Pediatric Chest X-rays},
  author        = {Hindi, Mahd and AlHassani, Khaled and AlKaabi, Abdulla and Alnajjar, Fady and Bouktif, Salah},
  year          = {2026},
  eprint        = {2612.08165},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.08165}
}
```

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (Kermany et al., 2018), not redistributed here.
