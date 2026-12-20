# Astra prompts and GPT-6 chat runs

**Prompts** (used unchanged by the GPT-6 chat runs, the GPT-6.2 API runs and the Fable run; none names the dataset):

| Condition | Prompt |
|---|---|
| A zero-shot | `PROMPT_A_zero_shot.md` |
| B practice scores | `PROMPT_B_practice.md` + prompt A (`PROMPT_B_full_paste.txt` is the pasted whole) |
| C 16 example images | `PROMPT_C_examples.md` |
| D images + practice | `PROMPT_D_examples_practice.md` |
| F + channel report | `PROMPT_F_diagnostics.md` |
| G write a ResNet-50 last layer | `PROMPT_G_resnet_head.md` |
| E edit a fine-tuned ResNet-50 last layer (scores only) | `PROMPT_E_edit.md` |
| H edit, + feature report | `PROMPT_H_edit_report.md` |
| R readout only, on 16 fixed filters (journal version) | `PROMPT_R_readout.md` |

Only the text below each prompt file's marker line is sent to the LLM.

**GPT-6 Astra chat runs** (one chat per run; transcripts are exactly as exchanged):

| Condition | Transcript | Weight files | Practice log |
|---|---|---|---|
| A | `transcript_A.md` | `weights_zeroshot.py` | none |
| B | `transcript_B.md` | `practice/`, `weights_practice_final.py` | `practice_log.jsonl` |
| C | `transcript_C.md` | `weights_examples.py` | none |
| D | `transcript_D.md` | `practice_D/`, `weights_examples_practice_final.py` | `practice_log_D.jsonl` |
| F runs 1–3 | `transcript_F1..3.md` | `practice_F1..3/` (final: `weights_diag_final.py`) | `practice_log_F1..3.jsonl` |
| G | `transcript_G1.md` | `head/` (final: `head_final.py`) | `practice_log_G1.jsonl` |
| E | `edit/transcript_E.md` | `edit/` (final: `edit_final.py`) | `edit/practice_log_E.jsonl` |
| H | `transcript_H1.md` | `edit_h/` (final: `edit_final.py`; `pass_*_output.txt` = feedback shown) | `practice_log_H.jsonl` |

The GPT-6.2 API runs are in `../results/api_gpt62/api_runs/<condition>_r<run>/`.
Some transcripts mention the course project this work started from; they are kept unedited.
