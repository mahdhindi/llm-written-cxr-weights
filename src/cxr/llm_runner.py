"""Run one condition end to end through the LLM's API (repeat runs requested in review).

The loop does what we did by hand in the chat runs: send the prompt (and attachments), run every
"PRACTICE PASS" file the model sends with the same practice commands as the notebook, paste the full
output back, and stop at "FINAL". The FINAL file is then scored once on the test set by the same
evaluate command as before. Nothing about the conditions changes; only the transport does.

  export OPENAI_API_KEY=...                 # in Colab: from the Secrets panel
  export ASTRA_MODEL=<exact API model id>   # e.g. the id shown on the provider's model page
  python -m cxr.llm_runner --condition B --run 1
  python -m cxr.llm_runner --condition G --run 2 --effort high

Everything is written to api_runs/<condition>_r<run>/: the transcript, every file the model sent, every
practice output, and run.json with the model id the API reports, the settings, the token usage of
every call and the wall-clock time. Test scores go to results/ under labels ending in _api_r<run>.

Deviation from the chat runs (documented in run.json): when a practice output is longer than
--keep_chars, older outputs in the history are shortened to their first --head_lines lines, so the
long 2,048-row feature reports of G/H fit in the context window. The newest output is always sent in full.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PY = [sys.executable, "-m"]
ENV = dict(os.environ, PYTHONPATH="src:" + os.environ.get("PYTHONPATH", ""))
A_BODY_START = "You will write, by hand"


def body(path):
    """Everything below the first line that is exactly '---' (the part pasted into the chat)."""
    lines = Path(path).read_text().splitlines()
    i = lines.index("---")
    return "\n".join(lines[i + 1:]).strip()


def sh(args):
    r = subprocess.run(PY + args, capture_output=True, text=True, env=ENV)
    return (r.stdout + (("\n" + r.stderr[-3000:]) if r.returncode else "")).strip()


def examples():
    d = Path("astra/examples")
    files = sorted(d.glob("example_*.png")) + [d / "examples_contact_sheet.png"]
    if not files or not files[-1].exists():
        print(sh(["cxr.examples", "--n_per_class", "8", "--out", "astra/examples"]))
        files = sorted(d.glob("example_*.png")) + [d / "examples_contact_sheet.png"]
    return files


def setup(cond, out, need_pass0=True):
    """Returns (first message text, image files, kind, required function, practice(cmd builder), evaluate(cmd))."""
    log = str(out / "practice_log.jsonl")
    tag = f"api_r{out.name.split('_r')[-1]}"
    if cond in "ABCDF":
        req = "make_weights"
        def practice(f, diag=(cond == "F")):
            chk = sh(["cxr.written", "check", "--weights", f])
            return chk + "\n" + sh(["cxr.written", "practice", "--weights", f, "--log", log, "--rotate", "--per_image",
                                    "--budget", "20"] + (["--diagnose"] if diag else []))
        label = {"A": "zeroshot", "B": "practice", "C": "examples", "D": "examples-practice", "F": "diagnose"}[cond]
        def evaluate(f):
            return [["cxr.written", "evaluate", "--weights", f, "--label", f"astra-{label}-{tag}", "--log", log, "--llm", "Astra-API"]]
        text = {"A": body("astra/PROMPT_A_zero_shot.md"),
                "B": body("astra/PROMPT_B_practice.md") + "\n\n" + body("astra/PROMPT_A_zero_shot.md")[
                    body("astra/PROMPT_A_zero_shot.md").index(A_BODY_START):],
                "C": body("astra/PROMPT_C_examples.md"), "D": body("astra/PROMPT_D_examples_practice.md"),
                "F": body("astra/PROMPT_F_diagnostics.md")}[cond]
        imgs = examples() if cond in "CDF" else []
        return text, imgs, req, (practice if cond in "BDF" else None), evaluate
    if cond == "G":
        if not Path("astra/head/features.npz").exists():
            print(sh(["cxr.head", "features"]))
        pass0 = sh(["cxr.head", "practice", "--log", log]) if need_pass0 else ""
        def practice(f):
            return sh(["cxr.head", "practice", "--head", f, "--log", log])
        def evaluate(f):
            return [["cxr.head", "evaluate", "--head", f, "--log", log, "--llm", "Astra-API", "--tag", tag]]
        return body("astra/PROMPT_G_resnet_head.md") + "\n\nPASS 0 output:\n\n" + pass0, [], "make_head", practice, evaluate
    if cond in "EH":
        if not Path("astra/edit/features.npz").exists():
            print(sh(["cxr.edit", "features"]))
        rep = ["--report"] if cond == "H" else []
        if need_pass0:
            print(sh(["cxr.edit", "export"]))
        pass0 = sh(["cxr.edit", "practice", "--log", log] + rep) if need_pass0 else ""
        fc = Path("astra/edit/resnet50_fc.txt").read_text() if need_pass0 else ""
        prompt = "astra/PROMPT_H_edit_report.md" if cond == "H" else "astra/PROMPT_E_edit.md"
        def practice(f):
            return sh(["cxr.edit", "practice", "--edit", f, "--log", log] + rep)
        def evaluate(f):
            return [["cxr.edit", "evaluate", "--edit", f, "--log", log, "--llm", "Astra-API", "--tag", f"{cond}_{tag}"]
                    + (["--probe"] if cond == "H" else [])]
        text = (body(prompt) + "\n\nAttached file resnet50_fc.txt:\n\n" + fc + "\n\nPASS 0 output:\n\n" + pass0)
        return text, [], "edit", practice, evaluate
    raise SystemExit(f"unknown condition {cond}")


CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def code_of(reply, required):
    blocks = [b for b in CODE_RE.findall(reply) if f"def {required}" in b]
    return blocks[-1] if blocks else None


def user_msg(text, images=()):
    content = [{"type": "input_text", "text": text}]
    for p in images:
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        content.append({"type": "input_text", "text": f"Attached file: {Path(p).name}"})
        content.append({"type": "input_image", "image_url": f"data:image/png;base64,{b64}"})
    return {"role": "user", "content": content}


def shorten(msg, head_lines):
    t = msg["content"][0]["text"].splitlines()
    msg = dict(msg); msg["content"] = [{"type": "input_text", "text": "\n".join(t[:head_lines]) +
                                        f"\n[... {len(t) - head_lines} more lines of this older output omitted to fit the context; "
                                        "the newest output is always complete ...]"}]
    return msg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=list("ABCDEFGH"))
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--model", default=os.environ.get("ASTRA_MODEL"))
    ap.add_argument("--effort", default="high", help="reasoning effort sent to the API")
    ap.add_argument("--max_output_tokens", type=int, default=128000)
    ap.add_argument("--max_turns", type=int, default=30, help="safety cap on API calls (passes + protocol replies)")
    ap.add_argument("--keep_chars", type=int, default=60000)
    ap.add_argument("--head_lines", type=int, default=40)
    ap.add_argument("--rescore", action="store_true", help="score an existing FINAL file again (no API call)")
    a = ap.parse_args(argv)
    out = Path("api_runs") / f"{a.condition}_r{a.run}"
    if a.rescore:
        run = json.loads((out / "run.json").read_text())
        log = out / "practice_log.jsonl"
        passes = sum(1 for _ in open(log)) if log.exists() else 0
        _, _, _, _, evaluate = setup(a.condition, out, need_pass0=False)
        run["scoring_output"] = [sh(c) for c in evaluate(str(out / "final.py"))]
        for t in run["scoring_output"]:
            print(t)
        if a.condition in "BDF" and passes and not Path(f"results/written__search{passes}.json").exists():
            print(sh(["cxr.written", "search", "--reps", "100", "--passes", str(passes)]))
        run["scoring_ok"] = not any("Traceback" in t or "Error" in t for t in run["scoring_output"])
        (out / "run.json").write_text(json.dumps(run, indent=2))
        print(f"[{out}] rescored: ok={run['scoring_ok']}")
        return
    if not a.model:
        raise SystemExit("set ASTRA_MODEL (the exact API model id) or pass --model")
    from openai import OpenAI
    client = OpenAI()

    if (out / "run.json").exists():
        raise SystemExit(f"{out} already finished; use another --run number")
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("practice_log.jsonl"):
        f.unlink()                                           # a restarted run starts its budget from zero
    text, imgs, req, practice, evaluate = setup(a.condition, out)

    history = [user_msg(text, imgs)]
    transcript = [f"## USER (prompt, {len(imgs)} images attached)\n\n{text}"]
    calls, final_file, t0 = [], None, time.time()
    single = practice is None
    for turn in range(a.max_turns):
        sent = [m if (i == len(history) - 1 or m["role"] != "user" or i == 0 or len(m["content"][0]["text"]) <= a.keep_chars)
                else shorten(m, a.head_lines) for i, m in enumerate(history)]
        t = time.time()
        r = client.responses.create(model=a.model, input=sent, reasoning={"effort": a.effort},
                                    max_output_tokens=a.max_output_tokens)
        reply = r.output_text or ""
        u = r.usage
        calls.append(dict(turn=turn, model=r.model, seconds=round(time.time() - t, 1),
                          input_tokens=getattr(u, "input_tokens", None), output_tokens=getattr(u, "output_tokens", None),
                          reasoning_tokens=getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None)))
        history.append({"role": "assistant", "content": [{"type": "output_text", "text": reply}]})
        transcript.append(f"## ASTRA (turn {turn})\n\n{reply}")
        code = code_of(reply, req)
        is_final = single or (bool(re.search(r"\bFINAL\b", reply)) and not re.search(r"PRACTICE PASS", reply))
        if code is None:
            msg = (f"Please send the complete file in one ```python code block that defines {req}()."
                   if not re.search(r"\?\s*$", reply.strip()) else "Everything you need is in the task.")
        elif is_final:
            final_file = out / "final.py"; final_file.write_text(code)
            break
        else:
            n = sum(1 for _ in open(out / "practice_log.jsonl")) + 1 if (out / "practice_log.jsonl").exists() else 1
            f = out / f"pass_{n:02d}.py"; f.write_text(code)
            msg = practice(str(f))
            (out / f"pass_{n:02d}_output.txt").write_text(msg)
            if "budget exhausted" in msg:
                msg += "\nThe practice budget is used up. Send your FINAL file."
        history.append(user_msg(msg))
        transcript.append(f"## USER\n\n{msg}")
        (out / "transcript.md").write_text("\n\n".join(transcript))

    (out / "transcript.md").write_text("\n\n".join(transcript))
    passes = sum(1 for _ in open(out / "practice_log.jsonl")) if (out / "practice_log.jsonl").exists() else 0
    scored = []
    if final_file is not None:
        for cmd in evaluate(str(final_file)):
            scored.append(sh(cmd)); print(scored[-1])
        if a.condition in "BDF" and not Path(f"results/written__search{passes}.json").exists() and passes:
            print(sh(["cxr.written", "search", "--reps", "100", "--passes", str(passes)]))
    run = dict(condition=a.condition, run=a.run, model_requested=a.model, model_reported=sorted({c["model"] for c in calls}),
               settings=dict(reasoning_effort=a.effort, max_output_tokens=a.max_output_tokens, keep_chars=a.keep_chars,
                             head_lines=a.head_lines, transport="OpenAI Responses API, full history resent each turn"),
               images_attached=[Path(p).name for p in imgs], practice_passes=passes, finished=final_file is not None,
               wall_seconds=round(time.time() - t0, 1), calls=calls,
               tokens=dict(input=sum(c["input_tokens"] or 0 for c in calls), output=sum(c["output_tokens"] or 0 for c in calls),
                           reasoning=sum(c["reasoning_tokens"] or 0 for c in calls)),
               scoring_output=scored, scoring_ok=bool(scored) and not any("Traceback" in t or "Error" in t for t in scored))
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(f"[{out}] finished={run['finished']} passes={passes} tokens={run['tokens']} wall={run['wall_seconds']} s")


if __name__ == "__main__":
    main()
