"""Run one condition end to end through the LLM's API (repeat runs requested in review).

The loop does what we did by hand in the chat runs: send the prompt (and attachments), run every
"PRACTICE PASS" file the model sends with the same practice commands as the notebook, paste the full
output back, and stop at "FINAL". The FINAL file is then scored once on the test set by the same
evaluate command as before. Nothing about the conditions changes; only the transport does.

  export OPENAI_API_KEY=...                 # in Kaggle/Colab: from the Secrets panel
  export ASTRA_MODEL=<exact API model id>   # e.g. the id shown on the provider's model page
  python -m cxr.llm_runner --condition B --run 1
  python -m cxr.llm_runner --condition G --run 2 --effort high

Other models (journal version): pick the provider, the model id and a short tag that names the output folder
and the result labels, so runs of different models never mix.

  ANTHROPIC_API_KEY=...  python -m cxr.llm_runner --provider anthropic  --model claude-fable-5-2      --tag fable52 --condition F --run 1
  GEMINI_API_KEY=...     python -m cxr.llm_runner --provider google     --model gemini-4-carbon        --tag gemini4 --condition F --run 1
  OPENROUTER_API_KEY=... python -m cxr.llm_runner --provider openrouter --model moonshotai/kimi-k3.1-pro --tag kimi31 --condition F --run 1

Every provider gets the same prompts, images, practice commands, budget, history rule and reasoning effort
("high"); only the transport differs. Previous assistant turns are resent as their visible text, as with
the OpenAI runs (Gemini falls back to its own message format if its API requires its thought signatures;
this is recorded in run.json).

Everything is written to api_runs/<condition>_r<run>/ (with --tag: api_runs/<tag>/<condition>_r<run>/): the transcript, every file the model sent, every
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


def setup(cond, out, need_pass0=True, model_tag="", llm="Astra-API"):
    """Returns (first message text, image files, kind, required function, practice(cmd builder), evaluate(cmd))."""
    log = str(out / "practice_log.jsonl")
    tag = (f"{model_tag}-" if model_tag else "") + f"api_r{out.name.split('_r')[-1]}"
    if cond in "ABCDF":
        req = "make_weights"
        def practice(f, diag=(cond == "F")):
            chk = sh(["cxr.written", "check", "--weights", f])
            return chk + "\n" + sh(["cxr.written", "practice", "--weights", f, "--log", log, "--rotate", "--per_image",
                                    "--budget", "20"] + (["--diagnose"] if diag else []))
        label = {"A": "zeroshot", "B": "practice", "C": "examples", "D": "examples-practice", "F": "diagnose"}[cond]
        def evaluate(f):
            return [["cxr.written", "evaluate", "--weights", f, "--label", f"astra-{label}-{tag}", "--log", log, "--llm", llm]]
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
            return [["cxr.head", "evaluate", "--head", f, "--log", log, "--llm", llm, "--tag", tag]]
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
            return [["cxr.edit", "evaluate", "--edit", f, "--log", log, "--llm", llm, "--tag", f"{cond}_{tag}"]
                    + (["--probe"] if cond == "H" else [])]
        text = (body(prompt) + "\n\nAttached file resnet50_fc.txt:\n\n" + fc + "\n\nPASS 0 output:\n\n" + pass0)
        return text, [], "edit", practice, evaluate
    if cond == "R":
        if not Path("astra/readout/features.npz").exists():
            print(sh(["cxr.readout", "features"]))
        def practice(f):
            return sh(["cxr.readout", "practice", "--readout", f, "--log", log])
        def evaluate(f):
            return [["cxr.readout", "evaluate", "--readout", f, "--log", log, "--llm", llm, "--tag", tag]]
        return body("astra/PROMPT_R_readout.md"), examples(), "make_readout", practice, evaluate
    raise SystemExit(f"unknown condition {cond}")


CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def code_of(reply, required):
    blocks = [b for b in CODE_RE.findall(reply) if f"def {required}" in b]
    return blocks[-1] if blocks else None


def user_msg(text, images=()):
    """Provider-neutral user turn; converted to each API's format at send time."""
    return {"role": "user", "text": text, "images": [str(p) for p in images]}


def shorten(msg, head_lines):
    t = msg["text"].splitlines()
    return dict(msg, text="\n".join(t[:head_lines]) +
                f"\n[... {len(t) - head_lines} more lines of this older output omitted to fit the context; "
                "the newest output is always complete ...]")


def _b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


class Provider:
    """One API transport. call(history) -> (reply text, model id the API reports, usage dict, native assistant turn)."""
    transport = ""
    def __init__(self, a):
        self.a = a
        self.notes = []


class OpenAIProvider(Provider):
    transport = "OpenAI Responses API, full history resent each turn"
    def __init__(self, a):
        super().__init__(a)
        from openai import OpenAI
        self.client = OpenAI()
    @staticmethod
    def convert(m):
        if m["role"] == "assistant":
            return {"role": "assistant", "content": [{"type": "output_text", "text": m["text"]}]}
        content = [{"type": "input_text", "text": m["text"]}]
        for p in m["images"]:
            content.append({"type": "input_text", "text": f"Attached file: {Path(p).name}"})
            content.append({"type": "input_image", "image_url": f"data:image/png;base64,{_b64(p)}"})
        return {"role": "user", "content": content}
    def call(self, history):
        r = self.client.responses.create(model=self.a.model, input=[self.convert(m) for m in history],
                                         reasoning={"effort": self.a.effort}, max_output_tokens=self.a.max_output_tokens)
        u = r.usage
        return (r.output_text or "", r.model,
                dict(input_tokens=getattr(u, "input_tokens", None), output_tokens=getattr(u, "output_tokens", None),
                     reasoning_tokens=getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None),
                     cached_input_tokens=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", None)), None)


class AnthropicProvider(Provider):
    transport = ("Anthropic Messages API (streamed), adaptive thinking, effort via output_config, automatic prompt "
                 "caching, full history resent each turn")
    def __init__(self, a):
        super().__init__(a)
        import anthropic
        self.client = anthropic.Anthropic()
    @staticmethod
    def convert(m):
        if m["role"] == "assistant":
            return {"role": "assistant", "content": [{"type": "text", "text": m["text"] or "(empty reply)"}]}
        content = [{"type": "text", "text": m["text"]}]
        for p in m["images"]:
            content.append({"type": "text", "text": f"Attached file: {Path(p).name}"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(p)}})
        return {"role": "user", "content": content}
    def call(self, history):
        with self.client.messages.stream(model=self.a.model, max_tokens=self.a.max_output_tokens,
                                         messages=[self.convert(m) for m in history],
                                         # sent as extra_body so older SDK versions pass them through unchanged
                                         extra_body={"output_config": {"effort": self.a.effort},
                                                     "cache_control": {"type": "ephemeral"}}) as st:
            r = st.get_final_message()
        reply = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        u = r.usage
        cr, cw = getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0
        return (reply, r.model,
                dict(input_tokens=(u.input_tokens or 0) + cr + cw, output_tokens=u.output_tokens, reasoning_tokens=None,
                     cached_input_tokens=cr, cache_write_tokens=cw, stop_reason=r.stop_reason), None)


class GoogleProvider(Provider):
    transport = "Google Gemini API (generate_content), thinking_level high, full history resent each turn"
    def __init__(self, a):
        super().__init__(a)
        from google import genai
        from google.genai import types
        self.types = types
        # GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment. Each call may take at most --call_timeout seconds
        # (the SDK otherwise waits and retries silently without limit) and is retried at most 3 times.
        http = dict(timeout=int(a.call_timeout * 1000))
        try:
            http["retry_options"] = types.HttpRetryOptions(attempts=3)
        except AttributeError:
            pass
        self.client = genai.Client(http_options=types.HttpOptions(**http))
        self.native = False
    def convert(self, m):
        t = self.types
        if m["role"] == "assistant":
            if self.native and m.get("native") is not None:
                return m["native"]
            return t.Content(role="model", parts=[t.Part(text=m["text"] or "(empty reply)")])
        parts = [t.Part(text=m["text"])]
        for p in m["images"]:
            parts.append(t.Part(text=f"Attached file: {Path(p).name}"))
            parts.append(t.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/png"))
        return t.Content(role="user", parts=parts)
    def _stream(self, history, cfg):
        """Streamed call: prints progress every minute, returns (reply, model id, usage, native content, finish)."""
        t = self.types
        text, parts, usage, model_id, finish, last, t0 = [], [], None, None, "", time.time(), time.time()
        for ch in self.client.models.generate_content_stream(model=self.a.model, config=cfg,
                                                             contents=[self.convert(m) for m in history]):
            usage = ch.usage_metadata or usage
            model_id = getattr(ch, "model_version", None) or model_id
            cand = ch.candidates[0] if ch.candidates else None
            if cand is not None:
                finish = str(getattr(cand, "finish_reason", "") or finish)
                for p in (cand.content.parts if cand.content and cand.content.parts else []):
                    parts.append(p)
                    if getattr(p, "text", None) and not getattr(p, "thought", False):
                        text.append(p.text)
            if time.time() - last > 60:
                last = time.time()
                n = getattr(usage, "thoughts_token_count", None) if usage else None
                print(f"    ... Gemini still answering: {time.time() - t0:.0f} s, {len(''.join(text))} characters of answer"
                      + (f", {n} thinking tokens" if n else ""), flush=True)
        return "".join(text), model_id, usage, t.Content(role="model", parts=parts), finish

    def call(self, history):
        t = self.types
        cfg = t.GenerateContentConfig(max_output_tokens=self.a.max_output_tokens,
                                      thinking_config=t.ThinkingConfig(thinking_level=self.a.effort))
        try:
            reply, model_id, u, native, finish = self._stream(history, cfg)
        except Exception as e:                                   # some Gemini versions require their thought signatures
            if self.native or "signature" not in str(e).lower():
                raise
            self.native = True
            self.notes.append(f"switched to native Gemini history (thought signatures resent) after: {str(e)[:200]}")
            reply, model_id, u, native, finish = self._stream(history, cfg)
        return (reply, model_id or self.a.model,
                dict(input_tokens=getattr(u, "prompt_token_count", None),
                     output_tokens=(getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0),
                     reasoning_tokens=getattr(u, "thoughts_token_count", None),
                     cached_input_tokens=getattr(u, "cached_content_token_count", None),
                     stop_reason=finish), native)


class OpenRouterProvider(Provider):
    transport = "OpenRouter chat completions (OpenAI-compatible), reasoning effort high, full history resent each turn"
    def __init__(self, a):
        super().__init__(a)
        from openai import OpenAI
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    @staticmethod
    def convert(m):
        if m["role"] == "assistant":
            return {"role": "assistant", "content": m["text"]}
        content = [{"type": "text", "text": m["text"]}]
        for p in m["images"]:
            content.append({"type": "text", "text": f"Attached file: {Path(p).name}"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(p)}"}})
        return {"role": "user", "content": content}
    def call(self, history):
        r = self.client.chat.completions.create(model=self.a.model, messages=[self.convert(m) for m in history],
                                                max_tokens=self.a.max_output_tokens,
                                                extra_body={"reasoning": {"effort": self.a.effort}, "usage": {"include": True}})
        if not getattr(r, "choices", None):
            raise RuntimeError(f"OpenRouter returned no choices: {str(getattr(r, 'error', r))[:300]}")
        ch = r.choices[0]
        u = r.usage
        return (ch.message.content or "", r.model,
                dict(input_tokens=getattr(u, "prompt_tokens", None), output_tokens=getattr(u, "completion_tokens", None),
                     reasoning_tokens=getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None),
                     cached_input_tokens=getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None),
                     cost_usd=getattr(u, "cost", None), stop_reason=ch.finish_reason), None)


PROVIDERS = dict(openai=OpenAIProvider, anthropic=AnthropicProvider, google=GoogleProvider, openrouter=OpenRouterProvider)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=list("ABCDEFGHR"))
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--provider", default=os.environ.get("LLM_PROVIDER", "openai"), choices=sorted(PROVIDERS))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL") or os.environ.get("ASTRA_MODEL"))
    ap.add_argument("--tag", default=os.environ.get("LLM_TAG", ""),
                    help="short model name (e.g. fable52): output in api_runs/<tag>/, labels end in <tag>-api_r<run>")
    ap.add_argument("--llm", default=None, help="model name stored with the test results (default: from --tag)")
    ap.add_argument("--effort", default="high", help="reasoning effort sent to the API")
    ap.add_argument("--max_output_tokens", type=int, default=None,
                    help="default 128000 (OpenAI, OpenRouter); 64000 (Anthropic); 65536 (Google)")
    ap.add_argument("--call_timeout", type=float, default=1800, help="seconds one API call may take (Gemini)")
    ap.add_argument("--call_retries", type=int, default=4,
                    help="resend a turn this many times after a temporary API error (waits 1, 2, 4, 8 min)")
    ap.add_argument("--max_turns", type=int, default=30, help="safety cap on API calls (passes + protocol replies)")
    ap.add_argument("--keep_chars", type=int, default=60000)
    ap.add_argument("--head_lines", type=int, default=40)
    ap.add_argument("--rescore", action="store_true", help="score an existing FINAL file again (no API call)")
    a = ap.parse_args(argv)
    out = Path("api_runs") / (a.tag or ".") / f"{a.condition}_r{a.run}"
    llm = a.llm or (f"{a.tag}-API" if a.tag else "Astra-API")
    if a.max_output_tokens is None:
        a.max_output_tokens = {"google": 65536, "anthropic": 64000}.get(a.provider, 128000)
    if a.rescore:
        run = json.loads((out / "run.json").read_text())
        log = out / "practice_log.jsonl"
        passes = sum(1 for _ in open(log)) if log.exists() else 0
        _, _, _, _, evaluate = setup(a.condition, out, need_pass0=False, model_tag=a.tag, llm=llm)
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
        raise SystemExit("set LLM_MODEL / ASTRA_MODEL (the exact API model id) or pass --model")
    prov = PROVIDERS[a.provider](a)

    if (out / "run.json").exists():
        raise SystemExit(f"{out} already finished; use another --run number")
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("practice_log.jsonl"):
        f.unlink()                                           # a restarted run starts its budget from zero
    text, imgs, req, practice, evaluate = setup(a.condition, out, model_tag=a.tag, llm=llm)

    history = [user_msg(text, imgs)]
    transcript = [f"## USER (prompt, {len(imgs)} images attached)\n\n{text}"]
    calls, final_file, t0 = [], None, time.time()
    single = practice is None
    for turn in range(a.max_turns):
        sent = [m if (i == len(history) - 1 or m["role"] != "user" or i == 0 or len(m["text"]) <= a.keep_chars)
                else shorten(m, a.head_lines) for i, m in enumerate(history)]
        t = time.time()
        print(f"[{out}] turn {turn}: calling {a.model} ...", flush=True)
        for attempt in range(1, a.call_retries + 2):
            try:
                reply, model_id, usage, native = prov.call(sent)
                break
            except Exception as e:                 # temporary provider/network failure: wait and resend the same turn
                code = getattr(e, "status_code", None) or getattr(e, "code", None)
                final = code in (400, 401, 402, 403, 404, 413, 422) or attempt > a.call_retries
                print(f"[{out}] turn {turn}: API error (attempt {attempt}): {type(e).__name__} {code}: {str(e)[:300]}",
                      flush=True)
                if final:
                    (out / "transcript.md").write_text("\n\n".join(transcript))
                    raise
                calls.append(dict(turn=turn, error=f"{type(e).__name__} {code}", attempt=attempt))
                time.sleep(min(60 * 2 ** (attempt - 1), 600))
        print(f"[{out}] turn {turn}: answered in {time.time() - t:.0f} s, output tokens {usage.get('output_tokens')}", flush=True)
        stop = str(usage.get("stop_reason") or "").lower()
        if not reply.strip() and any(k in stop for k in ("max_tokens", "length")):
            # The model spent its whole output allowance thinking and wrote no answer. Asking again would repeat
            # this at full price, so stop the run here (nothing is scored; run.json is not written).
            (out / "transcript.md").write_text("\n\n".join(transcript))
            raise SystemExit(f"[{out}] STOPPED: the model used all {a.max_output_tokens} output tokens thinking and wrote "
                             f"no answer (stop reason {usage.get('stop_reason')}). Raise --max_output_tokens or lower --effort.")
        calls.append(dict(turn=turn, model=model_id, seconds=round(time.time() - t, 1), **usage))
        history.append({"role": "assistant", "text": reply, "native": native})
        transcript.append(f"## {'ASTRA' if not a.tag else a.tag.upper()} (turn {turn})\n\n{reply}")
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
    run = dict(condition=a.condition, run=a.run, model_requested=a.model, model_reported=sorted({c["model"] for c in calls if c.get("model")}),
               provider=a.provider, tag=a.tag, llm_label=llm,
               settings=dict(reasoning_effort=a.effort, max_output_tokens=a.max_output_tokens, keep_chars=a.keep_chars,
                             head_lines=a.head_lines, transport=prov.transport, notes=prov.notes),
               images_attached=[Path(p).name for p in imgs], practice_passes=passes, finished=final_file is not None,
               wall_seconds=round(time.time() - t0, 1), calls=calls,
               tokens=dict(input=sum(c.get("input_tokens") or 0 for c in calls), output=sum(c.get("output_tokens") or 0 for c in calls),
                           reasoning=sum(c.get("reasoning_tokens") or 0 for c in calls),
                           cached_input=sum(c.get("cached_input_tokens") or 0 for c in calls),
                           cache_write=sum(c.get("cache_write_tokens") or 0 for c in calls)),
               api_errors_retried=sum(1 for c in calls if c.get("error")),
               cost_usd_reported=(round(sum(c["cost_usd"] for c in calls if not c.get("error")), 4)
                                  if calls and all(c.get("cost_usd") is not None for c in calls if not c.get("error")) else None),
               scoring_output=scored, scoring_ok=bool(scored) and not any("Traceback" in t or "Error" in t for t in scored))
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(f"[{out}] finished={run['finished']} passes={passes} tokens={run['tokens']} wall={run['wall_seconds']} s")


if __name__ == "__main__":
    main()
