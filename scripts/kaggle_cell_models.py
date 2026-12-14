# Kaggle notebook cell: run the LLM conditions with another model (journal version).
# Settings: GPU T4, Internet on. Inputs: the dataset paultimothymooney/chest-xray-pneumonia, and the output of
# the earlier GPT-6.2 notebook version (so E/H start from the SAME fine-tuned ResNet-50 checkpoint).
# Secrets (Add-ons -> Secrets): ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY (only the ones you use).
# Run with "Save Version -> Save & Run All" so it continues with the browser closed.

WHICH = "fable52"          # "fable52", "gemini4" or "kimi31"
SMOKE_TEST = True          # True: condition A, run 1 only (a few cents) to check the key and settings first
CONDITIONS = "A C B D F G E H"   # order of the full run; finished runs are always skipped
# To CONTINUE after a version stopped (12-hour limit, credit ran out): add that version's output as an input
# (Add Input -> Your Work -> this notebook -> the stopped version). Its finished runs are copied back and skipped.

MODELS = {   # provider, API model id, secret name, reasoning effort
    "fable52": ("anthropic",  "claude-fable-5-2",          "ANTHROPIC_API_KEY",  "high"),
    # Gemini at "high" thought through its whole 65,536-token output limit without answering (condition A),
    # so it runs at its default level, "medium".
    "gemini4": ("google",     "gemini-4-carbon",           "GEMINI_API_KEY",     "medium"),
    "kimi31":  ("openrouter", "moonshotai/kimi-k3.1-pro",  "OPENROUTER_API_KEY", "high"),
}

import glob, os, shutil, subprocess
from kaggle_secrets import UserSecretsClient

if os.path.isdir("/kaggle/working/repo/.git"):          # running the cell again (next model): just update the code
    subprocess.run("git -C /kaggle/working/repo pull -q", shell=True, check=True)
else:
    subprocess.run("git clone -q https://github.com/mahdhindi/llm-written-cxr-weights /kaggle/working/repo", shell=True, check=True)
os.chdir("/kaggle/working/repo")
subprocess.run("pip install -q -r requirements.txt", shell=True, check=True)

# Reuse the checkpoint and caches from the earlier notebook output, if attached.
for name in ["runs/resnet50__abl-none__frac-1__seed-42/best.pt",   # the checkpoint the GPT-6.2 E/H runs used
             "data/cache/images_224.npy", "astra/head/features.npz", "astra/edit/features.npz"]:
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if hits:
        os.makedirs(os.path.dirname(name), exist_ok=True)
        shutil.copy(hits[0], name)
        print("reused", hits[0])
    else:
        print("not found, will be rebuilt:", name)
if not os.path.exists("runs/resnet50__abl-none__frac-1__seed-42/best.pt"):
    print("WARNING: earlier checkpoint not attached; E/H would start from a newly trained ResNet-50, "
          "not the one the GPT-6.2 runs used. Attach the earlier notebook output before the full run.")

# Continue: copy back finished runs of this model from any attached earlier output of this notebook.
for prev in glob.glob(f"/kaggle/input/**/api_runs/{WHICH}", recursive=True):
    for run in glob.glob(f"{prev}/*_r*"):
        dest = f"api_runs/{WHICH}/{os.path.basename(run)}"
        if os.path.exists(f"{run}/run.json") and not os.path.exists(dest):
            shutil.copytree(run, dest)
            print("continuing: kept finished run", dest)
    for res in glob.glob(os.path.join(os.path.dirname(os.path.dirname(prev)), "results", f"*{WHICH}-api_r*")):
        if not os.path.exists(f"results/{os.path.basename(res)}"):
            shutil.copy(res, "results/")

raw = [p for p in glob.glob("/kaggle/input/**/PNEUMONIA", recursive=True) if "/notebooks/" not in p][0]
provider, model, key, effort = MODELS[WHICH]
env = dict(os.environ, PYTHONPATH="src", RAW=raw.split("/chest_xray")[0],
           PROVIDER=provider, MODEL=model, TAG=WHICH, EFFORT=effort, **{key: UserSecretsClient().get_secret(key)})
# Start no new run after 10 h, so the version ends cleanly (with its output saved) before Kaggle's 12-hour limit.
env.update(CONDITIONS="A", RUNS="1") if SMOKE_TEST else env.update(CONDITIONS=CONDITIONS, STOP_AFTER_H="10")
subprocess.run("bash scripts/run_api_repeats.sh", shell=True, env=env)

# Everything to keep is in /kaggle/working/repo/api_runs/<WHICH>/ and results/: zip it for download.
subprocess.run(f"zip -qr /kaggle/working/{WHICH}_runs.zip api_runs/{WHICH} results", shell=True)
print("saved", f"/kaggle/working/{WHICH}_runs.zip")
