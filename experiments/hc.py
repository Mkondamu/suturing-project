#!/usr/bin/env python3
"""Clear health check for the Dec 1 runs: progress, success %, and training cycles."""
import glob, json, os, re, subprocess, collections
R = os.path.expanduser("~/projects/suturing-project/results")
EVALS = [("Seed 44 (full controller)", "eval_R3_seed44.log", "R3 seed 43 got 66%"),
         ("Ablation: wrist turn only (seed 43)", "eval_ablation_prealign_only_seed43.log", "compare 66%"),
         ("Ablation: retries only (seed 43)", "eval_ablation_retries_only_seed43.log", "compare 66%")]
def bar(done, total, w=20):
    f = int(w * min(done, total) / total) if total else 0
    return "[" + "#" * f + "-" * (w - f) + "]"
print("=" * 64)
for name, f, ref in EVALS:
    p = os.path.join(R, f)
    if not os.path.exists(p):
        print(f"{name}: not started yet"); continue
    lines = open(p, errors="ignore").read().splitlines()
    eps = [l for l in lines if l.startswith("episode")]
    full = sum("FULL SUCCESS" in l for l in eps)
    fails = collections.Counter(m.group(1) for l in eps for m in [re.search(r"failed at (\w+)", l)] if m)
    n = len(eps)
    pct = f"{100 * full / n:.0f}%" if n else "-"
    print(f"{name}")
    print(f"  progress  {bar(n, 50)} {n}/50 episodes")
    print(f"  success   {full}/{n} = {pct}   ({ref})")
    if fails:
        print("  failed at " + ", ".join(f"{k} {v}" for k, v in fails.most_common()))
    if any("Traceback" in l for l in lines[-30:]):
        print("  !! Python error at the end of this log, paste it to Claude")
print("-" * 64)
for d in sorted(glob.glob(os.path.join(R, "finetune", "Pullout_chain*prealign100_mixed*")), key=os.path.getmtime):
    tp = os.path.join(d, "train_episodes.jsonl")
    if not os.path.exists(tp):
        continue
    rows = [json.loads(l) for l in open(tp) if l.strip()]
    eps = [r for r in rows if "episode" in r]
    tossed = sum(1 for r in rows if r.get("discarded"))
    steps = sum(r.get("steps", 0) for r in eps)
    try:
        total = json.load(open(os.path.join(d, "config.json"))).get("timesteps", 20000)
    except Exception:
        total = 20000
    passes = sum(1 for r in eps if r.get("passed"))
    last20 = eps[-20:]
    p20 = sum(1 for r in last20 if r.get("passed"))
    kind = "smooth reward (your rings idea)" if "_smooth_" in d else "authors' reward (sparse)"
    print(f"Training Pullout, {kind}")
    print(f"  cycles    {bar(steps, total)} {steps}/{total} practice moves ({100 * steps / total:.0f}%)")
    print(f"  episodes  {len(eps)} tries ({tossed} starts thrown away because an earlier step failed)")
    print(f"  passes    {passes}/{len(eps)} = {100 * passes / max(1, len(eps)):.0f}% overall,"
          f" {p20}/{len(last20)} in the last 20   (old training: 2 of 365 = 0.5%)")
    print(f"  folder    {os.path.basename(d)}")
print("-" * 64)
ps = subprocess.run(["ps", "-eo", "pid,stat,etime,args"], capture_output=True, text=True).stdout.splitlines()
run = [l for l in ps if ("eval_chain" in l or "finetune_stage" in l) and "grep" not in l and "hc.py" not in l]
if not run:
    print("Running now: nothing (all finished, or not started)")
for l in run:
    pid, stat, etime, *args = l.split(None, 3)
    what = "eval" if "eval_chain" in l else "training"
    state = "STUCK (D state), tell Claude" if stat.startswith("D") else "OK"
    print(f"Running now: {what}, running for {etime}, state {stat} = {state}")
print("=" * 64)
