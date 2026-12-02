#!/usr/bin/env python3
"""Detailed health check for the controller v2 vs R3 runs on seeds 45 and 46.

Run from the experiments folder:  python3 hc_v2.py            (the four v2/R3 runs on seeds 45, 46)
                                  python3 hc_v2.py BA:45 R3:45  (pick runs: KIND:SEED, KIND = v2, R3, BA, BC, REC)
BA = needle-axis roll (option B) + goal refresh (option A); its log is ../results/eval_BA_seed<SEED>.log.
BC = learned Pullout test (log eval_BC_seed<SEED>.log); REC = demo recording (log eval_REC_seed<SEED>.log).
Reads the four logs (../results/eval_{v2,R3}_seed{45,46}.log) and the matching per-episode .jsonl files, and prints
for each run: progress, success %, failures per stage, how the new rules are firing (wrist turns, Insert retries),
tries per stage, how many episodes a retry rescued, the strict needle check so far, errors, and the process state.
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
REF = os.path.join(RES, "chain_TD3_BC_paper_seed42_20261130_214811.jsonl")
STAGES = ["Approach", "Place", "Insert", "Regrasp", "Pullout"]
RUNS = [("v2", 45), ("R3", 45), ("v2", 46), ("R3", 46)]


def bar(n, total=50, width=20):
    k = int(round(width * n / total))
    return "[" + "#" * k + "-" * (width - k) + "]"


def ref_centre():
    ends = [np.array(json.loads(l)["stages"][-1]["end"]["needle_world"][:3]) for l in open(REF)
            if json.loads(l)["success"]]
    return np.mean(ends, axis=0)


def find_jsonl(kind, seed, log_mtime):
    """v2 names carry _Pu70 (no _rollPu), BA names carry _rollPu, R3 names carry neither.
    Take the newest one written after the log started."""
    def kind_of(f):
        if "_demos" in f:
            return "REC"
        if "_Pust" in f:
            return "BC"
        return "BA" if "_rollPu" in f else "v2" if "_Pu70" in f else "R3"
    files = [f for f in glob.glob(os.path.join(RES, f"chain_TD3_BC_paper_rewind6_prealign100*_seed{seed}_*.jsonl"))
             if not f.endswith(".trace.jsonl") and kind_of(f) == kind]
    files = [f for f in files if os.path.getmtime(f) >= log_mtime - 120] or []
    return max(files, key=os.path.getmtime) if files else None


TITLES = {"v2": "Controller v2 (Pullout 70 deg, Insert retries)", "R3": "R3 (old controller)",
          "BA": "B+A (roll about needle axis to 70 deg, then refresh Pullout goal)",
          "BC": "Learned Pullout (copied from the controller's strict passes), no scripted Pullout turn",
          "REC": "Demo recording (B only, roll as actions)"}


def main():
    centre = ref_centre()
    runs = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]] or RUNS
    print("=" * 72)
    for kind, seed in runs:
        log = os.path.join(RES, f"eval_{kind}_seed{seed}.log")
        title = f"{TITLES.get(kind, kind)}, seed {seed}"
        print(title)
        if not os.path.exists(log):
            print("  not started yet\n" + "-" * 72)
            continue
        text = open(log, errors="replace").read()
        eps = re.findall(r"^episode\s+(\d+) \| (FULL SUCCESS|failed at (\w+))", text, re.M)
        n = len(eps)
        full = sum(1 for e in eps if e[1] == "FULL SUCCESS")
        fails = {}
        for e in eps:
            if e[2]:
                fails[e[2]] = fails.get(e[2], 0) + 1
        print(f"  progress   {bar(n)} {n}/50 episodes" + ("  DONE" if "SUMMARY" in text else ""))
        print(f"  success    {full}/{n} = {100 * full / max(n, 1):.0f}%")
        print("  failed at  " + (", ".join(f"{s} {fails[s]}" for s in STAGES if s in fails) or "none"))
        turns = re.findall(r"prealign: (\w+) start angle (\d+) -> (\d+) deg", text)
        for st in ("Place", "Pullout"):
            t = [(int(a), int(b)) for s, a, b in turns if s == st]
            if t:
                print(f"  wrist turn {st:8s} {len(t)} times, avg {np.mean([a for a, _ in t]):.0f} -> "
                      f"{np.mean([b for _, b in t]):.0f} deg")
        rolls = re.findall(r"roll-align: (\w+) start angle (\d+) -> (\d+) deg, roll (-?\d+) deg \| needle roll "
                           r"(-?\d+) deg, tilt ([\d.]+) deg, drag ([\d.]+) mm", text)
        if rolls:
            a = np.array([[float(x) for x in r[1:]] for r in rolls])
            print(f"  roll (B)   {len(rolls)} times, angle {a[:, 0].mean():.0f} -> {a[:, 1].mean():.0f} deg, "
                  f"roll {a[:, 2].mean():.0f} deg")
            print(f"  tissue (B) needle tilt avg {a[:, 4].mean():.1f} max {a[:, 4].max():.1f} deg, "
                  f"drag avg {a[:, 5].mean():.1f} max {a[:, 5].max():.1f} mm"
                  + ("   <-- tilt > 5 deg or drag > 3 mm, tell Claude" if a[:, 4].max() > 5 or a[:, 5].max() > 3
                     else "   (good: needle followed its track)"))
        refr = re.findall(r"refresh-goal: (\w+) goal moved ([\d.]+) cm, start angle now (\d+) deg", text)
        if refr:
            g = np.array([[float(x) for x in r[1:]] for r in refr])
            print(f"  refresh(A) {len(refr)} times, goal moved avg {g[:, 0].mean():.2f} max {g[:, 0].max():.2f} cm, "
                  f"start angle after avg {g[:, 1].mean():.0f} max {g[:, 1].max():.0f} deg"
                  + ("   <-- angle back above 100, refresh undoes the turn" if g[:, 1].mean() > 100 else ""))
        rw = re.findall(r"rewind: (\w+) failed", text)
        print("  retries    " + (", ".join(f"{s} {rw.count(s)}" for s in STAGES if rw.count(s)) or "none"))
        errs = text.count("Traceback")
        js = find_jsonl(kind, seed, os.path.getmtime(log) - 3600 * 3)
        if js:
            recs = [json.loads(l) for l in open(js)]
            tries = {s: [] for s in STAGES}
            rescued = {s: 0 for s in STAGES}
            first_try = {s: 0 for s in STAGES}
            for r in recs:
                for s in STAGES:
                    att = [x for x in r["stages"] if x["stage"] == s]
                    if att:
                        tries[s].append(len(att))
                        if att[-1]["passed"] and att[-1]["attempt"] > 0:
                            rescued[s] += 1
                        if att[0]["passed"]:
                            first_try[s] += 1
            print("  tries/ep   " + ", ".join(f"{s} {np.mean(tries[s]):.2f}" for s in STAGES if tries[s]))
            print("  1st try ok " + ", ".join(f"{s} {first_try[s]}/{len(tries[s])}" for s in STAGES if tries[s]))
            print("  rescued    " + (", ".join(f"{s} {rescued[s]}" for s in STAGES if rescued[s]) or "none")
                  + "   (episodes where a retry turned a fail into a pass)")
            d = [np.linalg.norm(np.array(r["stages"][-1]["end"]["needle_world"][:3]) - centre) * 100
                 for r in recs if r["success"]]
            strict = sum(x <= 0.6 for x in d)
            off = sorted((round(float(x), 2) for x in d if x > 0.6), reverse=True)
            print(f"  needle     {strict}/{len(recs)} strict (needle really out)" +
                  (f", off target (cm): {off}" if off else ", all passes on target"))
        print(f"  errors     {errs}" + ("   <-- check the log!" if errs else ""))
        last = [l for l in text.splitlines() if l.strip()][-1:] or [""]
        print(f"  last line  {last[0][:66]}")
        print("-" * 72)
    ps = subprocess.run(["ps", "-o", "pid,stat,etime,args", "-C", "python3"], capture_output=True, text=True).stdout
    rows = [l for l in ps.splitlines() if "eval_chain" in l]
    if rows:
        for l in rows:
            pid, stat, et = l.split()[:3]
            print(f"Running now: eval_chain pid {pid}, running for {et}, state {stat} = "
                  f"{'STUCK (D state, tell Claude)' if stat.startswith('D') else 'OK'}")
    else:
        print("Running now: no eval_chain process (finished, or not started)")
    print("=" * 72)


if __name__ == "__main__":
    main()
