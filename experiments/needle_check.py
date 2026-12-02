#!/usr/bin/env python3
"""Needle check: is a full-chain pass physically real?

SurgicAI's pass test compares the COMMANDED arm pose with the goal, so a pass could in principle be counted while the
needle itself slipped in the gripper. This script looks at where the needle really is (measured needle_world) at the
end of each passed episode and compares it with the reference: the end points of the R1 passes (seed 42, no
controller, 16 passes, all within 0.59 cm of their centre; the nearest R1 failure ended 1.69 cm away).
A pass counts as strict when its needle ends within --radius-cm (default 0.6) of that centre.

    python3 needle_check.py ../results/chain_..._seed45_*.jsonl [more .jsonl files]
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "results", "chain_TD3_BC_paper_seed42_20261130_214811.jsonl")


def pass_ends(path):
    out = []
    for line in open(path):
        e = json.loads(line)
        if e.get("success"):
            out.append((e["episode"], np.array(e["stages"][-1]["end"]["needle_world"][:3], dtype=float)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="chain .jsonl logs (wildcards ok)")
    ap.add_argument("--ref", default=REF, help="reference run whose passes define the 'real pass' spot")
    ap.add_argument("--radius-cm", type=float, default=0.6)
    args = ap.parse_args()
    ref = pass_ends(args.ref)
    centre = np.mean([v for _, v in ref], axis=0)
    print(f"reference: {len(ref)} passes, centre {np.round(centre, 4).tolist()} m, "
          f"max {max(np.linalg.norm(v - centre) for _, v in ref) * 100:.2f} cm")
    for pattern in args.files:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            if path.endswith(".trace.jsonl"):
                continue
            n = sum(1 for _ in open(path))
            ends = pass_ends(path)
            d = {ep: np.linalg.norm(v - centre) * 100 for ep, v in ends}
            strict = [ep for ep, x in d.items() if x <= args.radius_cm]
            off = sorted(((round(float(x), 2), ep) for ep, x in d.items() if x > args.radius_cm), reverse=True)
            print(f"{os.path.basename(path)}: {len(ends)}/{n} full, {len(strict)}/{n} strict "
                  f"({100 * len(strict) / max(n, 1):.0f}%)" + (f" | off (cm, episode): {off}" if off else ""))


if __name__ == "__main__":
    main()
