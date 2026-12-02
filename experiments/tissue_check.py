#!/usr/bin/env python3
"""Tissue check: how the needle moves while it is in the tissue (a proxy for tissue damage).

The SurgicAI needle is an arc of radius 1.018 cm around the origin of its own frame, in that frame's x-y plane
(utils/needle_kinematics_old.py), so the frame's z axis is the arc's axis. Moving a curved needle through tissue
safely means rolling it about that axis with the centre fixed: the needle then follows its own track. Anything else
cuts or stretches tissue. For two needle poses this script reports
    roll   rotation about the needle's own arc axis (deg)  - follows the track, safe
    tilt   change in direction of the arc axis (deg)        - twists the needle sideways, damaging
    drag   movement of the arc centre (mm)                  - drags the needle through tissue, damaging
for (1) the wrist turn before Pullout (Regrasp end -> first Pullout step) and (2) Pullout itself (start -> end of
the passing try), per run, split by the needle check (on / off target, 0.6 cm).

    python3 tissue_check.py ../results/chain_*_seed45_*.jsonl [more files]
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "results", "chain_TD3_BC_paper_seed42_20261130_214811.jsonl")


def rot(rpy):
    """KDL RPY (as SurgicAI's Frame2Vec writes it): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def motion(a, b):
    d = rot(a[3:6]).T @ rot(b[3:6])
    tilt = np.degrees(np.arccos(np.clip(d[2, 2], -1, 1)))
    roll = np.degrees(np.arctan2(d[1, 0], d[0, 0]))
    drag = np.linalg.norm(np.asarray(b[:3]) - np.asarray(a[:3])) * 1000
    return roll, tilt, drag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--radius-cm", type=float, default=0.6, help="needle check radius for on/off target")
    args = ap.parse_args()
    centre = np.mean([json.loads(l)["stages"][-1]["end"]["needle_world"][:3] for l in open(REF)
                      if json.loads(l)["success"]], axis=0)
    paths = [p for pat in args.files for p in (sorted(glob.glob(pat)) or [pat]) if not p.endswith(".trace.jsonl")]
    for path in paths:
        turn, pull = [], []
        for line in open(path):
            e = json.loads(line)
            if not e["success"]:
                continue
            st = e["stages"]
            rg = [s for s in st if s["stage"] == "Regrasp"][-1]
            po = [s for s in st if s["stage"] == "Pullout"]
            on = np.linalg.norm(np.asarray(po[-1]["end"]["needle_world"][:3]) - centre) * 100 <= args.radius_cm
            turn.append(motion(rg["end"]["needle_world"], po[0]["start"]["needle_world"]))
            pull.append(motion(po[-1]["start"]["needle_world"], po[-1]["end"]["needle_world"]) + (on,))
        print(f"== {os.path.basename(path)}  ({len(turn)} full passes)")
        if not turn:
            continue
        t, p = np.array(turn), np.array(pull, dtype=float)
        print(f"  wrist turn : roll {np.median(t[:, 0]):6.1f} deg | tilt median {np.median(t[:, 1]):4.1f}, "
              f"max {t[:, 1].max():4.1f} deg | drag median {np.median(t[:, 2]):4.1f}, max {t[:, 2].max():4.1f} mm")
        for lab, m in (("on target", p[:, 3] == 1), ("off target", p[:, 3] == 0)):
            if m.any():
                print(f"  pullout {lab:10s} (n={int(m.sum()):2d}): roll {np.median(p[m, 0]):6.1f} deg | "
                      f"tilt {np.median(p[m, 1]):4.1f} deg | drag {np.median(p[m, 2]):5.1f} mm")


if __name__ == "__main__":
    main()
