#!/usr/bin/env python3
"""Teach a Pullout policy from the controller's own successful runs (behaviour cloning, "distillation").

The scripted controller makes the released Pullout policy work by rolling the gripper about the needle's arc axis
before the pull. Recorded with `eval_chain.py --roll-align Pullout --prealign-deg Pullout=70 --record-demos`, every
Pullout step (observation the policy saw, action taken, the roll included as ordinary actions) is in
results/demos/*.demos.jsonl. This script keeps only tries that ended in a STRICT pass (needle really out: measured
needle end within --radius-cm of the reference spot, as needle_check.py) and trains the policy's actor to copy them
with plain supervised learning (mean squared error on the action). No reward and no critic are used, so nothing here
can corrupt a critic the way our RL fine-tunes did.

Which tries are kept (episode must be a strict pass):
  - the passing try, every step (the turn at the start of try 0 and the pull);
  - with --keep-turn-from-failed, also the turn part of a failed first try (the scripted roll is correct even when the
    released policy then failed the pull); the failed pull steps are never kept.
Episodes are split into train/validation by episode (not by step), so validation is on unseen episodes.

The starting weights are the released TD3_HER_BC Pullout actor (--init), so the network, observation format and
saved file match what eval_chain.py loads. --reinit starts the actor from random weights instead.

    python3 train_bc_pullout.py --demos ../results/demos/*.demos.jsonl --device cuda
Then test (no scripted Pullout turn; the learned policy has to do it):
    eval "$E --models Place=...,Pullout=<printed path> --prealign-stages Place --stage-steps Pullout=150 \
          --rewind-stages Place,Insert,Pullout --seed 45"
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "results", "chain_TD3_BC_paper_seed42_20261130_214811.jsonl")


def ref_centre(path):
    ends = [np.array(json.loads(l)["stages"][-1]["end"]["needle_world"][:3], dtype=float) for l in open(path)
            if json.loads(l)["success"]]
    return np.mean(ends, axis=0)


def load_demos(patterns, centre, radius_cm, keep_turn_from_failed):
    """Returns {episode key: list of (obs dict arrays, action)} for strict-pass episodes, plus counts for the log."""
    by_ep, counts = {}, {"lines": 0, "episodes": set(), "strict": set(), "kept_steps": 0, "turn_steps": 0}
    for pat in patterns:
        for path in sorted(glob.glob(os.path.expanduser(pat))) or [pat]:
            for line in open(path):
                d = json.loads(line)
                counts["lines"] += 1
                key = (os.path.basename(path), d["episode"])
                counts["episodes"].add(key)
                if not d["success"]:
                    continue
                off_cm = np.linalg.norm(np.array(d["needle_end"][:3]) - centre) * 100
                if off_cm > radius_cm:
                    continue
                counts["strict"].add(key)
                if d["passed"]:
                    steps = d["steps"]
                elif keep_turn_from_failed and d["attempt"] == 0:
                    steps = [s for s in d["steps"] if s["phase"] == "turn"]
                else:
                    continue
                by_ep.setdefault(key, []).extend(steps)
                counts["kept_steps"] += len(steps)
                counts["turn_steps"] += sum(s["phase"] == "turn" for s in steps)
    return by_ep, counts


def to_arrays(step_lists):
    steps = [s for lst in step_lists for s in lst]
    obs = {"observation": np.array([s["o"] for s in steps], dtype=np.float32),
           "achieved_goal": np.array([s["ag"] for s in steps], dtype=np.float32),
           "desired_goal": np.array([s["dg"] for s in steps], dtype=np.float32)}
    act = np.array([s["a"] for s in steps], dtype=np.float32)
    act[:, -1] = 0.0            # the jaw is scripted by the env (eval_chain zeroes it too)
    return obs, np.clip(act, -1, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", nargs="+", required=True, help="results/demos/*.demos.jsonl (wildcards ok)")
    ap.add_argument("--surgicai", default="~/projects/SurgicAI")
    ap.add_argument("--init", default=None, help="starting model (default: released Evaluation_model/Pullout/"
                                                 "TD3_HER_BC/final_model.zip)")
    ap.add_argument("--reinit", action="store_true", help="random actor weights instead of the released ones")
    ap.add_argument("--ref", default=REF, help="reference run for the strict check (as needle_check.py)")
    ap.add_argument("--radius-cm", type=float, default=0.6)
    ap.add_argument("--keep-turn-from-failed", action="store_true",
                    help="also learn the scripted turn from first tries whose pull then failed (strict episodes only)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.15, help="share of episodes held out for validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="output .zip (default results/bc/Pullout_BC_<time>/final_model.zip)")
    args = ap.parse_args()

    import torch as th
    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    sys.path.insert(0, rl_dir)
    from stable_baselines3.common.buffers import DictReplayBuffer
    from RL_algo.td3_BC import TD3_BC

    centre = ref_centre(args.ref)
    by_ep, c = load_demos(args.demos, centre, args.radius_cm, args.keep_turn_from_failed)
    print(f"demo lines {c['lines']}, episodes {len(c['episodes'])}, strict-pass episodes {len(c['strict'])}, "
          f"kept steps {c['kept_steps']} (turn {c['turn_steps']}, pull {c['kept_steps'] - c['turn_steps']})")
    if len(by_ep) < 5:
        sys.exit("fewer than 5 strict-pass episodes with demos: record more before training")

    rng = np.random.default_rng(args.seed)
    keys = sorted(by_ep)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * args.val_frac)))
    val_keys, train_keys = keys[:n_val], keys[n_val:]
    tr_obs, tr_act = to_arrays([by_ep[k] for k in train_keys])
    va_obs, va_act = to_arrays([by_ep[k] for k in val_keys])
    print(f"train {len(train_keys)} episodes / {len(tr_act)} steps, validation {len(val_keys)} episodes / "
          f"{len(va_act)} steps")

    init = os.path.expanduser(args.init or os.path.join(rl_dir, "Evaluation_model", "Pullout", "TD3_HER_BC",
                                                        "final_model.zip"))
    fast = {"replay_buffer_class": DictReplayBuffer, "replay_buffer_kwargs": {}, "buffer_size": 1}
    os.chdir(rl_dir)
    model = TD3_BC.load(init, device=args.device, custom_objects=fast)
    th.manual_seed(args.seed)
    policy = model.policy
    if args.reinit:
        for m in policy.actor.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    actor = policy.actor
    actor.train()
    opt = th.optim.Adam(actor.parameters(), lr=args.lr)

    def tensors(obs, act):
        o, _ = policy.obs_to_tensor(obs)
        return o, th.as_tensor(policy.scale_action(act), device=policy.device)

    tr_o, tr_a = tensors(tr_obs, tr_act)
    va_o, va_a = tensors(va_obs, va_act)
    n = len(tr_a)

    def val_loss():
        actor.eval()
        with th.no_grad():
            pred = actor(va_o)
            mse = float(((pred - va_a) ** 2).mean())
            pull = float(((pred[:, :6] - va_a[:, :6]) ** 2).mean())
        actor.train()
        return mse, pull

    print(f"before training: validation MSE {val_loss()[0]:.4f}")
    best, best_state, t0 = None, None, time.time()
    for epoch in range(1, args.epochs + 1):
        perm = th.randperm(n, device=policy.device)
        total = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            batch_o = {k: v[idx] for k, v in tr_o.items()}
            loss = ((actor(batch_o) - tr_a[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        vm, _ = val_loss()
        if best is None or vm < best:
            best, best_state = vm, {k: v.detach().clone() for k, v in actor.state_dict().items()}
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d} | train MSE {total / n:.4f} | validation MSE {vm:.4f} | best {best:.4f}")
    actor.load_state_dict(best_state)
    actor.eval()
    policy.actor_target.load_state_dict(actor.state_dict())

    out = os.path.expanduser(args.out or os.path.join(HERE, "..", "results", "bc",
                                                      f"Pullout_BC_{time.strftime('%Y%m%d_%H%M%S')}",
                                                      "final_model.zip"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    model.save(out)
    info = {"demos": args.demos, "strict_episodes": len(by_ep), "train_steps": int(n), "val_steps": int(len(va_a)),
            "best_val_mse": best, "epochs": args.epochs, "lr": args.lr, "init": None if args.reinit else init,
            "keep_turn_from_failed": args.keep_turn_from_failed, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(os.path.dirname(os.path.abspath(out)), "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"\nsaved {os.path.abspath(out)}  (best validation MSE {best:.4f}, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
