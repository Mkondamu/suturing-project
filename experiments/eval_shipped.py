#!/usr/bin/env python3
"""Evaluate one of the SurgicAI authors' shipped checkpoints against the running AMBF simulator.

For one stage (Approach, Insert, Place, Pullout, Regrasp) and one algorithm folder
(TD3_BC, TD3_HER_BC, BC) it loads RL/Evaluation_model/<Stage>/<Algo>/final_model.zip, runs N
episodes with the deterministic policy, and writes:
  - one JSON line per episode (start/end observation, success, steps, path length)
  - a summary with the success rate and its 95% Wilson interval

Same success rule as the authors' Model_evaluation.py: an episode succeeds when the environment
returns terminated=True. IQL (.d3 files, d3rlpy) is not supported here.

Run the simulator first (Terminal 1), then in Terminal 2 after `loadsurgicai`:
    python3 eval_shipped.py --surgicai ~/projects/SurgicAI --task Approach --algo TD3_BC --episodes 20
"""
import argparse
import glob
import importlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np

MODEL_CLASSES = {
    "TD3_BC": ("RL_algo.td3_BC", "TD3_BC"),
    "TD3_HER_BC": ("RL_algo.td3_BC", "TD3_BC"),  # same class; the folder name is the training variant
    "BC": ("RL_algo.BC", "BC"),
}


def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval for a success rate (the interval your proposal uses)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def authors_reported(rl_dir, task, algo):
    """First 'Success Rate' line from the authors' shipped results file, for comparison."""
    for path in glob.glob(os.path.join(rl_dir, "Evaluation_model", task, algo, "*results.txt")):
        with open(path) as f:
            for line in f:
                if line.startswith("Success Rate"):
                    return line.strip()
    return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surgicai", default="~/projects/SurgicAI", help="path to your SurgicAI fork")
    ap.add_argument("--task", required=True, choices=["Approach", "Insert", "Place", "Pullout", "Regrasp"])
    ap.add_argument("--algo", required=True, choices=sorted(MODEL_CLASSES))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=300, help="step limit per episode (authors use 300)")
    ap.add_argument("--step-source", default="authors", choices=["authors", "env_info"],
                    help="authors = 1 mm / 3 deg / 0.05 jaw per action, as in SurgicAI RL_training_online.py and "
                         "Model_evaluation.py; env_info = Env_info/<Task>_noise_env_info (0.5 mm / 2 deg), used before Nov 27")
    ap.add_argument("--seed", type=int, default=42, help="evaluation seed")
    ap.add_argument("--model", default=None,
                    help="evaluate this .zip instead of the shipped Evaluation_model/<task>/<algo>/final_model.zip "
                         "(e.g. a model from finetune_stage.py); --algo must name its class (TD3_HER_BC or TD3_BC)")
    ap.add_argument("--out", default="~/projects/suturing-project/results", help="folder for the logs")
    ap.add_argument("--scene", default="current", choices=["current", "authors"],
                    help="current = today's SRC scene; authors = the authors' old SRC fork scene")
    ap.add_argument("--trans-tol", type=float, default=None,
                    help="pass limit on position, in cm as SurgicAI compares it (x100 m). Default: Env_info's 0.3 "
                         "(3 mm). The paper and the authors' code use 1 mm for Approach, i.e. 0.1")
    ap.add_argument("--angle-tol-deg", type=float, default=None,
                    help="pass limit on angle in degrees. Default: Env_info's 10")
    args = ap.parse_args()
    from scene_profile import apply_scene
    apply_scene(args.scene)

    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    # SurgicAI's scripts import each other by bare name, so run from the RL folder
    model_override = os.path.abspath(os.path.expanduser(args.model)) if args.model else None  # before chdir
    os.chdir(rl_dir)
    sys.path.insert(0, rl_dir)

    ok = False
    try:
        from stable_baselines3.common.utils import set_random_seed

        set_random_seed(args.seed)
        with open(os.path.join(rl_dir, "Env_info", f"{args.task}_noise_env_info"), "rb") as f:
            env_info = pickle.load(f)
        if args.step_source == "authors":
            # SurgicAI trains and evaluates with these (RL_training_online.py / Model_evaluation.py)
            step_size = np.array([1.0e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05], dtype=np.float32)
        else:
            step_size = np.asarray(env_info["step_size"], dtype=np.float32)
        threshold = list(env_info["threshold"])
        if args.trans_tol is not None:
            threshold[0] = args.trans_tol
        if args.angle_tol_deg is not None:
            threshold[1] = float(np.deg2rad(args.angle_tol_deg))
        print(f"task={args.task} algo={args.algo} episodes={args.episodes} max_steps={args.max_steps}")
        print(f"thresholds (translation cm, angle rad): {threshold} | step_size: {step_size}")

        env_cls = getattr(importlib.import_module(f"{args.task}_env"), f"SRC_{args.task.lower()}")
        env = env_cls(seed=args.seed, render_mode="human", reward_type="sparse",
                      threshold=threshold, max_episode_step=args.max_steps, step_size=step_size)

        mod_name, cls_name = MODEL_CLASSES[args.algo]
        model_path = model_override or os.path.join(rl_dir, "Evaluation_model", args.task, args.algo,
                                                    "final_model.zip")
        print(f"loading {model_path}")
        model = getattr(importlib.import_module(mod_name), cls_name).load(model_path, env=env, device="cpu")

        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(out_dir, f"{args.task}_{args.algo}{'_custom' if model_override else ''}_seed{args.seed}_{stamp}")
        successes, steps_used, lengths = 0, [], []
        t_start = time.time()
        with open(base + ".jsonl", "w") as log:
            for ep in range(args.episodes):
                obs, _ = env.reset()
                start_obs = obs["observation"].round(5).tolist()
                length_mm, success, used = 0.0, False, 0
                for t in range(args.max_steps):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    length_mm += float(np.linalg.norm(action[0:3] * step_size[0:3] * 1000))
                    used = t + 1
                    if terminated:
                        success = True
                        break
                    if truncated:
                        break
                successes += int(success)
                steps_used.append(used)
                if success:
                    lengths.append(length_mm)
                log.write(json.dumps({
                    "episode": ep, "success": success, "steps": used, "path_length_mm": round(length_mm, 2),
                    "start_obs": start_obs, "end_obs": obs["observation"].round(5).tolist(),
                }) + "\n")
                log.flush()
                print(f"episode {ep + 1:3d}/{args.episodes} | success {success!s:5} | steps {used:3d} "
                      f"| running rate {successes}/{ep + 1}")

        n = args.episodes
        lo, hi = wilson_interval(successes, n)
        summary = {
            "task": args.task, "algo": args.algo, "model_path": model_path, "episodes": n, "eval_seed": args.seed,
            "threshold_cm_deg": [threshold[0], round(float(np.degrees(threshold[1])), 2)],
            "successes": successes, "success_rate": successes / n, "wilson95": [round(lo, 3), round(hi, 3)],
            "mean_steps": float(np.mean(steps_used)),
            "mean_path_mm_successful": float(np.mean(lengths)) if lengths else None,
            "seconds": round(time.time() - t_start, 1),
            "authors_reported_5_seed_mean": authors_reported(rl_dir, args.task, args.algo),
            "note": "one shipped checkpoint, one evaluation seed; the authors' number averages 5 trained seeds",
        }
        with open(base + ".summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\nSUMMARY")
        print(json.dumps(summary, indent=2))
        print(f"\nlogs: {base}.jsonl and {base}.summary.json")
        ok = True
    except Exception:
        import traceback

        print("\nEVALUATION FAILED. Copy everything from here down:")
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        # The ROS 2 helper threads abort the interpreter during normal shutdown ("terminate called
        # without an active exception"). Everything is already written, so exit cleanly and skip that.
        os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
