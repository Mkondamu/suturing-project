#!/usr/bin/env python3
"""Diagnose why the shipped Approach policy does not succeed in the ported simulator.

Runs a few episodes and writes EVERYTHING to a log file (default: results/diagnose_approach.log),
printing only short progress lines to the screen. For each episode it records:
  - at reset: the needle position seen by the client, the PSM2 base pose, the commanded start pose,
    the goal pose, and the distance start -> goal (cm and degrees)
  - every 10 steps: closest-goal translation distance (cm), closest-goal angle (deg), jaw angle,
    mean |action|, and seconds spent in model.predict vs env.step
Run (simulator already running):
    python3 diagnose_approach.py --surgicai ~/projects/SurgicAI --episodes 2
"""
import argparse
import importlib
import os
import pickle
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surgicai", default="~/projects/SurgicAI")
    ap.add_argument("--algo", default="TD3_BC", choices=["TD3_BC", "TD3_HER_BC", "BC"])
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--step-source", default="authors", choices=["authors", "env_info"],
                    help="authors = 1 mm / 3 deg / 0.05 jaw per action, as in SurgicAI RL_training_online.py and "
                         "Model_evaluation.py; env_info = Env_info/<Task>_noise_env_info (0.5 mm / 2 deg), used before Nov 27")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="~/projects/suturing-project/results/diagnose_approach.log")
    ap.add_argument("--scene", default="current", choices=["current", "authors"],
                    help="current = today's SRC scene; authors = the authors' old SRC fork scene")
    args = ap.parse_args()
    from scene_profile import apply_scene
    apply_scene(args.scene)

    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    log_path = os.path.expanduser(args.log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.chdir(rl_dir)
    sys.path.insert(0, rl_dir)
    logf = open(log_path, "w")

    def log(msg, screen=False):
        logf.write(msg + "\n")
        logf.flush()
        if screen:
            print(msg, flush=True)

    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    try:
        from stable_baselines3.common.utils import set_random_seed

        set_random_seed(args.seed)
        with open(os.path.join(rl_dir, "Env_info", "Approach_noise_env_info"), "rb") as f:
            info_ = pickle.load(f)
        if args.step_source == "authors":
            # SurgicAI trains and evaluates with these (RL_training_online.py / Model_evaluation.py)
            step_size = np.array([1.0e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05], dtype=np.float32)
        else:
            step_size = np.asarray(info_["step_size"], dtype=np.float32)
        from Approach_env import SRC_approach

        env = SRC_approach(seed=args.seed, render_mode="human", reward_type="sparse",
                           threshold=info_["threshold"], max_episode_step=args.max_steps, step_size=step_size)
        from RL_algo.td3_BC import TD3_BC
        from RL_algo.BC import BC

        cls = BC if args.algo == "BC" else TD3_BC
        model = cls.load(os.path.join(rl_dir, "Evaluation_model", "Approach", args.algo, "final_model.zip"),
                         env=env, device="cpu")
        log(f"thresholds (cm, rad) = {info_['threshold']}  step_size = {step_size}", True)
        log(f"SURGICAI_SIM_POS_DIV = {os.environ.get('SURGICAI_SIM_POS_DIV', '1.0 (default)')}", True)

        for ep in range(args.episodes):
            obs, _ = env.reset()
            time.sleep(1.0)  # let the needle settle, then re-read the goal
            needle_p = env.needle_kin.get_pose().p
            base = env.psm_list[1].get_T_b_w()
            goal = env.goal_obs
            start = env.psm_goal_list[1]
            log(f"\n=== episode {ep} ===", True)
            log(f"needle position seen by client (m): {np.array([needle_p[0], needle_p[1], needle_p[2]])}")
            log(f"PSM2 base position in world (m)  : {np.array([base.p[0], base.p[1], base.p[2]])}")
            log(f"start (commanded, base frame, m/rad): {start}")
            log(f"goal  (base frame, m/rad)           : {goal}")
            d_cm = np.linalg.norm((goal[:3] - start[:3])) * 100
            d_deg = np.degrees(np.linalg.norm(goal[3:6] - start[3:6]))
            log(f"start->goal distance: {d_cm:.2f} cm, angle {d_deg:.1f} deg "
                f"(max reach in 300 steps ~ {300 * step_size[0] * 100:.1f} cm per axis)", True)
            t_pred = t_step = 0.0
            acts = []
            for t in range(args.max_steps):
                t0 = time.time()
                action, _ = model.predict(obs, deterministic=True)
                t1 = time.time()
                obs, r, terminated, truncated, info = env.step(action)
                t2 = time.time()
                t_pred += t1 - t0
                t_step += t2 - t1
                acts.append(np.abs(action))
                if t % 10 == 0 or terminated:
                    mt = getattr(env, "min_trans", float("nan"))
                    ma = np.degrees(getattr(env, "min_angle", float("nan")))
                    log(f"step {t:3d} | min dist {mt:7.3f} cm | min angle {ma:7.2f} deg | "
                        f"jaw {env.jaw_angle_list[1]:.3f} | mean|a| {np.mean(acts[-10:], axis=0).round(2)} | "
                        f"predict {t_pred:.2f}s step {t_step:.2f}s")
                if terminated or truncated:
                    break
            log(f"episode {ep}: success={terminated} steps={t + 1} predict_total={t_pred:.1f}s "
                f"env_step_total={t_step:.1f}s", True)
        log("\nDONE. Log file: " + log_path, True)
    except Exception:
        import traceback

        log("DIAGNOSTIC FAILED:\n" + traceback.format_exc(), True)
    finally:
        logf.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
