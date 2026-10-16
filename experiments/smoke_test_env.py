#!/usr/bin/env python3
"""Smoke test for the SurgicAI -> ROS 2 Jazzy port.

Builds ONE SurgicAI stage environment (Approach) against a running AMBF simulator,
resets it, and takes a few random steps. No trained model needed.

Run the simulator first (Terminal 1), then run this in Terminal 2 after `loadsurgicai`:
    python3 smoke_test_env.py --surgicai ~/projects/SurgicAI --steps 20
"""
import argparse
import os
import pickle
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surgicai", default="~/projects/SurgicAI", help="path to your SurgicAI fork")
    ap.add_argument("--steps", type=int, default=20, help="number of random steps to take")
    ap.add_argument("--scene", default="current", choices=["current", "authors"],
                    help="current = today's SRC scene; authors = the authors' old SRC fork scene")
    args = ap.parse_args()
    from scene_profile import apply_scene
    apply_scene(args.scene)

    # SurgicAI's scripts import each other by bare name (e.g. `from subtask_env import ...`),
    # so they must run with the RL folder as the working directory and on sys.path.
    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    os.chdir(rl_dir)
    sys.path.insert(0, rl_dir)

    # Authors' saved settings for the Approach stage (step size, success threshold, episode length)
    with open(os.path.join(rl_dir, "Env_info", "Approach_noise_env_info"), "rb") as f:
        env_info = pickle.load(f)
    print("env_info keys:", list(env_info.keys()))
    print("step_size:", env_info["step_size"], "| threshold:", env_info["threshold"],
          "| max_timestep:", env_info["max_timestep"])

    try:
        from Approach_env import SRC_approach

        print("\n[1/3] Building environment (connects to the simulator)...")
        t0 = time.time()
        env = SRC_approach(
            seed=42,
            render_mode="human",
            reward_type="sparse",
            threshold=env_info["threshold"],
            max_episode_step=int(env_info["max_timestep"]),
            step_size=env_info["step_size"],
        )
        print(f"      built in {time.time() - t0:.1f} s")

        print("\n[2/3] Resetting...")
        obs, info = env.reset()
        print("      observation keys:", list(obs.keys()))
        print("      observation shape:", obs["observation"].shape, "| info:", info)

        # The needle listener starts at an all-zero pose and only changes when it receives messages.
        # If it stays at zero, it is subscribed to the wrong topic and every observation is wrong.
        time.sleep(1.0)
        needle_p = env.needle_kin.get_pose().p
        print("      needle position seen by listener:", [round(needle_p[i], 4) for i in range(3)])
        if max(abs(needle_p[i]) for i in range(3)) < 1e-9:
            raise RuntimeError("Needle listener never received data (pose still all zeros). "
                               "Check the topic with: ros2 topic list | grep -i needle")

        print(f"\n[3/3] Taking {args.steps} random steps...")
        t0 = time.time()
        for i in range(args.steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"      step {i + 1:3d} | reward {reward:6.2f} | terminated {terminated} "
                  f"| truncated {truncated} | info {info}")
            if terminated or truncated:
                obs, info = env.reset()
        dt = (time.time() - t0) / max(args.steps, 1)
        print(f"\nSMOKE TEST PASSED: {args.steps} steps, {dt:.3f} s per step")
    except Exception:
        print("\nSMOKE TEST FAILED. Copy everything from here down:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
