#!/usr/bin/env python3
"""Fine-tune one shipped SurgicAI stage policy (default Pullout) from the authors' checkpoint.

This is the proposal's boundary-matching method (C) and its extra-training control (A'):
  --starts chain     every training episode starts from a REAL hand-off: the shipped policies run
                     Approach -> ... -> the stage before, on SurgicAI's chain env (SRC_low_level), and the
                     stage being trained takes over from wherever they left the arms and needle.
                     Episodes whose earlier stages fail are thrown away and a new start is drawn.
  --starts original  the authors' own single-stage env (e.g. Pullout_env.SRC_pullout), i.e. the same
                     starts the shipped policy was trained on. Same budget, so it is control A'.

Both start from shipped weights (--init, default Evaluation_model/<Stage>/TD3_HER_BC/final_model.zip)
and use the authors' TD3_HER_BC settings (algorithm_configs_online.py) with the authors' expert demos
(Expert_traj/<Stage>/all_episodes_merged.pkl) kept in the BC loss, which anchors the policy to its
original behaviour while it adapts.

Training start seeds are 9_000_000 + 100_000 * seed + k, so they never overlap the evaluation starts of eval_chain.py
(seed * 1000 + i). Every training episode is logged to <out>/train_episodes.jsonl.

Run the matched-scene simulator first, then after `loadsurgicai`:
    python3 finetune_stage.py --stage Pullout --starts chain --timesteps 20000
and evaluate the result with
    python3 eval_chain.py --episodes 50 --limits paper --models Pullout=<out>/final_model.zip
"""
import argparse
import importlib
import json
import os
import pickle
import sys
import time

import gymnasium as gym
import numpy as np

from eval_chain import STAGES, load_limits, load_steps, errors, FAST_LOAD, prealign_arm

TRAIN_SEED_BASE = 9_000_000
# The authors' single-stage pass limits (RL/Env_info/<Stage>_noise_env_info), cm and deg.
AUTHORS_STAGE_LIMITS = {"Approach": (0.3, 10), "Place": (0.5, 10), "Insert": (0.1, 5),
                        "Regrasp": (0.1, 10), "Pullout": (0.5, 5)}


# --reward zones: rings around the goal, as multiples of the pass limits. Inside the limits the stage passes and the
# episode ends. Every ring pays more than the one outside it, but every non-passing step is NEGATIVE, so the best
# thing to do is to finish (hovering in an inner ring still costs reward each step).
ZONE_RINGS = [(2, -0.2), (3, -0.4), (5, -0.6), (10, -0.8)]   # (x limit, reward per step); outside all: -1.0


def stage_reward(achieved_goal, desired_goal, kind, trans_tol, angle_tol):
    """Reward for a batch of goals (cm, rad), shared by both training envs and HER relabelling.
    sparse  0 on pass, -1 otherwise (authors' default)
    dense   -(dist/100 + angle/10), the authors' subtask_env dense reward
    zones   0 on pass; -0.2 within 2x the limits, -0.4 within 3x, -0.6 within 5x, -0.8 within 10x, -1 outside;
            plus the dense term, so it also gets credit for moving closer inside a ring
    smooth  0 on pass, else -min(1, max(dist/limit, angle/limit) / 10): a continuous version of the rings. The worse of
            distance and angle sets the reward, so whichever is further from its limit always gets a pull
            (zones gives the angle almost no slope between ring edges: about 0.002 per degree)
    shaped  same as zones (kept so older commands still run). The first version paid +0.5 per step near the
            goal, which made hovering near the goal worth more than passing (the episode ends on a pass).
    """
    a = np.asarray(achieved_goal).reshape(-1, 7)
    d = np.asarray(desired_goal).reshape(-1, 7)
    trans = np.linalg.norm(a[:, 0:3] - d[:, 0:3], axis=1)
    ang = np.linalg.norm(a[:, 3:6] - d[:, 3:6], axis=1)
    inside = (trans <= trans_tol) & (ang <= angle_tol)
    if kind == "sparse":
        return np.where(inside, 0.0, -1.0).astype(np.float32)
    if kind == "smooth":
        worse = np.maximum(trans / trans_tol, ang / angle_tol)
        return np.where(inside, 0.0, -np.minimum(1.0, worse / 10.0)).astype(np.float32)
    dense = -(trans / 100 + ang / 10)
    if kind == "dense":
        return dense.astype(np.float32)
    ring = np.full(trans.shape, -1.0)
    for mult, value in reversed(ZONE_RINGS):     # outer rings first, inner rings overwrite
        ring = np.where((trans <= mult * trans_tol) & (ang <= mult * angle_tol), value, ring)
    return np.where(inside, 0.0, ring + dense).astype(np.float32)


class ChainHandoffEnv(gym.Env):
    """Gym env whose episodes are the target stage, started from a live chain hand-off."""

    def __init__(self, inner, stage_idx, upstream_models, max_steps, trans_tol, angle_tol_rad, log, train_seed,
                 upstream_max_steps=150, reward_type="sparse", next_model=None, next_steps=0, next_penalty=5.0,
                 prealign=0.0, prealign_stages=()):
        self.inner = inner
        # --prealign: the same wrist turn eval_chain.py --prealign does before these stages, so training starts
        # look like the hand-offs the evaluated controller produces
        self.prealign, self.prealign_stages = prealign, set(prealign_stages)
        # --next-check: when this stage passes, the frozen NEXT stage runs from the hand-off; if it fails, the passing
        # step's reward drops by next_penalty. So a pass that leaves a bad hand-off is worth less than a good one.
        self.next_model, self.next_steps, self.next_penalty = next_model, next_steps, next_penalty
        self.next_ok = None
        self.next_stats = [0, 0]                 # [checks, next-stage passes]
        self.reward_type = reward_type
        self.seed_base = TRAIN_SEED_BASE + train_seed * 100_000   # each training seed sees its own starts
        self.k = stage_idx                      # 0-based index into STAGES
        self.upstream = upstream_models         # frozen shipped policies for stages before k
        self.max_steps = max_steps
        self.upstream_max_steps = upstream_max_steps
        self.trans_tol = trans_tol
        self.angle_tol = angle_tol_rad
        self.log = log
        self.observation_space = inner.observation_space
        self.action_space = inner.action_space
        self.draws = 0
        self.episode = -1
        self.t = 0
        self.start = None
        self.best = None

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        # sparse is the authors' single-stage scale (0/-1), not the chain env's 1/0, which would shift every
        # Q target by +1 per step (seed 1 of Nov 27 collapsed this way)
        return stage_reward(achieved_goal, desired_goal, self.reward_type, self.trans_tol, self.angle_tol)

    def _run_upstream(self):
        """Run stages before k with the frozen policies. True if all of them passed."""
        env = self.inner
        for j, model in enumerate(self.upstream):
            env.task_update(j + 1)
            self._maybe_prealign(j)
            obs = env.obs
            for _ in range(self.upstream_max_steps):
                action, _ = model.predict(obs, deterministic=True)
                action[-1] = 0
                obs, _, _, _, _ = env.step(action)
                if env.subtask_completion:
                    break
            if not env.subtask_completion:
                return False, STAGES[j]
        return True, None

    def _maybe_prealign(self, j):
        """Turn the active arm's wrist toward stage j's goal, as eval_chain.py --prealign does at a stage start."""
        if self.prealign <= 0 or STAGES[j] not in self.prealign_stages:
            return
        arm = 0 if j + 1 >= 4 else 1                  # Regrasp/Pullout use psm1, the others psm2
        a0, a1 = prealign_arm(self.inner, arm, self.prealign)
        self.inner.step(np.zeros(7, dtype=np.float32))  # refresh the observation from the turned pose
        if a1 < a0:
            print(f"  prealign: {STAGES[j]} start angle {a0:.0f} -> {a1:.0f} deg")

    def reset(self, seed=None, options=None):
        self._finish_episode()
        while True:
            start_seed = self.seed_base + self.draws
            self.draws += 1
            np.random.seed(start_seed)
            self.inner.reset()
            ok, failed = self._run_upstream()
            if ok:
                break
            self.log.write(json.dumps({"start_seed": start_seed, "discarded": True, "upstream_failed": failed}) + "\n")
            self.log.flush()
        # env.reset() and the needle draw use the global numpy RNG, and so does SB3's action noise:
        # re-seed it per training seed so different --seed runs explore differently.
        np.random.seed((start_seed * 7919 + 12345) % (2 ** 32))
        self.inner.task_update(self.k + 1)      # as eval_chain.py: first obs is what the env holds at the switch
        self._maybe_prealign(self.k)
        self.episode += 1
        self.t = 0
        self.start_seed = start_seed
        self.start = None
        self.best = None
        self.passed = False
        self.next_ok = None
        return self.inner.obs, {"is_success": False}

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        action[-1] = 0                          # jaw is scripted by the env, as in eval_chain.py
        obs, _, _, _, _ = self.inner.step(action)
        self.t += 1
        trans, ang = errors(self.inner)
        if self.t == 1:
            self.start = (round(trans, 4), round(ang, 3))
        if self.best is None or max(trans / self.trans_tol, np.radians(ang) / self.angle_tol) < self.best[2]:
            self.best = (round(trans, 4), round(ang, 3), max(trans / self.trans_tol, np.radians(ang) / self.angle_tol))
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"])[0])
        terminated = bool(self.inner.subtask_completion)
        self.passed = self.passed or terminated
        if terminated and self.next_model is not None:
            self.end = (round(trans, 4), round(ang, 3))     # this stage's end, before the next stage moves the arms
            self.next_ok = self._run_next()
            self.next_stats[0] += 1
            self.next_stats[1] += int(self.next_ok)
            if not self.next_ok:
                reward -= self.next_penalty
            print(f"  next-stage check: {STAGES[self.k + 1]} {'pass' if self.next_ok else 'FAIL'} "
                  f"(running {self.next_stats[1]}/{self.next_stats[0]})")
        truncated = (not terminated) and self.t >= self.max_steps
        return obs, reward, terminated, truncated, {"is_success": terminated}

    def _run_next(self):
        """Run the frozen next stage from the current hand-off, as eval_chain.py would. True if it passes.
        The episode has already ended, so the state it leaves behind is thrown away at the next reset."""
        env = self.inner
        env.task_update(self.k + 2)
        obs = env.obs
        for _ in range(self.next_steps):
            action, _ = self.next_model.predict(obs, deterministic=True)
            action[-1] = 0
            obs, _, _, _, _ = env.step(action)
            if env.subtask_completion:
                return True
        return False

    def _finish_episode(self):
        if self.episode < 0 or self.start is None:
            return
        trans, ang = errors(self.inner)
        self.log.write(json.dumps({
            "episode": self.episode, "start_seed": self.start_seed, "passed": self.passed, "steps": self.t,
            "start": self.start, "best": self.best[:2], "end": self.end if self.next_ok is not None else
            (round(trans, 4), round(ang, 3)), "next_ok": self.next_ok,
        }) + "\n")
        self.log.flush()

    def close(self):
        self._finish_episode()


class OriginalStartEnv(gym.Wrapper):
    """The authors' single-stage env with jaw zeroed and a step limit, logged like ChainHandoffEnv."""

    def __init__(self, inner, max_steps, log, reward_type="sparse", trans_tol=None, angle_tol_rad=None):
        super().__init__(inner)
        self.max_steps, self.log, self.t, self.episode, self.passed = max_steps, log, 0, -1, False
        self.reward_type, self.trans_tol, self.angle_tol = reward_type, trans_tol, angle_tol_rad
        self.start = self.best = self.last = None

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        return stage_reward(achieved_goal, desired_goal, self.reward_type, self.trans_tol, self.angle_tol)

    @staticmethod
    def _err(obs):
        a, d = obs["achieved_goal"], obs["desired_goal"]
        return (round(float(np.linalg.norm(a[0:3] - d[0:3])), 4),
                round(float(np.degrees(np.linalg.norm(a[3:6] - d[3:6]))), 3))

    def _write(self):
        if self.episode >= 0 and self.start is not None:
            self.log.write(json.dumps({"episode": self.episode, "passed": self.passed, "steps": self.t,
                                       "start": self.start, "best": self.best[:2], "end": self.last}) + "\n")
            self.log.flush()

    def reset(self, **kwargs):
        self._write()
        self.episode += 1
        self.t, self.passed = 0, False
        self.start = self.best = self.last = None
        return self.env.reset(**kwargs)

    def close(self):
        self._write()
        return super().close()

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        action[-1] = 0
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"])[0])
        self.t += 1
        self.last = self._err(obs)
        if self.t == 1:
            self.start = self.last
        score = max(self.last[0] / self.trans_tol, np.radians(self.last[1]) / self.angle_tol)
        if self.best is None or score < self.best[2]:
            self.best = (*self.last, score)
        self.passed = self.passed or bool(info.get("is_success", False))
        truncated = truncated or (not terminated and self.t >= self.max_steps)
        return obs, reward, terminated, truncated, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surgicai", default="~/projects/SurgicAI")
    ap.add_argument("--stage", default="Pullout", choices=STAGES[1:])
    ap.add_argument("--starts", default="chain", choices=["chain", "original"])
    ap.add_argument("--timesteps", type=int, default=20000, help="environment steps of fine-tuning")
    ap.add_argument("--save-freq", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1, help="training seed (network init / noise); use 1..5")
    ap.add_argument("--max-steps", type=int, default=300, help="step limit of the stage being trained")
    ap.add_argument("--upstream-max-steps", type=int, default=150,
                    help="step limit for the frozen earlier stages when building a hand-off. In the Nov 27 chain "
                         "runs every pass took at most 112 steps, so 150 drops no hand-off that would pass and "
                         "saves time on failed draws")
    ap.add_argument("--trans-tol", type=float, default=None, help="training pass distance, cm (default: authors')")
    ap.add_argument("--angle-tol-deg", type=float, default=None, help="training pass angle, deg (default: authors')")
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="learning rate for fine-tuning (authors trained from scratch at 2e-4, too big to start "
                         "from a trained policy: Nov 27-28 runs at 2e-4 collapsed within 4 episodes)")
    ap.add_argument("--learning-starts", type=int, default=0,
                    help="SB3 takes fully RANDOM actions for this many steps before using the policy "
                         "(authors' default 100); 0 = act with the shipped policy from step 1")
    ap.add_argument("--actor-freeze-steps", type=int, default=0,
                    help="train only the critic for this many env steps, so it adapts to the new starts before "
                         "the actor is allowed to change")
    ap.add_argument("--reward", default="sparse", choices=["sparse", "dense", "zones", "smooth", "shaped"],
                    help="sparse: 0 on pass, -1 otherwise (authors' default). dense: -(dist/100 + angle/10). zones: "
                         "rings around the goal (-0.2 within 2x the limits ... -1 outside, 0 on pass) plus the dense "
                         "term. smooth: -min(1, max(dist/limit, angle/limit)/10), continuous rings. shaped: same as zones. The authors' own chain (Low_env_init.py) loaded dense-reward "
                         "Approach, Regrasp and Pullout policies that were never released")
    ap.add_argument("--init", default="TD3_HER_BC", choices=["TD3_HER_BC", "TD3_BC", "none"],
                    help="which shipped checkpoint to start from. TD3_HER_BC (default) was trained with these exact "
                         "settings and has a trained critic. The shipped TD3_BC was trained with demo_ratio=1.0, "
                         "which in td3_BC.train skips the critic entirely (pure behaviour cloning): its critic is "
                         "untrained, so fine-tuning it with an RL loss drives the actor with a random Q")
    ap.add_argument("--next-check", type=int, default=0,
                    help="skill-chaining reward: after each pass, run the frozen NEXT stage for up to N steps from the "
                         "hand-off; if it fails, the passing step's reward is lowered by --next-penalty. 0 = off. "
                         "Not for Pullout (last stage)")
    ap.add_argument("--next-penalty", type=float, default=5.0,
                    help="reward taken off a pass whose hand-off the next stage then fails (default 5)")
    ap.add_argument("--next-algo", default="TD3_HER_BC", choices=["TD3_HER_BC", "TD3_BC", "BC"],
                    help="shipped checkpoint for the frozen next stage")
    ap.add_argument("--upstream-algo", default="TD3_BC", choices=["TD3_HER_BC", "TD3_BC", "BC"],
                    help="shipped checkpoints for the frozen earlier stages that build each hand-off")
    ap.add_argument("--upstream-models", default=None,
                    help="per-stage algo for the frozen upstream stages, e.g. Place=TD3_HER_BC (others: --upstream-algo)")
    ap.add_argument("--prealign", type=float, default=0,
                    help="deg; turn the wrist to this angle from the goal before --prealign-stages (as eval_chain.py)")
    ap.add_argument("--prealign-stages", default="Place,Pullout")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="~/projects/suturing-project/results/finetune")
    ap.add_argument("--scene", default="current", choices=["current", "authors"])
    args = ap.parse_args()

    from scene_profile import apply_scene
    apply_scene(args.scene)

    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    os.chdir(rl_dir)
    sys.path.insert(0, rl_dir)
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.utils import set_random_seed
    from algorithm_configs_online import get_algorithm_config
    set_random_seed(args.seed)

    k = STAGES.index(args.stage)
    d_trans, d_angle = AUTHORS_STAGE_LIMITS[args.stage]
    trans_tol = args.trans_tol if args.trans_tol is not None else d_trans
    angle_deg = args.angle_tol_deg if args.angle_tol_deg is not None else d_angle
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(os.path.expanduser(args.out), f"{args.stage}_{args.starts}{'' if args.reward == 'sparse' else '_' + args.reward}"
                       f"{'_scratch' if args.init == 'none' else ''}{'_next' if args.next_check else ''}"
                       f"{'_prealign%d' % args.prealign if args.prealign else ''}{'_mixed' if args.upstream_models else ''}"
                       f"_seed{args.seed}_{stamp}")
    os.makedirs(out, exist_ok=True)
    config = {**vars(args), "trans_tol_cm": trans_tol, "angle_tol_deg": angle_deg, "out_dir": out,
              "train_seed_base": TRAIN_SEED_BASE}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=2))
    log = open(os.path.join(out, "train_episodes.jsonl"), "w")
    steps1 = load_steps("authors", rl_dir)[:7]

    if args.starts == "chain":
        from Low_level_env_complete import SRC_low_level
        limits = load_limits("paper", rl_dir)
        limits[2 * k], limits[2 * k + 1] = trans_tol, np.deg2rad(angle_deg)
        inner = SRC_low_level(seed=args.seed, render_mode="human", reward_type="sparse", threshold=limits,
                              max_episode_step=10 ** 9, step_size=load_steps("authors", rl_dir))
        from eval_shipped import MODEL_CLASSES

        def load_frozen(stage, algo):
            mod_name, cls_name = MODEL_CLASSES[algo]
            cls = getattr(importlib.import_module(mod_name), cls_name)
            path = os.path.join(rl_dir, "Evaluation_model", stage, algo, "final_model.zip")
            print(f"frozen {stage}: {path}")
            return cls.load(path, env=inner, device="cpu", custom_objects=FAST_LOAD)

        up_algo = {s: args.upstream_algo for s in STAGES}
        if args.upstream_models:
            for item in args.upstream_models.split(","):
                st, algo = item.split("=")
                if st not in STAGES or algo not in MODEL_CLASSES:
                    sys.exit(f"--upstream-models: bad entry {item!r}")
                up_algo[st] = algo
        upstream = [load_frozen(stage, up_algo[stage]) for stage in STAGES[:k]]
        next_model = None
        if args.next_check:
            if k + 1 >= len(STAGES):
                sys.exit("--next-check needs a next stage; Pullout is the last one")
            next_model = load_frozen(STAGES[k + 1], args.next_algo)
        env = ChainHandoffEnv(inner, k, upstream, args.max_steps, trans_tol, np.deg2rad(angle_deg), log, args.seed,
                              args.upstream_max_steps, args.reward, next_model, args.next_check, args.next_penalty,
                              args.prealign, [x for x in args.prealign_stages.split(",") if x])
    else:
        module = importlib.import_module(f"{args.stage}_env")
        cls = getattr(module, f"SRC_{args.stage.lower()}")
        inner = cls(seed=args.seed, render_mode="human", reward_type="sparse",
                    threshold=np.array([trans_tol, np.deg2rad(angle_deg)], dtype=np.float32),
                    max_episode_step=args.max_steps, step_size=steps1)
        env = OriginalStartEnv(inner, args.max_steps, log, args.reward, trans_tol, np.deg2rad(angle_deg))

    with open(os.path.join(rl_dir, "Expert_traj", args.stage, "all_episodes_merged.pkl"), "rb") as f:
        expert = pickle.load(f)
    cfg = get_algorithm_config("TD3_HER_BC", env, args.stage, "sparse" if args.reward == "sparse" else "dense",
                               args.seed, expert)
    params = {**cfg["params"], "tensorboard_log": None, "device": args.device,
              "learning_rate": args.lr, "learning_starts": args.learning_starts}
    model = cfg["class"](**params)
    if args.init == "none":
        print("training from scratch (no shipped weights), as the authors trained each stage")
    else:
        shipped = os.path.join(rl_dir, "Evaluation_model", args.stage, args.init, "final_model.zip")
        model.set_parameters(shipped, exact_match=True, device=model.device)
        print(f"started from shipped weights: {shipped}")

    from stable_baselines3.common.callbacks import BaseCallback, CallbackList

    class FreezeActor(BaseCallback):
        """Make actor optimizer steps no-ops until --actor-freeze-steps env steps have passed."""
        def __init__(self, steps):
            super().__init__()
            self.steps, self.real_step = steps, None

        def _on_training_start(self):
            if self.steps > 0:
                self.real_step = self.model.actor.optimizer.step
                self.model.actor.optimizer.step = lambda *a, **k: None
                print(f"actor frozen for the first {self.steps} steps (critic-only updates)")

        def _on_step(self):
            if self.real_step is not None and self.num_timesteps >= self.steps:
                self.model.actor.optimizer.step = self.real_step
                self.real_step = None
                print(f"actor unfrozen at step {self.num_timesteps}")
            return True

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, progress_bar=False,
                callback=CallbackList([FreezeActor(args.actor_freeze_steps),
                                       CheckpointCallback(save_freq=args.save_freq,
                                                          save_path=os.path.join(out, "checkpoints"),
                                                          name_prefix="model")]))
    model.save(os.path.join(out, "final_model"))
    env.close()
    log.close()
    print(f"\nfinal model: {os.path.join(out, 'final_model.zip')}  ({round(time.time() - t0)} s)")
    if getattr(env, "next_model", None) is not None:
        print(f"next-stage checks: {env.next_stats[1]}/{env.next_stats[0]} hand-offs passed {STAGES[k + 1]}")
    print(f"evaluate:   python3 eval_chain.py --episodes 50 --limits paper "
          f"--models {args.stage}={os.path.join(out, 'final_model.zip')}")


if __name__ == "__main__":
    main()
