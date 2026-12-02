#!/usr/bin/env python3
"""Run the full five-stage SurgicAI chain with the authors' shipped policies and log every hand-off.

Stages run in a fixed surgical order (Approach -> Place -> Insert -> Regrasp -> Pullout), because the
paper's learned high-level controller was never released. Each stage gets up to --max-steps actions;
if it doesn't pass by then, the episode stops there. The environment is SurgicAI's own
RL/Low_level_env_complete.py (SRC_low_level), so pass rules and goal points are the authors'.

For every stage the log records the hand-off it received and what it left:
  start: distance and angle to its goal after its first action, needle pose, both arm goals
  end:   final distance and angle to its goal, passed or not, steps used
Episode i always uses start seed (--seed * 1000 + i), so two runs with the same --seed see the same
needle starts. That gives a replay test and paired comparisons between conditions.

Pass limits (--limits):
  paper  SurgicAI paper Sec. 3.3: 1 mm/10, 5 mm/10, 5 mm/10, 2 mm/15, 5 mm/20 deg
  code   authors' RL/Env_info/threshold_high_level_complete.txt: 1 mm/10, 5 mm/10, 1 mm/5, 2 mm/40, 5 mm/5 deg
Action step (--step-source):
  authors     1 mm / 3 deg / 0.05 jaw for every stage (RL_training_online.py, Model_evaluation.py)
  chain_file  the authors' RL/Env_info/high_level_step_size.txt (0.5 mm / 2 deg, Insert 0.2 mm, ...)

--retries N gives each episode N extra stage attempts, a simple stand-in for the paper's unreleased
high-level controller, which re-chooses a stage after every try (High_level_env.py: up to 200 steps a try).

--backup N is our scripted stage chooser: when Place or Pullout fails, the chain steps back to Approach or
Regrasp for a fresh hand-off and then goes forward again, at most N times per episode (no training needed).

--rewind N is controller v2: a failed Place or Pullout moves its arm back to its pose at the start of the stage,
gripper still closed (opening it lost the needle every time under --backup), with tries capped at --try-steps.

Data-driven controller (Dec 1, 2026): --prealign-deg sets the wrist-turn target per stage and --rewind-stages
picks which stages may be retried. Both come from the R3 logs of seeds 42-44 (2,000+ stage tries):
  Pullout tries that start at >= 100 deg from the goal passed 0 of 172; 90-99 deg 51 of 190; 80-89 deg 44 of 78;
  under 80 deg 8 of 9. R3 turned the wrist to 100 deg, so most Pullout retries started where it never passes.
  Insert fails only by ending 10-11 deg from the goal (limit 10) and was never retried.
  Suggested: --prealign 100 --prealign-deg Pullout=70 --rewind 6 --rewind-stages Place,Insert,Pullout --try-steps 100

Tissue-aware turn (Dec 2): the 70 deg turn above passed 97/100 by the benchmark but only 52/100 with the needle on
target: SurgicAI sets the Pullout goal from the grip BEFORE the turn, and turning in place changes the grip while the
needle is in tissue (and twists/drags it). --roll-align Pullout rolls the gripper about the needle's own arc axis
instead (the needle follows its track; capped by --roll-max), and --refresh-goal Pullout recomputes the goal after
the turn. Each roll logs the needle's actual roll / tilt / drag.

Imitation (Dec 2): --record-demos saves every Pullout step (the observation the policy saw and the action taken,
including the wrist roll, done through env.step so it is expressed as ordinary actions) to
results/demos/<run>.demos.jsonl, one line per try. train_bc_pullout.py keeps the tries of strict passes and teaches a
Pullout policy to do the roll and the pull by itself. Record on NEW seeds (e.g. 100+), never on test seeds 43-48:
    --roll-align Pullout --prealign-deg Pullout=70 --record-demos --seed 100     (B only, no --refresh-goal)
Test the learned policy without the scripted Pullout turn:
    --models ...,Pullout=<bc.zip> --prealign-stages Place --stage-steps Pullout=150

--trace writes every step to <base>.trace.jsonl (commanded vs measured pose of the active arm, needle
pose, action), to see where a stage goes wrong. Use it on a few episodes, e.g. --first 0 --episodes 5.

Run the matched-scene simulator first, then after `loadsurgicai`:
    python3 eval_chain.py --episodes 50 --limits paper
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

from eval_shipped import MODEL_CLASSES, wilson_interval

STAGES = ["Approach", "Place", "Insert", "Regrasp", "Pullout"]  # env task 1..5
# Policy-only loading for evaluation. The shipped TD3_HER_BC zips carry the authors' full demo set inside their replay
# buffer settings (about 15 MB) and a 1e6-step HER buffer; rebuilding that takes minutes per model and is never used
# by predict(). Replacing those saved settings with a 1-step plain buffer loads the same policy weights in seconds.
from stable_baselines3.common.buffers import DictReplayBuffer
FAST_LOAD = {"replay_buffer_class": DictReplayBuffer, "replay_buffer_kwargs": {}, "buffer_size": 1}
# --backup: when one of these stages fails, redo the stage before it to get a fresh hand-off, then try again.
# Place -> Approach: re-grasp the needle (task_update(1) opens the jaw). Pullout -> Regrasp: re-grasp the tip.
# Insert and Regrasp are not backed up: the needle is already through the tissue.
BACKUP = {"Place": "Approach", "Pullout": "Regrasp"}
# --rewind (controller v2): when one of these stages fails, move the active arm back to where it was when the stage
# started, WITHOUT opening the gripper, and try the stage again. Built from the Nov 30 --backup run: every
# step-back that opened the jaw lost the needle (re-Approach 0/23, re-Regrasp 0/19).
REWIND_STAGES = {"Place", "Pullout"}
PAPER_LIMITS = [0.1, 10, 0.5, 10, 0.5, 10, 0.2, 15, 0.5, 20]  # cm, deg per stage


def load_limits(kind, rl_dir):
    if kind == "paper":
        vals = PAPER_LIMITS
        return np.array([v if i % 2 == 0 else np.deg2rad(v) for i, v in enumerate(vals)], dtype=np.float32)
    return np.loadtxt(os.path.join(rl_dir, "Env_info", "threshold_high_level_complete.txt"), dtype=np.float32)


def load_steps(kind, rl_dir):
    if kind == "authors":
        one = [1.0e-3] * 3 + [np.deg2rad(3)] * 3 + [0.05]
        return np.array(one * 5, dtype=np.float32)
    return np.loadtxt(os.path.join(rl_dir, "Env_info", "high_level_step_size.txt"), dtype=np.float32)


def errors(env):
    """Distance (cm, as SurgicAI compares it) and angle (deg) from the active arm to the stage goal."""
    a, d = env.obs["achieved_goal"], env.obs["desired_goal"]
    return float(np.linalg.norm(a[0:3] - d[0:3])), float(np.degrees(np.linalg.norm(a[3:6] - d[3:6])))


def snapshot(env):
    trans_cm, angle_deg = errors(env)
    return {
        "trans_cm": round(trans_cm, 4), "angle_deg": round(angle_deg, 3),
        "goal": np.round(env.obs["desired_goal"], 5).tolist(),
        "needle_world": np.round(env.Frame2Vec(env.needle_kin.get_pose()), 5).tolist(),
        "psm1_goal": np.round(env.psm_goal_list[0], 5).tolist(),
        "psm2_goal": np.round(env.psm_goal_list[1], 5).tolist(),
    }


def trace_row(env, t, action):
    """One step of a traced stage: commanded vs measured pose of the active arm, and the needle."""
    from surgical_robotics_challenge.utils.utilities import convert_mat_to_frame
    i = env.psm_controller - 1
    measured = env.Frame2Vec(convert_mat_to_frame(env.psm_list[i].measured_cp()))
    trans_cm, angle_deg = errors(env)
    return {
        "t": t, "arm": i + 1, "trans_cm": round(trans_cm, 4), "angle_deg": round(angle_deg, 3),
        "action": np.round(action, 4).tolist(),
        "commanded": np.round(env.psm_goal_list[i][:6], 5).tolist(),
        "measured": np.round(measured, 5).tolist(),
        "cmd_minus_meas_mm": round(float(np.linalg.norm(env.psm_goal_list[i][:3] - measured[:3])) * 1000, 3),
        "needle_world": np.round(env.Frame2Vec(env.needle_kin.get_pose()), 5).tolist(),
    }


class DemoTap:
    """--record-demos: wraps env.step so every step taken while .on is True is stored as (observation the policy saw,
    action, phase). Steps that bypass env.step (rewind moves) are not recorded."""

    def __init__(self, env):
        self.env, self.on, self.phase, self.steps = env, False, "policy", []
        self._step = env.step
        env.step = self.step

    def step(self, action):
        if self.on:
            o = self.env.obs
            self.steps.append({"phase": self.phase, "a": np.round(np.asarray(action, dtype=np.float64), 6).tolist(),
                               "o": np.round(o["observation"], 6).tolist(),
                               "ag": np.round(o["achieved_goal"], 6).tolist(),
                               "dg": np.round(o["desired_goal"], 6).tolist()})
        return self._step(action)

    def take(self):
        out, self.steps = self.steps, []
        return out


def rewind_arm(env, arm, saved, n=40, noise_mm=0.0, rng=None):
    """Move arm (0 = psm1, 1 = psm2) from its current commanded pose back to `saved` in n small steps, jaw unchanged.
    Commanded roll/pitch/yaw can be wound past 360 deg; aim for the copy of the saved angle nearest the current one,
    so the wrist never unwinds full turns, then set the exact saved value (the same physical pose)."""
    import time as _t
    cur = np.array(env.psm_goal_list[arm], dtype=np.float64)
    target = np.array(saved, dtype=np.float64)
    if noise_mm > 0 and rng is not None:
        target[0:3] += rng.uniform(-noise_mm, noise_mm, 3) / 1000.0   # small shift so the retry is not a copy
    near = target.copy()
    near[3:6] += 2 * np.pi * np.round((cur[3:6] - target[3:6]) / (2 * np.pi))
    jaw = float(saved[6])
    for i in range(1, n + 1):
        p = cur + (near - cur) * i / n
        p[6] = jaw
        env.psm_goal_list[arm] = p.astype(np.float32)
        env.psm_step(env.psm_goal_list[arm], arm + 1)
        env.world_handle.update()
        _t.sleep(0.02)
    target[6] = jaw
    env.psm_goal_list[arm] = target.astype(np.float32)
    env.psm_step(env.psm_goal_list[arm], arm + 1)
    _t.sleep(0.5)


def prealign_arm(env, arm, target_deg, n=40):
    """Controller step before a stage starts: turn the wrist part of the way toward the stage goal's orientation so the
    stage starts at most target_deg away from it (the env's own angle measure: norm of the RPY difference). Position
    and jaw are unchanged. Why: in every saved chain run, Place started under 110 deg passed 78 of 84 times and over
    110 deg 33 of 112; the HER Pullout 7 of 10 vs 12 of 67. Each policy only works from part of the start space (its
    'initiation set', as in skill chaining), so the controller moves the hand-off into it before handing over.
    Returns (angle before, angle after) in deg; no move if already inside or the angles look wrapped (> 180 deg)."""
    import time as _t
    # SurgicAI computes a stage's goal on the FIRST step after task_update (update_observation, task_step == 1), so
    # right after task_update env.goal_obs still holds the previous stage's goal. One zero-action step loads it.
    if env.task_step == 0:
        env.step(np.zeros(7, dtype=np.float32))
    cur = np.array(env.psm_goal_list[arm], dtype=np.float64)
    goal = np.array(env.goal_obs, dtype=np.float64)
    before = float(np.degrees(np.linalg.norm(cur[3:6] - goal[3:6])))
    if before <= target_deg or before > 180:
        return before, before
    target = cur.copy()
    target[3:6] = goal[3:6] + (cur[3:6] - goal[3:6]) * (target_deg / before)
    for i in range(1, n + 1):
        p = cur + (target - cur) * i / n
        env.psm_goal_list[arm] = p.astype(np.float32)
        env.psm_step(env.psm_goal_list[arm], arm + 1)
        env.world_handle.update()
        _t.sleep(0.02)
    _t.sleep(0.3)
    after = float(np.degrees(np.linalg.norm(np.array(env.psm_goal_list[arm], dtype=np.float64)[3:6] - goal[3:6])))
    return before, after


def _kdl_to_np(frame):
    """PyKDL Frame -> (3x3 rotation, 3-vector) as numpy."""
    m = np.array([[frame.M[i, j] for j in range(3)] for i in range(3)], dtype=np.float64)
    p = np.array([frame.p[i] for i in range(3)], dtype=np.float64)
    return m, p


def _rpy_to_m(r, p, y):
    """KDL convention (Rotation.RPY / GetRPY): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ \
        np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def _m_to_rpy(m):
    pitch = np.arctan2(-m[2, 0], np.hypot(m[0, 0], m[1, 0]))
    return np.array([np.arctan2(m[2, 1], m[2, 2]), pitch, np.arctan2(m[1, 0], m[0, 0])])


def _axis_rot(axis, ang):
    """Rotation matrix for angle ang (rad) about unit axis (Rodrigues)."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def needle_motion(a, b):
    """Needle pose a -> b (each [x,y,z,r,p,y], world): roll about its own arc axis (deg), tilt of that axis (deg),
    drag of the arc centre (mm). The needle is an arc around its frame origin in the frame's x-y plane
    (utils/needle_kinematics_old.py), so rolling with the centre fixed follows its own track through tissue."""
    d = _rpy_to_m(*a[3:6]).T @ _rpy_to_m(*b[3:6])
    return (float(np.degrees(np.arctan2(d[1, 0], d[0, 0]))), float(np.degrees(np.arccos(np.clip(d[2, 2], -1, 1)))),
            float(np.linalg.norm(np.asarray(b[:3]) - np.asarray(a[:3])) * 1000))


def roll_align_arm(env, arm, target_deg, max_roll_deg=30.0, step_deg=1.0, n=40, use_env_step=False):
    """Tissue-aware wrist turn (option B): instead of turning the wrist in place, roll the gripper about the NEEDLE's
    own arc axis through the arc centre, the way a surgeon rotates a curved needle along its track. With a firm grip the
    needle then slides along its own path instead of twisting or dragging in the tissue. The roll goes in the direction
    that draws the needle out (negative about the needle's z axis, as every Pullout in our logs does), by the smallest
    angle that brings the stage start to target_deg from the goal (the env's angle measure), at most max_roll_deg. If no
    angle reaches the target, the angle with the smallest error is used, if it improves the start by 5 deg or more.
    Returns a dict for the log: angle before/after, roll used, and the needle's actual roll/tilt/drag during the move."""
    import time as _t
    if env.task_step == 0:                      # load this stage's goal first (SurgicAI sets it on the first step)
        env.step(np.zeros(7, dtype=np.float32))
    cur = np.array(env.psm_goal_list[arm], dtype=np.float64)
    goal = np.array(env.goal_obs, dtype=np.float64)
    before = float(np.degrees(np.linalg.norm(cur[3:6] - goal[3:6])))
    needle0 = np.asarray(env.Frame2Vec(env.needle_kin.get_pose()), dtype=np.float64)
    m_wb, p_wb = _kdl_to_np(env.psm_list[arm].get_T_w_b())        # world -> arm base
    m_n, p_n = _kdl_to_np(env.needle_kin.get_pose())               # needle in world
    centre = m_wb @ p_n + p_wb                                     # arc centre in the arm base frame
    axis = m_wb @ m_n[:, 2]                                        # arc axis in the arm base frame
    g_m = _rpy_to_m(*cur[3:6])

    def pose_at(theta):
        r = _axis_rot(axis, theta)
        pos = r @ (cur[0:3] - centre) + centre
        rpy = _m_to_rpy(r @ g_m)
        rpy += 2 * np.pi * np.round((cur[3:6] - rpy) / (2 * np.pi))  # keep the commanded angles unwound like before
        return pos, rpy

    def err(rpy):
        return float(np.degrees(np.linalg.norm(rpy - goal[3:6])))

    best, chosen = (before, 0.0), None
    k = 1
    while k * step_deg <= max_roll_deg + 1e-9:
        th = -np.deg2rad(k * step_deg)
        e = err(pose_at(th)[1])
        if e < best[0]:
            best = (e, th)
        if e <= target_deg:
            chosen = th
            break
        k += 1
    if chosen is None:
        chosen = best[1] if before - best[0] >= 5.0 else 0.0
    out = {"before_deg": round(before, 2), "roll_deg": round(float(np.degrees(chosen)), 1)}
    if before > 180 or chosen == 0.0:
        out.update(after_deg=round(before, 2), needle_roll=0.0, needle_tilt=0.0, needle_drag_mm=0.0)
        return out
    jaw = float(cur[6])
    if use_env_step:
        # --record-demos: make the same roll out of ordinary actions (action = pose change / step size, split so no
        # action exceeds 1), so a learned policy can copy it. env.step adds action * step size to the commanded pose.
        size = np.asarray(env.step_size[7 * (env.task - 1):7 * env.task][:6], dtype=np.float64)
        for i in range(1, n + 1):
            pos, rpy = pose_at(chosen * i / n)
            delta = np.array([*pos, *rpy]) - np.asarray(env.psm_goal_list[arm][:6], dtype=np.float64)
            a6 = delta / size
            parts = max(1, int(np.ceil(np.max(np.abs(a6)) - 1e-9)))
            for _ in range(parts):
                env.step(np.array([*(a6 / parts), 0.0], dtype=np.float32))
    else:
        for i in range(1, n + 1):
            pos, rpy = pose_at(chosen * i / n)
            env.psm_goal_list[arm] = np.array([*pos, *rpy, jaw], dtype=np.float32)
            env.psm_step(env.psm_goal_list[arm], arm + 1)
            env.world_handle.update()
            _t.sleep(0.02)
    _t.sleep(0.3)
    needle1 = np.asarray(env.Frame2Vec(env.needle_kin.get_pose()), dtype=np.float64)
    nr, nt, nd = needle_motion(needle0, needle1)
    out.update(after_deg=round(err(np.array(env.psm_goal_list[arm][3:6], dtype=np.float64)), 2),
               needle_roll=round(nr, 1), needle_tilt=round(nt, 1), needle_drag_mm=round(nd, 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surgicai", default="~/projects/SurgicAI", help="path to your SurgicAI fork")
    ap.add_argument("--algo", default="TD3_BC", choices=sorted(MODEL_CLASSES))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--first", type=int, default=0, help="first episode index (to resume or split a run)")
    ap.add_argument("--max-steps", type=int, default=300, help="action limit per stage")
    ap.add_argument("--limits", default="paper", choices=["paper", "code"])
    ap.add_argument("--step-source", default="authors", choices=["authors", "chain_file"])
    ap.add_argument("--seed", type=int, default=42, help="start-set seed; episode i uses seed*1000+i")
    ap.add_argument("--device", default="cpu", help="torch device for the policies (cpu or cuda)")
    ap.add_argument("--models", default=None,
                    help="override checkpoints, e.g. Insert=/path/a.zip,Regrasp=/path/b.zip (for retrained stages)")
    ap.add_argument("--out", default="~/projects/suturing-project/results")
    ap.add_argument("--retries", type=int, default=0,
                    help="extra attempts per episode (shared by all stages): a failed stage is re-entered from "
                         "where it stopped, with its goal recomputed and a fresh --max-steps budget. "
                         "0 = one try per stage (the baseline)")
    ap.add_argument("--backup", type=int, default=0,
                    help="scripted stage chooser (our stand-in for the paper's unreleased controller): up to N times "
                         "per episode, a failed Place or Pullout sends the chain back one stage (Approach or Regrasp) "
                         "for a fresh hand-off, then forward again. 0 = off")
    ap.add_argument("--rewind", type=int, default=0,
                    help="controller v2: up to N times per episode, a failed Place or Pullout moves its arm back to "
                         "the pose it had when the stage started (gripper stays closed) and tries again. 0 = off")
    ap.add_argument("--try-steps", type=int, default=150,
                    help="with --rewind: step limit per try (passes take <= 112 steps; longer tries only run away)")
    ap.add_argument("--rewind-noise-mm", type=float, default=0.5,
                    help="with --rewind: random shift (+/- mm per axis) of the rewind pose, so retries differ")
    ap.add_argument("--prealign", type=float, default=0,
                    help="controller v3: before Place and Pullout start, turn the wrist toward the goal orientation "
                         "so the stage starts at most this many degrees away (e.g. 100). 0 = off")
    ap.add_argument("--prealign-deg", default="",
                    help="per-stage wrist-turn targets that override --prealign, e.g. Pullout=70 or Place=100,Pullout=70 "
                         "(a stage listed here is turned even if it is not in --prealign-stages)")
    ap.add_argument("--roll-align", default="",
                    help="stages whose wrist turn rolls the gripper about the needle's own arc axis instead of turning "
                         "in place (tissue-aware option B), e.g. Pullout. Uses the --prealign/--prealign-deg target")
    ap.add_argument("--roll-max", type=float, default=30.0, help="largest roll (deg) --roll-align may use")
    ap.add_argument("--refresh-goal", default="",
                    help="stages whose goal is recomputed after the wrist turn (option A), e.g. Pullout: SurgicAI "
                         "sets the Pullout goal from the current grip, so a turn that changes the grip leaves it stale")
    ap.add_argument("--record-demos", action="store_true",
                    help="save every Pullout step (observation, action, incl. the --roll-align roll as actions) to "
                         "results/demos/<run>.demos.jsonl for train_bc_pullout.py")
    ap.add_argument("--stage-steps", default="",
                    help="per-stage step limit per try that overrides --try-steps/--max-steps, e.g. Pullout=150 "
                         "(a learned Pullout that also does the roll needs more steps)")
    ap.add_argument("--rewind-stages", default="Place,Pullout",
                    help="stages that --rewind may retry (comma list); the data-driven controller adds Insert")
    ap.add_argument("--prealign-stages", default="Place,Pullout",
                    help="comma list of stages that get --prealign")
    ap.add_argument("--trace", action="store_true",
                    help="also write every step (commanded vs measured arm pose, needle) to <base>.trace.jsonl")
    ap.add_argument("--scene", default="current", choices=["current", "authors"])
    args = ap.parse_args()

    from scene_profile import apply_scene
    apply_scene(args.scene)

    # resolve --models paths before the chdir below, so relative paths work from where you ran the script
    overrides = {k: os.path.abspath(os.path.expanduser(v)) for k, v in
                 (kv.split("=", 1) for kv in args.models.split(","))} if args.models else {}
    rl_dir = os.path.join(os.path.expanduser(args.surgicai), "RL")
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(rl_dir)
    sys.path.insert(0, rl_dir)

    limits = load_limits(args.limits, rl_dir)
    steps = load_steps(args.step_source, rl_dir)
    print(f"limits ({args.limits}, cm/rad): {limits.round(4).tolist()}")
    print(f"step size ({args.step_source}): {steps.round(5).tolist()}")

    from Low_level_env_complete import SRC_low_level
    env = SRC_low_level(seed=args.seed, render_mode="human", reward_type="sparse", threshold=limits,
                        max_episode_step=args.max_steps * len(STAGES), step_size=steps)

    mod_name, cls_name = MODEL_CLASSES[args.algo]
    model_cls = getattr(importlib.import_module(mod_name), cls_name)
    models = []
    for stage in STAGES:
        path = os.path.expanduser(overrides.get(stage, os.path.join(rl_dir, "Evaluation_model", stage, args.algo,
                                                                    "final_model.zip")))
        # a shipped override like .../Evaluation_model/Place/BC/final_model.zip needs its own class (BC, not TD3_BC)
        folder = os.path.basename(os.path.dirname(path))
        cls = model_cls
        if folder in MODEL_CLASSES and folder != args.algo:
            m, c = MODEL_CLASSES[folder]
            cls = getattr(importlib.import_module(m), c)
        print(f"loading {stage}: {path} ({cls.__name__})")
        models.append(cls.load(path, env=env, device=args.device, custom_objects=FAST_LOAD))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    # wrist-turn target per stage: --prealign for the --prealign-stages, then --prealign-deg overrides
    prealign_deg = {s: float(args.prealign) for s in args.prealign_stages.split(",") if s} if args.prealign > 0 else {}
    for kv in filter(None, args.prealign_deg.split(",")):
        s_, v_ = kv.split("=", 1)
        assert s_ in STAGES, f"--prealign-deg: unknown stage {s_}"
        prealign_deg[s_] = float(v_)
    rewind_stages = set(filter(None, args.rewind_stages.split(",")))
    roll_stages = set(filter(None, args.roll_align.split(",")))
    refresh_stages = set(filter(None, args.refresh_goal.split(",")))
    assert roll_stages <= set(prealign_deg), "--roll-align stages need a target: add them to --prealign-stages/-deg"
    assert (roll_stages | refresh_stages) <= set(STAGES), "unknown stage in --roll-align/--refresh-goal"
    assert rewind_stages <= set(STAGES), f"--rewind-stages: unknown stage in {rewind_stages}"
    stage_steps = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in filter(None, args.stage_steps.split(","))}
    assert set(stage_steps) <= set(STAGES), "--stage-steps: unknown stage"
    assert not (args.record_demos and refresh_stages), \
        "--record-demos with --refresh-goal would teach a goal change the learned policy never sees at test time"
    tag = (f"_retry{args.retries}" if args.retries else "") + (f"_backup{args.backup}" if args.backup else "") + \
          (f"_rewind{args.rewind}" if args.rewind else "") + (f"_prealign{int(args.prealign)}" if args.prealign else "") + \
          "".join(f"_{s_[:2]}{int(v_)}" for s_, v_ in sorted(prealign_deg.items())
                  if args.prealign_deg and s_ in args.prealign_deg) + \
          ("_rw" + "".join(s_[:2] for s_ in STAGES if s_ in rewind_stages) if rewind_stages != REWIND_STAGES else "") + \
          ("_roll" + "".join(s_[:2] for s_ in STAGES if s_ in roll_stages) + f"{int(args.roll_max)}" if roll_stages else "") + \
          ("_refresh" + "".join(s_[:2] for s_ in STAGES if s_ in refresh_stages) if refresh_stages else "") + \
          "".join(f"_{s_[:2]}st{v_}" for s_, v_ in sorted(stage_steps.items())) + ("_demos" if args.record_demos else "")
    base = os.path.join(out_dir, f"chain_{args.algo}_{args.limits}{tag}_seed{args.seed}_{stamp}")
    reached = [0] * len(STAGES)
    passed = [0] * len(STAGES)
    full = 0
    attempts_used = 0
    backups_used = 0
    rewinds_used = 0
    prealigns_used = 0
    t0 = time.time()
    trace = open(base + ".trace.jsonl", "w") if args.trace else None
    tap, demo_log = None, None
    if args.record_demos:
        # kept out of results/ itself so wildcards like chain_*_seed45_*.jsonl in the check scripts never pick it up
        os.makedirs(os.path.join(out_dir, "demos"), exist_ok=True)
        demo_log = open(os.path.join(out_dir, "demos", os.path.basename(base) + ".demos.jsonl"), "w")
        tap = DemoTap(env)
    with open(base + ".jsonl", "w") as log:
        for ep in range(args.first, args.first + args.episodes):
            start_seed = args.seed * 1000 + ep
            np.random.seed(start_seed)
            obs, _ = env.reset()
            record = {"episode": ep, "start_seed": start_seed, "stages": []}
            retries_left = args.retries
            backups_left = args.backup
            rewinds_left = args.rewind
            rng = np.random.default_rng(start_seed)   # rewind noise, reproducible per episode
            stage_start_pose = {}
            tries = [0] * len(STAGES)          # attempts of each stage in this episode
            ever_reached, ever_passed = set(), set()
            demo_tries = []
            k, ok = 0, False
            while k < len(STAGES):
                stage, task = STAGES[k], k + 1
                ever_reached.add(k)
                attempt = tries[k]
                tries[k] += 1
                if attempt > 0 and env.task == task:
                    env.task = 0  # same stage again: force task_update to re-enter, so the goal is recomputed
                env.task_update(task)
                obs = env.obs
                arm = 0 if task >= 4 else 1                   # Regrasp/Pullout use psm1, the others psm2
                if tap:
                    tap.on, tap.phase = stage == "Pullout", "turn"
                if attempt == 0 and stage in roll_stages:
                    ra = roll_align_arm(env, arm, prealign_deg[stage], args.roll_max, use_env_step=bool(tap))
                    env.step(np.zeros(7, dtype=np.float32))   # refresh the observation from the rolled pose
                    obs = env.obs
                    if ra["roll_deg"] != 0:
                        prealigns_used += 1
                        print(f"  ep {ep:3d} roll-align: {stage} start angle {ra['before_deg']:.0f} -> "
                              f"{ra['after_deg']:.0f} deg, roll {ra['roll_deg']:.0f} deg | needle roll "
                              f"{ra['needle_roll']:.0f} deg, tilt {ra['needle_tilt']:.1f} deg, drag "
                              f"{ra['needle_drag_mm']:.1f} mm")
                    record.setdefault("roll_align", {})[stage] = ra
                    record.setdefault("prealign", {})[stage] = [ra["before_deg"], ra["after_deg"]]
                elif attempt == 0 and stage in prealign_deg:
                    a0, a1 = prealign_arm(env, arm, prealign_deg[stage])
                    env.step(np.zeros(7, dtype=np.float32))   # refresh the observation from the turned pose
                    obs = env.obs
                    if a1 < a0:
                        prealigns_used += 1
                        print(f"  ep {ep:3d} prealign: {stage} start angle {a0:.0f} -> {a1:.0f} deg")
                    record.setdefault("prealign", {})[stage] = [round(a0, 2), round(a1, 2)]
                if attempt == 0 and stage in refresh_stages and stage in record.get("prealign", {}):
                    # option A: re-enter the stage so SurgicAI recomputes its goal from the grip after the turn
                    old_goal = np.array(env.goal_obs, dtype=np.float64)
                    env.task = 0
                    env.task_update(task)
                    env.step(np.zeros(7, dtype=np.float32))
                    obs = env.obs
                    new_goal = np.array(env.goal_obs, dtype=np.float64)
                    cur_ = np.array(env.psm_goal_list[arm], dtype=np.float64)
                    ang_new = float(np.degrees(np.linalg.norm(cur_[3:6] - new_goal[3:6])))
                    shift_cm = float(np.linalg.norm(new_goal[0:3] - old_goal[0:3]) * 100)
                    print(f"  ep {ep:3d} refresh-goal: {stage} goal moved {shift_cm:.2f} cm, start angle now "
                          f"{ang_new:.0f} deg")
                    record.setdefault("refresh_goal", {})[stage] = {"goal_shift_cm": round(shift_cm, 3),
                                                                    "angle_after_deg": round(ang_new, 2)}
                if attempt == 0:
                    stage_start_pose[k] = np.array(env.psm_goal_list[arm], dtype=np.float32).copy()
                limit = min(args.max_steps, args.try_steps) if args.rewind else args.max_steps
                limit = stage_steps.get(stage, limit)
                if tap:
                    tap.phase = "policy"
                start, ok, used = None, False, 0
                for t in range(limit):
                    action, _ = models[k].predict(obs, deterministic=True)
                    action[-1] = 0  # as the authors' Low_env_init.py: jaw is scripted by the env
                    obs, _, _, _, _ = env.step(action)
                    used = t + 1
                    if trace:
                        trace.write(json.dumps({"episode": ep, "stage": stage, "attempt": attempt,
                                                **trace_row(env, t, action)}) + "\n")
                    if t == 0:
                        start = snapshot(env)
                    if env.subtask_completion:
                        ok = True
                        break
                end = snapshot(env)
                if tap and tap.on:
                    tap.on = False
                    demo_tries.append({"attempt": attempt, "passed": ok, "steps": tap.take()})
                record["stages"].append({"stage": stage, "attempt": attempt, "passed": ok, "steps": used,
                                         "start": start, "end": end})
                print(f"  ep {ep:3d} {stage:8s} try {attempt} {'pass' if ok else 'FAIL'} steps {used:3d} | "
                      f"start {start['trans_cm']:.3f} cm {start['angle_deg']:.1f} deg -> "
                      f"end {end['trans_cm']:.3f} cm {end['angle_deg']:.1f} deg")
                if ok:
                    ever_passed.add(k)
                    k += 1
                elif rewinds_left > 0 and stage in rewind_stages:
                    rewinds_left -= 1
                    print(f"  ep {ep:3d} rewind: {stage} failed, arm back to its start pose, try again")
                    rewind_arm(env, arm, stage_start_pose[k], noise_mm=args.rewind_noise_mm, rng=rng)
                elif backups_left > 0 and stage in BACKUP:
                    backups_left -= 1
                    print(f"  ep {ep:3d} back up: {stage} failed, redo {BACKUP[stage]} for a fresh hand-off")
                    k = STAGES.index(BACKUP[stage])
                elif retries_left > 0:
                    retries_left -= 1
                else:
                    break
            for i in ever_reached:
                reached[i] += 1
            for i in ever_passed:
                passed[i] += 1
            backups_used += args.backup - backups_left
            rewinds_used += args.rewind - rewinds_left
            attempts_used += args.retries - retries_left
            success = record["stages"][-1]["stage"] == STAGES[-1] and record["stages"][-1]["passed"]
            full += int(success)
            record["success"] = success
            record["failed_stage"] = None if success else record["stages"][-1]["stage"]
            log.write(json.dumps(record) + "\n")
            log.flush()
            if demo_log:
                for d in demo_tries:
                    demo_log.write(json.dumps({"episode": ep, "start_seed": start_seed, "success": success,
                                               "needle_end": record["stages"][-1]["end"]["needle_world"], **d}) + "\n")
                demo_log.flush()
            if trace:
                trace.flush()
            n_done = ep - args.first + 1
            print(f"episode {ep:3d} | {'FULL SUCCESS' if success else 'failed at ' + record['failed_stage']}"
                  f" | running {full}/{n_done}")

    if trace:
        trace.close()
    if demo_log:
        demo_log.close()
    n = args.episodes
    lo, hi = wilson_interval(full, n)
    summary = {
        "algo": args.algo, "episodes": n, "first_episode": args.first, "seed": args.seed,
        "limits": args.limits, "limits_cm_rad": limits.round(5).tolist(),
        "step_source": args.step_source, "max_steps_per_stage": args.max_steps, "retries": args.retries,
        "attempts_used": attempts_used, "backup": args.backup, "backups_used": backups_used,
        "rewind": args.rewind, "rewinds_used": rewinds_used, "try_steps": args.try_steps if args.rewind else None,
        "rewind_noise_mm": args.rewind_noise_mm if args.rewind else None,
        "prealign_deg": args.prealign or None, "prealign_stages": args.prealign_stages if args.prealign else None,
        "prealigns_used": prealigns_used, "prealign_deg_per_stage": prealign_deg or None,
        "rewind_stages": sorted(rewind_stages, key=STAGES.index) if args.rewind else None,
        "roll_align": sorted(roll_stages, key=STAGES.index) or None, "roll_max_deg": args.roll_max if roll_stages else None,
        "refresh_goal": sorted(refresh_stages, key=STAGES.index) or None,
        "stage_steps": stage_steps or None, "record_demos": bool(args.record_demos),
        "model_overrides": overrides,
        "full_successes": full, "full_success_rate": full / n, "wilson95": [round(lo, 3), round(hi, 3)],
        "per_stage": {s: {"reached": reached[i], "passed": passed[i],  # episodes that ever reached / passed it
                          "rate_if_reached": round(passed[i] / reached[i], 3) if reached[i] else None}
                      for i, s in enumerate(STAGES)},
        "seconds": round(time.time() - t0, 1),
        "note": "fixed stage order, shipped single-seed checkpoints; the paper's 0.52 used a learned stage chooser",
    }
    with open(base + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"\nlogs: {base}.jsonl and {base}.summary.json")


if __name__ == "__main__":
    main()
