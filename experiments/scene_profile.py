"""Select which simulator scene (and which SRC Python client) SurgicAI should use.

  current  - today's SRC (SI units): needle topic /ambf/env/phantom/Needle/State,
             client = your installed ~/surgical_robotics_challenge. The needle reset and camera
             are moved by the measured phantom shift (SURGICAI_SCENE_OFFSET=auto, needs the
             SurgicAI scene-offset change). For results comparable to the paper, launch
             Akshaya's matched scene (no thread, SurgicAI needle, arms moved):
             ambf_simulator --launch_file launch.yaml -l 17,11,18,7,19,9 -p 200 -t1
               --override_max_comm_freq 100 --override_min_comm_freq 100
  authors  - the authors' old SRC fork (commit d2faceac) launched with `-l 0,1,3,4,13,14`:
             x10 simulator units, needle topic /ambf/env/Needle/State, and the authors' OWN old
             Python client (old arm model + old kinematics), loaded from ~/src_authors_fork
             with a small rospy stand-in so it runs on ROS 2.

Call apply_scene(name) BEFORE importing any SurgicAI module.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def apply_scene(name, fork_dir="~/src_authors_fork"):
    if name == "authors":
        fork_scripts = os.path.join(os.path.expanduser(fork_dir), "scripts")
        if not os.path.isdir(os.path.join(fork_scripts, "surgical_robotics_challenge")):
            raise FileNotFoundError(f"authors' fork not found at {fork_scripts}")
        # forget any already-imported copy of the current client, then put the old one first
        for mod in [m for m in sys.modules if m == "surgical_robotics_challenge"
                    or m.startswith("surgical_robotics_challenge.")]:
            del sys.modules[mod]
        sys.path.insert(0, fork_scripts)
        sys.path.insert(0, os.path.join(HERE, "compat"))  # provides `rospy`
        os.environ["SURGICAI_SIM_POS_DIV"] = "10"
        os.environ["SURGICAI_NEEDLE_TOPIC"] = "/ambf/env/Needle/State"
        os.environ["SURGICAI_SCENE_OFFSET"] = "0"
        import surgical_robotics_challenge as src

        print(f"scene profile: authors | client from {os.path.dirname(src.__file__)} | "
              f"SIM_POS_DIV=10 | needle topic=/ambf/env/Needle/State")
        assert fork_scripts in src.__file__, "the authors' client was not picked up"
    elif name == "current":
        os.environ["SURGICAI_SIM_POS_DIV"] = "1"
        os.environ["SURGICAI_NEEDLE_TOPIC"] = "/ambf/env/phantom/Needle/State"
        os.environ.setdefault("SURGICAI_SCENE_OFFSET", "auto")
        print("scene profile: current | SIM_POS_DIV=1 | needle topic=/ambf/env/phantom/Needle/State"
              f" | scene offset={os.environ['SURGICAI_SCENE_OFFSET']}")
    else:
        raise ValueError(f"unknown scene {name!r}")
