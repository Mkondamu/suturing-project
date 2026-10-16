"""Select which simulator scene the SurgicAI client should assume.

  current  - today's SRC (3D_MED phantom, SI units): needle topic /ambf/env/phantom/Needle/State
  authors  - the authors' old SRC fork (d2faceac), launched with `-l 0,1,3,4,13,14`:
             assets in x10 simulator units and needle topic /ambf/env/Needle/State

Call apply_scene(name) BEFORE creating any SurgicAI environment.
"""
import os


def apply_scene(name):
    if name == "authors":
        os.environ["SURGICAI_SIM_POS_DIV"] = "10"
        os.environ["SURGICAI_NEEDLE_TOPIC"] = "/ambf/env/Needle/State"
        import surgical_robotics_challenge.units_conversion as uc

        uc.SimToSI.linear_factor = 10.0  # the fork's value; the client divides/multiplies poses by it
    elif name == "current":
        os.environ["SURGICAI_SIM_POS_DIV"] = "1"
        os.environ["SURGICAI_NEEDLE_TOPIC"] = "/ambf/env/phantom/Needle/State"
    else:
        raise ValueError(f"unknown scene {name!r}")
    print(f"scene profile: {name} (SIM_POS_DIV={os.environ['SURGICAI_SIM_POS_DIV']}, "
          f"needle topic={os.environ['SURGICAI_NEEDLE_TOPIC']})")
