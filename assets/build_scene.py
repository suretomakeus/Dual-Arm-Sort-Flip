"""Programmatically assemble the Dual-Arm UR5e + Robotiq 2F-85 workstation via MuJoCo MjSpec.

Strictly conforms to Section 3.2 of the final AIR5058_Project_Execution_Manual.md:
- Two 6-DoF UR5e + Robotiq 2F-85 mounted on heavy-duty workbench pedestals at x = +-0.54 m
  (spacing = 1.08 m, strictly inside 1.0-1.1 m for 0.6-0.7 m dual-arm collaboration overlap).
- Fixed overhead extruded-aluminum camera gantry at ~1.20 m above table (z = 1.95 m) holding
  a RealSense D435i-style housing and `overhead_cam` (RGB + Depth in meters).
- Photorealistic wood-grain table, corrugated cardboard + barcode labels, dual castshadow lights.
- Exact contract bodies & physical parameters:
    * `obj_lid`       : 40x30x1.5 cm flat lid + graspable red top handle (0.25 kg composite)
    * `obj_cylinder`  : radius 3 cm, height 8 cm (0.25 kg)
    * `obj_bar`       : 16x4x4 cm (0.30 kg)
    * `obj_bigbox`    : 24x16x8 cm, 1.8 kg, with yellow-black THIS SIDE UP top label + barcode
    * `bin_container` : 40x30x12 cm hollow 5-wall tote bin, 1.5 cm wall thickness, 0.50 kg
- Exact contract sites & actuators:
    * `left_ee`, `right_ee`, `left_gripper`, `right_gripper`
    * `zone_handover`, `zone_shipping`
"""

import os
from pathlib import Path
import re
import mujoco
from generate_textures import generate_all


ASSETS_DIR = Path(__file__).resolve().parent
UR5E_XML = ASSETS_DIR / "universal_robots_ur5e" / "ur5e.xml"
GRIPPER_XML = ASSETS_DIR / "robotiq_2f85" / "2f85.xml"
OUTPUT_XML = ASSETS_DIR / "scene.xml"

TABLE_Z = 0.75

BASE_SCENE_XML = f"""\
<mujoco model="dual_arm_sort_flip">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.20 0.20 0.22" diffuse="0.20 0.20 0.20" specular="0.08 0.08 0.08"/>
    <map znear="0.05" zfar="20.0"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.86 0.90 0.95" rgb2="0.62 0.68 0.76" width="512" height="512"/>
    <texture name="floor_tex" type="2d" file="textures/floor_tiles.png"/>
    <texture name="wood_tex" type="2d" file="textures/wood_table.png"/>
    <texture name="lid_plate_tex" type="2d" file="textures/lid_plate.png"/>
    <texture name="lid_handle_tex" type="2d" file="textures/lid_handle_red.png"/>
    <texture name="cyl_tex" type="2d" file="textures/cyl_blue.png"/>
    <texture name="bar_tex" type="2d" file="textures/bar_green.png"/>
    <texture name="bigbox_tex" type="2d" file="textures/bigbox_kraft.png"/>
    <texture name="bigbox_label_tex" type="2d" file="textures/bigbox_top_label.png"/>
    <texture name="handover_tex" type="2d" file="textures/zone_handover.png"/>
    <texture name="shipping_tex" type="2d" file="textures/zone_shipping.png"/>

    <material name="floor_mat" texture="floor_tex" texrepeat="6 6" specular="0.1" shininess="0.1"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="2 1" specular="0.16" shininess="0.18"/>
    <material name="leg_mat" rgba="0.20 0.22 0.25 1" specular="0.3" shininess="0.4"/>
    <material name="mount_mat" rgba="0.15 0.17 0.20 1" specular="0.4" shininess="0.5"/>
    <material name="gantry_mat" rgba="0.56 0.60 0.65 1" specular="0.45" shininess="0.5"/>
    <material name="cam_body_mat" rgba="0.12 0.13 0.16 1" specular="0.5" shininess="0.6"/>
    <material name="lid_plate_mat" texture="lid_plate_tex" specular="0.15" shininess="0.2"/>
    <material name="lid_handle_mat" texture="lid_handle_tex" specular="0.20" shininess="0.25"/>
    <material name="cyl_mat" texture="cyl_tex" specular="0.22" shininess="0.30"/>
    <material name="bar_mat" texture="bar_tex" specular="0.15" shininess="0.20"/>
    <material name="bigbox_mat" texture="bigbox_tex" specular="0.10" shininess="0.12"/>
    <material name="bigbox_label_mat" texture="bigbox_label_tex" specular="0.10" shininess="0.12"/>
    <material name="bin_mat" rgba="0.23 0.26 0.31 1" specular="0.20" shininess="0.25"/>
    <material name="handover_mat" texture="handover_tex" specular="0.05" shininess="0.05"/>
    <material name="shipping_mat" texture="shipping_tex" specular="0.05" shininess="0.05"/>
  </asset>

  <worldbody>
    <!-- Two directional studio lights with real-time shadows -->
    <light name="key_light" pos="-0.8 -1.0 2.7" dir="0.28 0.35 -1.0"
           diffuse="0.62 0.61 0.58" specular="0.18 0.18 0.18" directional="true" castshadow="true"/>
    <light name="fill_light" pos="1.0 0.8 2.5" dir="-0.35 -0.25 -1.0"
           diffuse="0.30 0.32 0.36" specular="0.08 0.08 0.08" directional="true" castshadow="true"/>

    <!-- Top-down RGB-D camera at 1.20 m above table (z = 1.95 m, world +X right, +Y up, -Z down) -->
    <camera name="overhead_cam" pos="0.0 0.0 1.95" quat="1 0 0 0" fovy="56"/>
    <!-- 3/4 presentation camera showing robots, gantry, and full tabletop -->
    <camera name="demo_cam" pos="0.0 -1.78 1.85" xyaxes="1 0 0 0 0.50 0.866" fovy="46"/>

    <!-- Warehouse floor -->
    <geom name="floor" type="plane" pos="0 0 0" size="4 4 0.1" material="floor_mat" friction="1.0 0.01 0.001"/>

    <!-- Industrial wood workbench: 1.56m (X) x 1.12m (Y), top surface at z = {TABLE_Z} -->
    <body name="workbench" pos="0 0 0">
      <geom name="table_top" type="box" pos="0 0 0.73" size="0.78 0.56 0.02"
            material="wood_mat" friction="1.0 0.01 0.001" condim="4"/>
      <geom name="leg_fl" type="box" pos="-0.71 -0.49 0.355" size="0.03 0.03 0.355" material="leg_mat"/>
      <geom name="leg_fr" type="box" pos="0.71 -0.49 0.355" size="0.03 0.03 0.355" material="leg_mat"/>
      <geom name="leg_bl" type="box" pos="-0.71 0.49 0.355" size="0.03 0.03 0.355" material="leg_mat"/>
      <geom name="leg_br" type="box" pos="0.71 0.49 0.355" size="0.03 0.03 0.355" material="leg_mat"/>

      <!-- Standard bolted steel pedestals for UR5e arms (spacing = 1.08 m, zero floating) -->
      <geom name="left_pedestal_base" type="cylinder" pos="-0.54 0.0 0.76" size="0.105 0.01"
            material="mount_mat" contype="0" conaffinity="0"/>
      <geom name="left_pedestal_ring" type="cylinder" pos="-0.54 0.0 0.772" size="0.082 0.004"
            material="gantry_mat" contype="0" conaffinity="0"/>
      <geom name="right_pedestal_base" type="cylinder" pos="0.54 0.0 0.76" size="0.105 0.01"
            material="mount_mat" contype="0" conaffinity="0"/>
      <geom name="right_pedestal_ring" type="cylinder" pos="0.54 0.0 0.772" size="0.082 0.004"
            material="gantry_mat" contype="0" conaffinity="0"/>

      <!-- Overhead extruded-aluminum camera gantry (1.20 m above table) + RealSense D435i housing -->
      <geom name="gantry_post_l" type="box" pos="-0.70 0.52 1.38" size="0.02 0.02 0.63"
            material="gantry_mat" contype="0" conaffinity="0"/>
      <geom name="gantry_post_r" type="box" pos="0.70 0.52 1.38" size="0.02 0.02 0.63"
            material="gantry_mat" contype="0" conaffinity="0"/>
      <geom name="gantry_crossbar" type="box" pos="0.0 0.52 2.01" size="0.72 0.02 0.02"
            material="gantry_mat" contype="0" conaffinity="0"/>
      <geom name="gantry_boom" type="box" pos="0.0 0.26 2.01" size="0.02 0.28 0.02"
            material="gantry_mat" contype="0" conaffinity="0"/>
      <geom name="d435i_housing" type="box" pos="0.0 0.0 1.985" size="0.045 0.014 0.014"
            material="cam_body_mat" contype="0" conaffinity="0"/>

      <!-- Arm attachment frames mounted cleanly atop pedestals (facing each other inward) -->
      <site name="left_arm_mount" pos="-0.54 0.0 0.774" euler="0 0 3.14159265"/>
      <site name="right_arm_mount" pos="0.54 0.0 0.774" euler="0 0 0"/>

      <!-- Functional zone mats (visual only) and contract Sites -->
      <!-- zone_handover: central-right staging pad sized for 40x30 cm lid & mid-air handover -->
      <geom name="zone_handover_mat" type="box" pos="0.08 -0.02 0.7504" size="0.21 0.16 0.0004"
            material="handover_mat" contype="0" conaffinity="0"/>
      <site name="zone_handover" pos="0.08 -0.02 0.75" size="0.008" rgba="0.1 0.85 0.5 0.5"/>

      <!-- zone_shipping: front-center shipping mat sized for 40x30 cm bin_container -->
      <geom name="zone_shipping_mat" type="box" pos="0.0 -0.37 0.7504" size="0.22 0.17 0.0004"
            material="shipping_mat" contype="0" conaffinity="0"/>
      <site name="zone_shipping" pos="0.0 -0.37 0.75" size="0.008" rgba="0.95 0.75 0.1 0.5"/>
    </body>

    <!-- 5 Manipulation Objects (exact naming & physical specs from Section 3.2) -->

    <!-- 1) obj_lid: 40x30x1.5 cm flat lid + graspable crimson red top handle, 0.25 kg total (no latches) -->
    <body name="obj_lid" pos="0.0 0.34 0.878">
      <freejoint name="obj_lid_joint"/>
      <geom name="obj_lid_plate" type="box" pos="0 0 0" size="0.20 0.15 0.0075" mass="0.21"
            material="lid_plate_mat" friction="1.2 0.01 0.001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
      <!-- Ergonomic top handle (2.4cm wide x 9.6cm long x 4.0cm tall): cleanly graspable by 2F-85 -->
      <geom name="obj_lid_handle" type="box" pos="0 0 0.0275" size="0.012 0.048 0.020" mass="0.04"
            material="lid_handle_mat" friction="1.2 0.01 0.001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
    </body>

    <!-- 2) obj_cylinder: radius 3 cm, height 8 cm, 0.25 kg -->
    <body name="obj_cylinder" pos="0.33 0.24 0.79">
      <freejoint name="obj_cylinder_joint"/>
      <geom name="obj_cylinder_geom" type="cylinder" size="0.03 0.04" mass="0.25"
            material="cyl_mat" friction="1.2 0.01 0.001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
    </body>

    <!-- 3) obj_bar: 16x4x4 cm, 0.30 kg -->
    <body name="obj_bar" pos="-0.31 0.28 0.77" euler="0 0 1.5708">
      <freejoint name="obj_bar_joint"/>
      <geom name="obj_bar_geom" type="box" size="0.08 0.02 0.02" mass="0.30"
            material="bar_mat" friction="1.2 0.01 0.001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
    </body>

    <!-- 4) obj_bigbox: 24x16x8 cm, 1.8 kg (corrugated parcel + barcode + yellow THIS SIDE UP top label) -->
    <body name="obj_bigbox" pos="-0.23 -0.02 0.79" euler="0 0 1.5708">
      <freejoint name="obj_bigbox_joint"/>
      <geom name="obj_bigbox_geom" type="box" size="0.12 0.08 0.04" mass="1.80"
            material="bigbox_mat" friction="1.2 0.01 0.001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
      <geom name="obj_bigbox_top_label" type="box" pos="0 0 0.0403" size="0.075 0.055 0.0003"
            material="bigbox_label_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- 5) bin_container: 40x30x12 cm hollow 5-wall industrial tote bin, 1.5 cm wall thickness, 0.50 kg -->
    <body name="bin_container" pos="0.0 0.34 0.81">
      <freejoint name="bin_container_joint"/>
      <geom name="bin_bottom" type="box" pos="0 0 -0.0525" size="0.20 0.15 0.0075" mass="0.20"
            material="bin_mat" friction="1.2 0.01 0.001" condim="4"/>
      <geom name="bin_wall_left" type="box" pos="-0.1925 0 0.0075" size="0.0075 0.15 0.0525" mass="0.075"
            material="bin_mat" friction="1.2 0.01 0.001" condim="4"/>
      <geom name="bin_wall_right" type="box" pos="0.1925 0 0.0075" size="0.0075 0.15 0.0525" mass="0.075"
            material="bin_mat" friction="1.2 0.01 0.001" condim="4"/>
      <geom name="bin_wall_front" type="box" pos="0 -0.1425 0.0075" size="0.185 0.0075 0.0525" mass="0.075"
            material="bin_mat" friction="1.2 0.01 0.001" condim="4"/>
      <geom name="bin_wall_back" type="box" pos="0 0.1425 0.0075" size="0.185 0.0075 0.0525" mass="0.075"
            material="bin_mat" friction="1.2 0.01 0.001" condim="4"/>
    </body>
  </worldbody>
</mujoco>
"""


def _prepare_arm_spec() -> mujoco.MjSpec:
    """Load UR5e + Robotiq 2F-85 via MjSpec and fuse them into one arm assembly."""
    ur5e = mujoco.MjSpec.from_file(str(UR5E_XML))
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_XML))

    # Rebase mesh paths relative to assets/ so exported scene.xml is 100% portable
    ur5e.modelfiledir = str(ASSETS_DIR)
    ur5e.meshdir = ""
    for mesh in ur5e.meshes:
        fname = Path(mesh.file).name
        mesh.file = f"universal_robots_ur5e/assets/{fname}"

    gripper.modelfiledir = str(ASSETS_DIR)
    gripper.meshdir = ""
    for mesh in gripper.meshes:
        fname = Path(mesh.file).name
        mesh.file = f"robotiq_2f85/assets/{fname}"

    # Raise fingertip pad friction to 1.2 and boost grip force for lid + 1.8kg dual-arm handling
    for cls_name in ("pad_box1", "pad_box2"):
        d = gripper.find_default(cls_name)
        if d is not None:
            d.geom.friction = [1.2, 0.01, 0.001]
            d.geom.condim = 4
    for act in gripper.actuators:
        if act.name == "fingers_actuator":
            act.forcerange = [-25.0, 25.0]

    ur5e.option.cone = gripper.option.cone
    ur5e.option.impratio = gripper.option.impratio

    attach_site = ur5e.site("attachment_site")
    if attach_site is None:
        raise RuntimeError("Could not find 'attachment_site' in ur5e.xml")
    ur5e.attach(gripper, prefix="g_", site=attach_site)
    ur5e.add_exclude(bodyname1="wrist_3_link", bodyname2="g_base_mount")

    for key in list(ur5e.keys):
        ur5e.delete(key)

    return ur5e


def build_scene() -> Path:
    generate_all()

    scene = mujoco.MjSpec.from_string(BASE_SCENE_XML)
    scene.modelfiledir = str(ASSETS_DIR)
    arm_left = _prepare_arm_spec()
    arm_right = _prepare_arm_spec()

    left_mount = scene.site("left_arm_mount")
    right_mount = scene.site("right_arm_mount")
    scene.attach(arm_left, prefix="left_", site=left_mount)
    scene.attach(arm_right, prefix="right_", site=right_mount)

    # Rename pinch sites and gripper actuators to exact contract names
    for side in ("left", "right"):
        pinch = scene.site(f"{side}_g_pinch")
        if pinch is None:
            raise RuntimeError(f"Missing expected site '{side}_g_pinch'")
        pinch.name = f"{side}_ee"
        pinch.rgba = [0.1, 0.9, 0.3, 0.7] if side == "left" else [0.2, 0.5, 1.0, 0.7]
        pinch.group = 4

        grip_act = scene.actuator(f"{side}_g_fingers_actuator")
        if grip_act is None:
            raise RuntimeError(f"Missing expected actuator '{side}_g_fingers_actuator'")
        grip_act.name = f"{side}_gripper"

    prev_cwd = os.getcwd()
    try:
        os.chdir(ASSETS_DIR)
        xml_str = scene.to_xml()
    finally:
        os.chdir(prev_cwd)

    abs_hits = re.findall(r'[A-Za-z]:\\', xml_str)
    if abs_hits:
        raise RuntimeError(f"Absolute Windows paths leaked into scene.xml: {abs_hits[:3]}")

    OUTPUT_XML.write_text(xml_str, encoding="utf-8")
    print(f"[build_scene] Wrote portable scene XML -> {OUTPUT_XML}")

    reloaded = mujoco.MjModel.from_xml_path(str(OUTPUT_XML))
    print(
        f"[build_scene] Compiled successfully! "
        f"nq={reloaded.nq}, nv={reloaded.nv}, nu={reloaded.nu}, nbody={reloaded.nbody}"
    )

    required_sites = ["left_ee", "right_ee", "zone_handover", "zone_shipping"]
    required_acts = ["left_gripper", "right_gripper"]
    required_bodies = ["obj_lid", "obj_cylinder", "obj_bar", "obj_bigbox", "bin_container"]
    required_cams = ["overhead_cam", "demo_cam"]

    for s in required_sites:
        assert mujoco.mj_name2id(reloaded, mujoco.mjtObj.mjOBJ_SITE, s) != -1, f"Missing site {s}"
    for a in required_acts:
        assert mujoco.mj_name2id(reloaded, mujoco.mjtObj.mjOBJ_ACTUATOR, a) != -1, f"Missing act {a}"
    for b in required_bodies:
        assert mujoco.mj_name2id(reloaded, mujoco.mjtObj.mjOBJ_BODY, b) != -1, f"Missing body {b}"
    for c in required_cams:
        assert mujoco.mj_name2id(reloaded, mujoco.mjtObj.mjOBJ_CAMERA, c) != -1, f"Missing cam {c}"

    print("[build_scene] All contract sites, actuators, bodies, and cameras verified OK!")
    return OUTPUT_XML


if __name__ == "__main__":
    build_scene()
