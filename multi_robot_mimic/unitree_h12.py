"""Unitree H1_2: translate the pinned MJLab velocity robot profile into SharePolicy.

Source: unitreerobotics/unitree_rl_mjlab, src/assets/robots/unitree_h1_2/
h1_2_constants.py (Apache-2.0). Keep raw XML and mesh files unmodified.
"""
import re
from pathlib import Path

REVISION = "9a8e1313c762e7f21ca9543950c8323a7d24e230"
PROFILE = "unitree_rl_mjlab_" + REVISION[:8]


def official_xml(assets):
    return Path(assets) / "Unitree_H1_2" / ("rl_mjlab_" + REVISION[:8]) / "xmls" / "h1_2.xml"


def control(names):
    # stiffness, damping, effort limit, reflected motor inertia
    groups = {
        "hip_yaw hip_pitch hip_roll torso": (98.7, 6.3, 200., .025),
        "knee": (157.7, 10.1, 300., .04),
        "ankle_pitch ankle_roll shoulder_pitch shoulder_roll": (19.7, 1.3, 40., .005),
        "shoulder_yaw elbow wrist_pitch wrist_roll wrist_yaw": (7.9, .5, 18., .002),
    }
    gains = {joint: v for group, v in groups.items() for joint in group.split()}
    home = dict(hip_pitch=-.2, knee=.5, ankle_pitch=-.3, shoulder_pitch=.28, elbow=.52)
    keys = [n.removeprefix("left_").removeprefix("right_").removesuffix("_joint") for n in names]
    if len(names) != 27 or set(keys) != set(gains):
        raise ValueError("Unexpected H1_2 joint layout")
    kp, kd, effort, arm = zip(*(gains[k] for k in keys), strict=True)
    settings = dict(stiffness=dict(zip(names, kp)), damping=dict(zip(names, kd)),
                    effort_limit=list(effort), effort_limit_scale=1., armature=dict(zip(names, arm)),
                    action_scale=.25, action_target_scales={n: .25*e/p for n,e,p in zip(names,effort,kp)})
    init = dict(pos=[0., 0., 1.02], default_joint_angles={n: home.get(k, 0.) for n,k in zip(names,keys)})
    return dict(gains_source=PROFILE, revision=REVISION, control_joints=dict(names=names),
                training=dict(control=settings, init_state=init))


def apply_profile(spec, raw, names):
    if raw != control(list(names)):
        raise ValueError("H1_2 control configuration differs from pinned MJLab profile")
    spec.body("pelvis").pos = raw["training"]["init_state"]["pos"]
    feet = 0
    for geom in spec.geoms:
        if not geom.name.endswith("_collision"):
            continue
        geom.contype = geom.conaffinity = 1
        foot = bool(re.fullmatch(r"(left|right)_foot[1-5]_collision", geom.name))
        geom.condim = 3 if foot else 1
        geom.priority = int(foot)
        if foot:
            geom.friction[0] = .6
            feet += 1
    if feet != 10:
        raise ValueError("Expected ten Unitree H1_2 foot collision geoms")
