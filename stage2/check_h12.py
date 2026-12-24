"""CPU smoke test for the pinned H1_2 MJLab profile. No policy or GPU required."""
import argparse
import ast
import json
import re
import resource
from pathlib import Path

import mujoco as mj
import numpy as np

from multi_robot_mimic.config import load_config, validate
from multi_robot_mimic.robot import load_robot


def check(cfg):
    validate(cfg, 4)
    robot, = [r for r in cfg['robots'] if r['id'] == 'Unitree_H1_2']
    spec = load_robot(robot, cfg['sim'])
    m = spec.model
    source = Path(spec.xml).parents[1] / 'h1_2_constants.py'
    groups = []
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'BuiltinPositionActuatorCfg':
            groups.append({k.arg: ast.literal_eval(k.value) for k in node.keywords})
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'HOME_KEYFRAME':
            home = {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}
    assert m.nu == 27 and len(groups) == 4
    np.testing.assert_allclose(m.qpos0[:3], home['pos'])
    for i, name in enumerate(spec.joint_names):
        g, = [g for g in groups if any(re.fullmatch(p, name) for p in g['target_names_expr'])]
        q0 = sum(v for p, v in home['joint_pos'].items() if re.fullmatch(p, name))
        np.testing.assert_allclose(
            [m.dof_armature[spec.v_addr[i]], m.actuator_gainprm[i,0], -m.actuator_biasprm[i,2],
             m.actuator_forcerange[i,1], spec.default[i], spec.scale[i]],
            [g['armature'], g['stiffness'], g['damping'], g['effort_limit'], q0,
             .25*g['effort_limit']/g['stiffness']])
    for side in ('left', 'right'):
        for n in range(1, 6):
            i = m.geom(f'{side}_foot{n}_collision').id
            assert m.geom_condim[i] == 3 and m.geom_priority[i] == 1 and m.geom_friction[i,0] == .6
    print('Official joint, home and foot checks passed', spec.xml, flush=True)
    return spec


def stress(spec, root, log):
    starts = set()
    for line in log.read_text().splitlines():
        if 'Unitree_H1_2: numerical reset' not in line:
            continue
        match = re.search(r'episode_steps=\[([^]]+)\].*?reference_frames=\[([^]]+)\]', line)
        if match:
            ages, frames = [list(map(int, part.split(','))) for part in match.groups()]
            starts.update(f-a for f,a in zip(frames, ages, strict=True))
    assert starts
    m = spec.model
    data = mj.MjData(m)
    rng = np.random.default_rng(42)
    run = 0
    # Historical logs use rank-local frame numbers without rank identifiers.
    for rank in range(4):
        offset = 0
        for shard in range(rank*32, rank*32+32):
            folder = root / f'shard_{shard:03d}'
            count = json.loads((folder / (spec.id+'.record')).read_bytes())['frames']
            targets = sorted(f-offset for f in starts if offset <= f < offset+count)
            offset += count
            if not targets:
                continue
            x = np.load(folder / (spec.id+'.npy'), mmap_mode='r')
            for f in targets:
                mj.mj_resetData(m, data)
                s = x[f].astype(float)
                data.qpos[:7] = s[:7]
                data.qpos[7:] = s[13:40].clip(spec.lower,spec.upper)
                mj.mj_normalizeQuat(m, data.qpos)
                data.qvel[:3] = s[7:10]
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, data.qpos[3:7])
                data.qvel[3:6] = rot.reshape(3,3).T @ s[10:13]
                data.qvel[6:] = s[40:]
                for _ in range(40):
                    data.ctrl[:] = spec.default + spec.scale*rng.normal(0,.1,m.nu)
                    mj.mj_step(m, data, nstep=4)
                    assert not any(w.number for w in data.warning)
                    assert all(np.isfinite(v).all() for v in (data.qpos,data.qvel,data.qacc))
                run += 1
            del x
    print('PASS',run,'starts',run*160,'substeps. Max RSS MiB:',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config',type=Path)
    ap.add_argument('--log',type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config)
    robot = check(cfg)
    if args.log:
        stress(robot,Path(cfg['dataset']['packed_index']).parent,args.log)
