"""Generate a four-rank Stage 2 configuration for the CM assets."""
import argparse
import json
from pathlib import Path
import re

import mujoco as mj
import numpy as np
import yaml

from .config import load_config, validate
from . import unitree_h12
from .robot import load_robot, RobotKinematics, semantic_union


def semantic(robot, joint):
    n = joint.removesuffix('_joint').lower()
    side = {'l': 'left_', 'r': 'right_'}
    if robot == 'T800':
        n = n[4:]
        if n[-2:] in ('_l','_r'):
            n = side[n[-1]] + n[:-2]
    if robot == 'azureloong':
        n = n[2:]
        n = re.sub('^(hip|knee|ankle)_([lr])_', lambda m: side[m[2]]+m[1]+'_', n)
    if robot == 'noetix_e1':
        n = re.sub('^([lr])_(leg|arm)_', lambda m: side[m[1]], n)
        # The first two axes in each neutral hip are X, Z in this asset.
        n = n.replace('hip_roll','hip_tmp').replace('hip_yaw','hip_roll').replace('hip_tmp','hip_yaw')
    match = re.fullmatch(r'(leg|z?arm)_([lr])_?(\d+)', n)
    if match:
        parts = ['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll']
        if robot == 'kuavo':
            parts[:3] = ['hip_roll','hip_yaw','hip_pitch']
        if match[1] != 'leg':
            parts = ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_yaw','wrist_roll','wrist_pitch']
            if robot == 'azureloong':
                parts[-3:] = ['wrist_pitch','wrist_roll','wrist_yaw']
        return side[match[2]] + parts[int(match[3])-1]
    n = {'torso':'waist_yaw', 'torso_yaw':'waist_yaw','zhead_1':'head_yaw','zhead_2':'head_pitch'}.get(n,n)
    return (n.removeprefix('aa_').replace('knee_pitch','knee').replace('elbow_pitch','elbow')
            .replace('_arm_yaw','_shoulder_yaw'))


def control(model, info, assets):
    names = info['joints']
    assert sorted(model.actuator_trnid[:,0]) == list(range(1,len(names)+1))
    mapping = {}
    if 'ten01' in info:
        data = json.loads((assets/info['ten01']['mapping']).read_bytes())
        mapping = {n: (p,d) for n,p,d in zip(data['names'], data['kp'], data['kd'], strict=True)}
        assert set(mapping) == set(names)
    position = info['input'] == 'position_rad'
    source = 'MJCF' if position else 'ten01' if mapping else 'estimated'
    effort, kp, kd = [], {}, {}
    for j,n in enumerate(names,1):
        i = int(np.flatnonzero(model.actuator_trnid[:,0] == j)[0])
        gear = abs(model.actuator_gear[i,0])
        caps = []
        if model.jnt_actfrclimited[j]:
            caps.append(min(abs(model.jnt_actfrcrange[j])))
        if model.actuator_forcelimited[i]:
            caps.append(gear*min(abs(model.actuator_forcerange[i])))
        if not position and model.actuator_ctrllimited[i]:
            caps.append(gear*min(abs(model.actuator_ctrlrange[i])))
        limit = float(min(caps))
        effort.append(limit)
        if position:
            assert gear == 1
            p, d = model.actuator_gainprm[i,0], -model.actuator_biasprm[i,2]
        elif mapping:
            p, d = mapping[n]
        else:
            p, d = limit, 0.06*limit
        kp[n], kd[n] = float(p), float(d)
    settings = dict(effort_limit=effort, effort_limit_scale=1., stiffness=kp, damping=kd, action_scale=.25)
    default = dict(zip(names,model.qpos0[7:].tolist(),strict=True))
    return dict(gains_source=source, control_joints=dict(names=names),
                training=dict(control=settings,init_state=dict(default_joint_angles=default)))


def write(path, obj):
    path.write_text(yaml.safe_dump(obj,sort_keys=False))
    return str(path)


def build(root, assets, source):
    folder = root/'config'
    folder.mkdir(exist_ok=True)
    cfg = load_config(Path(__file__).resolve().parents[1]/'stage2/config.yaml')
    cfg['robots'] = []
    cfg['sim']['mjwarp_newton'] = True
    cfg['dataset'].update(manifest=str(root/'index.json'), packed_index=str(root/'index.json'),
                          gpu_sharded=True, lazy_fk=True, host_packed=False, shards_per_batch=128)
    cfg['replay']['steps_per_env'] = 512
    cfg['training'].update(initial_collect_steps=40,world_model_warmup_iterations=500,iterations=100000)
    cfg['world_model']['compile'] = False
    gains = {}
    pd_file = assets/'humanoid_6_models_pd_gains.yaml'
    if pd_file.exists():
        aliases = {'unitree_h2':'Unitree_H2','engineai_t800':'T800'}
        gains = {aliases.get(k,k):v for k,v in yaml.safe_load(pd_file.read_bytes())['robots'].items()}
    specs = []
    for name,v in json.loads((assets/'manifest.json').read_bytes()).items():
        official = name == 'Unitree_H1_2'
        path = str(unitree_h12.official_xml(assets) if official else assets/v['xml'])
        stem = name + '_rl_mjlab' if official else name
        m = mj.MjModel.from_xml_path(path)
        template = assets/name/'tracking.yaml'
        if template.exists() and not official:
            spec = yaml.safe_load(template.read_bytes())
            ctl = dict(gains_source='Seed_train', training=spec.pop('training'),
                       control_joints=spec.pop('control_joints'))
            assert set(ctl['control_joints']['names']) == set(v['joints'])
            spec.update(mjcf=path, drop_unused_sensors=True,
                        control_file=write(folder/(stem+'_control.yaml'),ctl),
                        reference=dict(format='qpos_npz',source_dir=str(source/name),root_quat_order='wxyz'))
        else:
            d = mj.MjData(m)
            mj.mj_forward(m,d)
            names = v['joints']
            assert names == [m.joint(i).name for i in range(1,m.njnt)]
            slots = {n:semantic(name,n) for n in names}
            signs = {n:int(np.sign(axis[np.argmax(abs(axis))])) for n,axis in zip(names,d.xaxis[1:],strict=True)}
            bodies = {s:m.body(m.jnt_bodyid[j]).name for j,s in enumerate(slots.values(),1)}
            root_body = m.body(m.jnt_bodyid[0]).name
            def last(prefix):
                return [b for s,b in bodies.items() if s.startswith(prefix)][-1]
            torso = last('waist_')
            legs, arms = [], []
            for side in ['left_','right_']:
                foot, hand = last(side+'ankle'), last(side)
                if name == 'Roban':
                    hand = side[0]+'_handball'
                if name == 'T800':
                    hand, foot = 'LINK_WRIST_END_'+side[0].upper(), 'LINK_FOOT_'+side[0].upper()
                # Several assets list arms before legs.
                if name not in ('Roban','T800'):
                    hand = [b for s,b in bodies.items() if s.startswith((side+'elbow',side+'wrist'))][-1]
                legs.extend([bodies[side+'hip_roll'],bodies[side+'knee'],foot])
                arms.extend([bodies[side+'shoulder_roll'],bodies[side+'elbow'],hand])
            tracked = [root_body,*legs,torso,*arms]
            assert len(set(tracked)) == 14, (name,tracked)
            ctl = unitree_h12.control(names) if official else control(m,v,assets)
            if name in gains and not official:
                pd = gains[name]['joint_pd']
                if set(pd) != set(names) or len(pd) != gains[name]['dof']:
                    raise ValueError(f'{name}: PD keys must match all controlled joints')
                ctl['gains_source'] = 'humanoid_6_models_pd_gains.yaml'
                ctl['training']['control'].update(
                    stiffness={key: float(pd[key][0]) for key in names},
                    damping={key: float(pd[key][1]) for key in names})
            elif gains and ctl['gains_source'] == 'estimated':
                raise ValueError(f'{name}: missing PD reference')
            spec = dict(id=name,mjcf=path,root_body=root_body,control='joint_pd',drop_unused_sensors=True,
                        control_file=write(folder/(stem+'_control.yaml'),ctl), tracked=tracked,
                        torso=torso,hands=arms[2::3],feet=legs[2::3],semantic=slots,signs=signs,
                        reference=dict(format='qpos_npz',source_dir=str(source/name),root_quat_order='wxyz'))
        if official:
            spec['unitree_rl_profile'] = unitree_h12.PROFILE
        robot = dict(id=name,spec=write(folder/(stem+'.yaml'),spec),num_envs=1024)
        cfg['robots'].append(robot)
        compiled = load_robot(robot,cfg['sim'])
        RobotKinematics(compiled,'cpu')
        specs.append(compiled)
        print(name,ctl['gains_source'],compiled.effort.min(),compiled.effort.max())
    print('Slots',semantic_union(specs))
    validate(cfg,4)
    write(root/'stage2_15r.yaml',cfg)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--assets', type=Path, default=Path('/cloud/share/assets'))
    p.add_argument('--source', type=Path, default=Path('/cloud/share/datasets/CM'))
    a = p.parse_args()
    build(a.root.resolve(),a.assets.resolve(),a.source.resolve())
