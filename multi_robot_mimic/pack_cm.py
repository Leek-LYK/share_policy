"""Build aligned 50 Hz FP16 motion shards from the audited CM source inventory."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import heapq
import io
import json
import multiprocessing as mp
from pathlib import Path
import time
import zipfile

import mujoco as mj
import numpy as np

from .seed_csv import resample_motion


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def balanced(rows, n):
    sizes = [(0, i) for i in range(n)]
    parts = [[] for _ in sizes]
    for row in sorted(rows, key=lambda r: (-r['frames'], r['sha'])):
        count, i = heapq.heappop(sizes)
        parts[i].append(row)
        heapq.heappush(sizes, (count + row['frames'], i))
    for part in parts:
        part.sort(key=lambda x: sha(x['sha'].encode()))
    return parts


def support_check(name, q):
    # Conservative flat-floor screen. A body-centred sphere encloses every
    # collision geom, so its bottom is a lower bound on the true ground gap.
    model, body, radius = bounds[name]
    if name not in scratch:
        scratch[name] = mj.MjData(model)
    data = scratch[name]
    air = below = 0
    for frame in q[::10]:
        data.qpos[:] = frame
        mj.mj_kinematics(model, data)
        z = data.xpos[body, 2]
        air = air + 1 if (z-radius).min() > .20 else 0
        below = below + 1 if z.min() < -.15 else 0
        if air >= 5:
            return 'unsupported'
        if below >= 3:
            return 'below_floor'
    return None


def read_motion(name, row):
    path = row['path']
    data = (args.source / name / path).read_bytes()
    if sha(data) != checksums[name][path]:
        raise RuntimeError(f'Integrity mismatch: {name}/{path}')
    v = assets[name]
    n = row['frames']
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if z['robot_joint_names'].tolist() != v['joints']:
            raise ValueError('joint_order')
        if z['fps'].item() != 50 or not np.array_equal(z['frame_ids'], np.arange(n)):
            raise ValueError('time_axis')
        q = z['qpos'].astype(np.float64)
    if q.shape != (n, v['nq']) or n < 50 or not np.isfinite(q).all():
        raise ValueError('invalid_qpos')
    norm = np.linalg.norm(q[:, 3:7], axis=1)
    if np.max(abs(norm - 1)) > .002:
        raise ValueError('quaternion')
    lo, hi = limits[name]
    j = q[:, 7:]
    excess = np.maximum(lo-j, j-hi).max()
    dp = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)
    dq = np.abs(np.diff(j, axis=0))
    dot = np.abs((q[1:, 3:7]*q[:-1, 3:7]).sum(1)/(norm[:-1]*norm[1:]))
    angle = 2*np.arccos(dot.min().clip(0, 1))
    stats = [float(t) for t in (max(0, excess), dp.max(), dq.max(), angle, q[:, 2].min(), q[:, 2].max())]
    reasons = []
    if excess > .10:
        reasons.append('joint_limit')
    if dp.max() > .35:
        reasons.append('root_jump')
    if dq.max() > 1.2:
        reasons.append('joint_jump')
    if angle > .85:
        reasons.append('rotation_jump')
    if q[:, 2].min() < -.1 or q[:, 2].max() > 3:
        reasons.append('height')
    if dp.max() < 1e-6 and dq.max() < 1e-6:
        reasons.append('frozen')
    if reasons:
        return None, reasons, stats
    bad = support_check(name, q)
    if bad:
        return None, [bad], stats
    # CM qpos is wxyz; the project's public resampler expects xyzw.
    q[:, 3:7] = q[:, [4, 5, 6, 3]]
    m = resample_motion(q, 50., 50.)
    state = np.concatenate((m.root_pos, m.root_quat, m.root_lin_vel_w, m.root_ang_vel_w,
                            m.joint_pos, m.joint_vel), axis=1).astype(np.float16)
    if len(state) != n or not np.isfinite(state).all():
        raise ValueError('fp16')
    return state, [], stats


def pack(job):
    split, number, name = job
    part = splits[split][number]
    folder = args.output / ('' if split == 'train' else split) / f'shard_{number:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.with_suffix('.record').exists():
        return json.loads(target.with_suffix('.record').read_text())
    arrays, meta, rejected, samples = [], [], [], []
    for row in part:
        try:
            state, reasons, stats = read_motion(name, row)
            samples.append(stats)
        except (ValueError, KeyError, zipfile.BadZipFile) as e:
            state, reasons, stats = None, [str(e)], []
        if state is None:
            rejected.append([row['path'], reasons, stats])
            continue
        up = 1 - 2 * np.square(state[:, 4:6].astype(np.float32)).sum(1)
        low = (up < .55) & (state[:, 2] < .58)
        stage = ('ground' if low.mean() > .75 else 'locomotion'
                 if np.linalg.norm(state[:, 7:9].astype(np.float32), axis=1).mean() > .45 else 'gesture')
        meta.append(dict(robot_id=name, source_clip_id=row['path'][:-4], source_variant='original',
                         file=str(args.source/name/row['path']), split=split, source_fps=50, source_t0=0.,
                         source_quat_order='wxyz', format='qpos_npz', length_50hz=len(state),
                         phases=[dict(start=0, end=len(state), stage=stage)], lie_frames=[]))
        arrays.append(state)
    if not arrays:
        raise RuntimeError(f'Empty shard: {job}: {rejected[:2]}')
    values = np.concatenate(arrays)
    np.save(target.with_suffix('.npy'), values)
    text = (json.dumps(meta, separators=(',', ':'), ensure_ascii=False)+'\n').encode()
    target.with_suffix('.json').write_bytes(text)
    record = dict(files=len(part), clips=len(meta), frames=len(values), lie_resets=0,
                  metadata_sha256=sha(text), states_sha256=sha(memoryview(values)),
                  reasons=dict(Counter(r for _, rs, _ in rejected for r in rs)))
    if args.pilot:
        record['percentiles'] = np.percentile(samples, [50, 95, 100], axis=0).round(4).tolist()
    write(target.with_suffix('.rejects'), rejected)
    tmp = target.with_suffix('.tmp')
    write(tmp, record)
    tmp.replace(target.with_suffix('.record'))
    return record


def main():
    global args, assets, limits, checksums, splits, bounds, scratch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('/cloud/share/datasets/CM'))
    p.add_argument('--assets', type=Path, default=Path('/cloud/share/assets'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    assets = json.loads((args.assets/'manifest.json').read_text())
    md = args.source/'_metadata'
    raw = (md/'inventory.jsonl').read_bytes()
    rows, duplicate = {}, []
    for row in map(json.loads, raw.splitlines()):
        if row['sha'] in rows:
            duplicate.append([row['path'], rows[row['sha']]['path']])
        else:
            rows[row['sha']] = row
    ordered = sorted(rows.values(), key=lambda r: sha(('cm15-v1/'+r['sha']).encode()))
    cut = round(len(ordered)*.025)
    splits = dict(train=balanced(ordered[2*cut:], 128), validation=balanced(ordered[:cut], 4),
                  test=balanced(ordered[cut:2*cut], 4))
    if args.pilot:
        splits = {'train': [ordered[:96]]}
    checksums, limits, bounds, scratch = {}, {}, {}, {}
    hashes = dict(inventory=sha(raw), assets=sha((args.assets/'manifest.json').read_bytes()),
                  code=sha(Path(__file__).read_bytes()), pilot=args.pilot)
    for name, v in assets.items():
        model = mj.MjModel.from_xml_path(str(args.assets/v['xml']))
        assert [model.joint(i).name for i in range(1, model.njnt)] == v['joints']
        limits[name] = model.jnt_range[1:].T.copy()
        collision = (model.geom_bodyid > 0) & ((model.geom_contype | model.geom_conaffinity) != 0)
        body = model.geom_bodyid[collision]
        radius = np.linalg.norm(model.geom_pos[collision], axis=1) + model.geom_rbound[collision]
        bounds[name] = model, body, radius
        data = (md/(name+'.sha256')).read_bytes()
        hashes[name] = sha(data)
        checksums[name] = {p: key for key, p in (line.split('  ', 1) for line in data.decode().splitlines())}
    token = args.output/'inputs.json'
    if token.exists() and json.loads(token.read_text()) != hashes:
        raise RuntimeError('Input set changed. Use a new directory.')
    write(token, hashes)
    write(args.output/'duplicates.json', duplicate)
    jobs = [(key, i, robot) for key, groups in splits.items() for i in range(len(groups)) for robot in assets]
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork')) as pool:
        for i, (job, rec) in enumerate(zip(jobs, pool.map(pack, jobs), strict=True), 1):
            if args.pilot:
                print(job[2], rec['clips'], rec['reasons'], rec['percentiles'][1:], flush=True)
            elif i % 30 == 0 or i == len(jobs):
                print(i, '/', len(jobs), round(time.monotonic()-start, 1), 'seconds', flush=True)
    for split, groups in splits.items():
        dst = args.output / ('' if split == 'train' else split)
        shards = {}
        with (dst/'rejected.jsonl').open('w') as log, (dst/'sources.jsonl').open('w') as sources:
            for i, group in enumerate(groups):
                key = f'shard_{i:03d}'
                shards[key] = {}
                for row in group:
                    print(json.dumps(dict(shard=key, path=row['path'], sha=row['sha'], frames=row['frames'])), file=sources)
                for name in assets:
                    base = dst/key/name
                    shards[key][name] = json.loads(base.with_suffix('.record').read_text())
                    for path, reasons, stats in json.loads(base.with_suffix('.rejects').read_text()):
                        print(json.dumps(dict(robot=name, path=path, reasons=reasons, stats=stats)), file=log)
        robots = {name: {k: sum(x[name][k] for x in shards.values()) for k in ('files','clips','frames','lie_resets')}
                  for name in assets}
        obj = dict(format='seed_packed_v1', split=split, dataset='CM', control_hz=50, storage='fp16_shards',
                   robots=robots, shards=shards, inventory_sha256=sha(raw))
        write(dst/'index.tmp', obj)
        (dst/'index.tmp').replace(dst/'index.json')


if __name__ == '__main__':
    main()
