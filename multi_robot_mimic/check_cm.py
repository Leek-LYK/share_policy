"""Audit the packed CM release and generate common holdout lists and counts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import argparse

import numpy as np


def verify(job):
    path, robot, rec, group, width, split = job
    buf = path.with_suffix('.json').read_bytes()
    assert sha256(buf).hexdigest() == rec['metadata_sha256'], path
    rows = json.loads(buf)
    arr = np.load(path.with_suffix('.npy'), mmap_mode='r')
    assert arr.shape == (rec['frames'], width) and arr.dtype == np.float16, path
    assert sha256(memoryview(arr)).hexdigest() == rec['states_sha256'], path
    assert np.isfinite(arr).all(), path
    assert sum(r['length_50hz'] for r in rows) == len(arr), path
    ids = {r['source_clip_id']+'.npz' for r in rows}
    assert len(ids) == len(rows) == rec['clips'], path
    assert all(r['robot_id'] == robot and r['split'] == split and
               group[r['source_clip_id']+'.npz'] == r['length_50hz'] for r in rows), path
    rejected = json.loads(path.with_suffix('.rejects').read_bytes())
    assert ids | {r[0] for r in rejected} == group.keys(), path
    assert len(ids)+len(rejected) == len(group) == rec['files'], path
    assert Counter(k for _, rs, _ in rejected for k in rs) == rec['reasons'], path
    return arr.nbytes, ids


def audit(root, assets):
    if not __debug__:
        raise RuntimeError('Run without -O')
    manifest = json.loads((assets/'manifest.json').read_bytes())
    seen = set()
    report = {}
    for split in ['train','validation','test']:
        folder = root if split == 'train' else root/split
        index = json.loads((folder/'index.json').read_bytes())
        assert index['split'] == split and manifest.keys() == index['robots'].keys()
        groups = {key: {} for key in index['shards']}
        for row in map(json.loads, (folder/'sources.jsonl').read_bytes().splitlines()):
            assert row['sha'] not in seen
            seen.add(row['sha'])
            groups[row['shard']][row['path']] = row['frames']
        jobs = [(folder/key/name, name, shard[name], groups[key], 13+2*len(v['joints']), split)
                for key, shard in index['shards'].items() for name, v in manifest.items()]
        totals = [0]*4
        counts = {name:Counter() for name in manifest}
        common, reasons = set(), Counter()
        with ThreadPoolExecutor(10) as pool:
            for i, (job, (size, ids)) in enumerate(zip(jobs, pool.map(verify, jobs), strict=True)):
                _, name, rec, group, _, _ = job
                if i % len(manifest) == 0:
                    matched = set(group)
                matched.intersection_update(ids)
                if (i+1) % len(manifest) == 0:
                    common.update(matched)
                totals[4*i//len(jobs)] += size
                counts[name].update({k:rec[k] for k in ('files','clips','frames','lie_resets')})
                reasons.update(rec['reasons'])
        assert counts == index['robots']
        info = dict(checked=len(jobs), common=len(common), bytes_per_rank=totals, reasons=reasons,
                    **{k: sum(v[k] for v in counts.values()) for k in ('files','clips','frames')})
        print(split, info, flush=True)
        report[split] = dict(**info, robots=counts)
        if split != 'train':
            (folder/'common_ids.txt').write_text(''.join(s[:-4]+'\n' for s in sorted(common)))
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--assets', type=Path, default=Path('/cloud/share/assets'))
    options = parser.parse_args()
    audit(options.root, options.assets)
