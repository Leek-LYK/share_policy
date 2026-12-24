"""Read CM via the Stage 2 GPU loader without starting training."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from .config import load_config, validate
from .hybrid_sampling import HybridResetSampler
from .hybrid_score import MotionTrackingScore
from .robot import load_robot
from .seed import SeedShards, read_reference


def check(root, cfg, rank, specs, full):
    device = torch.device('cuda',rank)
    torch.cuda.set_device(device)
    if torch.cuda.mem_get_info(device)[0] < (25 if full else 4)*2**30:
        raise RuntimeError('Insufficient free GPU memory for loader check')
    shards = SeedShards(root/'index.json', [s.id for s in specs], lazy_fk=True,
                        shards_per_batch=128, gpu_partition=(rank,4))
    live = []
    total = 0
    for spec in specs:
        print(rank,spec.id,flush=True)
        bank = shards.load(0,spec,device,'float16')
        bank.kin.prepare_batched_fk()
        mdp = MotionTrackingScore.from_training(spec,bank,device,cfg['training'])
        sampler = HybridResetSampler(bank,256,.02,mdp.max_step_reward,workers=1)
        frames = sampler.sample(256,None)
        assert bank._packed.device == device and bank._packed.dtype == torch.float16
        assert all(torch.isfinite(t).all() for t in (bank.goal(frames,10),*bank.body_state(frames)))
        entries, stored = shards.read(shards.local_shards.start,spec)
        entry = entries[0]
        expected = read_reference(entry['file'],spec,entry)
        actual = bank._packed[:len(expected)].cpu().numpy()
        assert np.array_equal(stored[:len(expected)],actual)
        # The raw reader rounds to FP32 first. Compare to that reference
        # within the rounding bound for FP16 including subnormals.
        np.testing.assert_allclose(actual,expected,rtol=.00049,atol=3.1e-8)
        total += bank._packed.nbytes
        if rank == 0:
            data = mj.MjData(spec.model)
            state = actual[0].astype(float)
            data.qpos[:] = np.r_[state[:7], state[13:13+spec.J]]
            data.ctrl[:] = data.qpos[7:]
            mj.mj_forward(spec.model,data)
            xyz = data.xpos[[spec.model.body(b).id for b in spec.tracked]]
            fk = bank.body_state(frames[:1]*0)[0][0].cpu().numpy()
            np.testing.assert_allclose(fk,xyz,atol=.003,rtol=.001)
            mj.mj_step(spec.model,data,nstep=50)
            assert np.isfinite(data.qpos).all() and not data.warning.number.any(), (spec.id,data.warning.number)
            with wp.ScopedDevice(str(device)):
                mw.put_model(spec.model)
        if full:
            live.append((bank,sampler,mdp))
        del bank, sampler, mdp
    torch.cuda.synchronize(device)
    print('rank', rank,'bank',total, 'allocated',torch.cuda.memory_allocated(device),
          'peak',torch.cuda.max_memory_allocated(device),flush=True)
    assert total == json.loads((root/'report.json').read_bytes())['train']['bytes_per_rank'][rank]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--full-first',action='store_true')
    args = p.parse_args()
    cfg = load_config(args.root/'stage2_15r.yaml')
    validate(cfg,4)
    wp.init()
    specs = [load_robot(r,cfg['sim']) for r in cfg['robots']]
    for rank in range(4):
        check(args.root,cfg,rank,specs,rank==0 and args.full_first)
        with torch.cuda.device(rank):
            torch.cuda.empty_cache()
