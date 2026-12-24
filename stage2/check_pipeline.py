"""Small CUDA regression checks for Stage 2. Run with python -m stage2.check_pipeline."""
from copy import deepcopy
from types import SimpleNamespace

import torch

from multi_robot_mimic.fast_getup import TrainingGraph
from multi_robot_mimic.hybrid_sampling import HybridResetSampler
from multi_robot_mimic.networks import Value
from multi_robot_mimic.sim import RobotEnv
from multi_robot_mimic.train import Learner


def check_value(device):
    cfg = dict(goal_frames=2, morphology_dim=4, value_hidden=[32, 16], robot_specific_normalization=True,
               value_minibatches=4, value_epochs=5, gamma=.99, lambda_return=.95)
    model = Value(cfg, 3, 2).to(device)

    def learner(pipeline):
        obj = Learner.__new__(Learner)
        obj.__dict__.update(device=device, value=deepcopy(model), t=cfg, w=dict(no_sync=True), horizon=8,
                            getup=False, full_motion=True, robot_norm=True, tracking_value_max=10., v_clip=0.,
                            uni_aligned=False, v_guard=None, grad_buckets={}, value_updates=0,
                            pipeline_tracking=pipeline, value_graphs={})
        obj.opt_v = torch.optim.Adam(obj.value.parameters(), lr=1e-3, fused=True)
        return obj

    plain, fast = learner(False), learner(True)
    ids = torch.arange(12, device=device).ge(7).long()
    for step in range(3):
        x = torch.randn(9, 12, model.net[0].in_features, device=device)
        mask = torch.rand_like(x).gt(.2).float()
        rewards = torch.rand(8, 12, device=device)
        done = (torch.rand_like(rewards) < .1).float()
        cont = (torch.rand_like(rewards) > .2).float()
        cont[:, 7:] = 0. if step == 0 else 1.
        losses = []
        for obj in (plain, fast):
            torch.cuda.manual_seed(step)
            losses.append(obj.fit_value(x, mask, rewards, done, cont, [7, 5], None, ids, [0, 1])[0])
        torch.testing.assert_close(*losses)
        torch.testing.assert_close(plain.value.state_dict(), fast.value.state_dict())
        torch.testing.assert_close(plain.opt_v.state_dict(), fast.opt_v.state_dict())
    assert plain.value_updates == fast.value_updates == 60 and len(fast.value_graphs) == 1


def check_sampler(device):
    motion = SimpleNamespace(device=device, num_frames=101, clip_len=torch.tensor([101]),
                             clip_id=torch.zeros(101, dtype=torch.long, device=device),
                             clip_end=torch.tensor([100], device=device))
    sampler = HybridResetSampler(motion, 32, .02, 1., workers=1)
    graph = TrainingGraph()
    cdf_ptr = sampler.cdf.data_ptr()
    for step in range(8):
        i = step % 2
        p = torch.zeros(sampler.bin_count, device=device)
        p[i] = 1.
        sampler._pending = p
        sampler.reset(None, None)
        assert sampler.cdf.data_ptr() == cdf_ptr
        frames = graph(lambda mask: sampler.sample(32, mask.any()), p.bool())
        assert (frames >= i*100//len(p)).all() and (frames < (i+1)*100//len(p)).all()


def check_transitions(device):
    # Use a deterministic command integrator on real, distinct CUDA streams.
    # Exercise the same fences, invalid-world path and snapshots as MJWarp.
    learner = Learner.__new__(Learner)
    learner.pipeline_tracking = learner.fast_tracking = True
    learner.active_robot_indices = range(3)
    learner.bodies = []
    learner._collection_action = lambda i, b, a: (b.env.prepare_step(b.env.state(), a), a.clone(), a, a)
    resets = []

    def robot(i):
        e = RobotEnv.__new__(RobotEnv)
        e.device, e.n = device, 8
        e.cfg = dict(action_clip=2., backend="mjwarp", max_episode_steps=500)
        e.motion = SimpleNamespace(clip_id=torch.zeros(50, dtype=torch.long, device=device),
                                   clip_end=torch.tensor([49], device=device))
        e.mdp = SimpleNamespace(reward=lambda s, f, a, prev, terms: s[0][:, 0].clone(),
                                termination=lambda s, f: torch.zeros_like(f, dtype=torch.bool))
        e.getup = e.getup_push = e.paper_dynamics = e.reward_graph = e.reset_sampler = e.actuator_order = None
        e.check_warp_capacity = e.robustness = e.stubborn = False
        e.reset_invalid_worlds = True
        e.default, e.scale, e.offset_slice, e.sim_steps = 0., 1., slice(1, 2), 0
        e.f = torch.zeros(e.n, dtype=torch.long, device=device)
        e.ep_step = e.f.clone()
        e.qpos = torch.zeros(e.n, 8, device=device)
        e.qpos[:, 3] = 1.
        e.qvel = torch.zeros(e.n, 7, device=device)
        e.qacc, e.qacc_ws = torch.zeros_like(e.qvel), torch.zeros_like(e.qvel)
        e.qadr, e.vadr = torch.tensor([7], device=device), torch.tensor([6], device=device)
        e.ctrl = torch.zeros(e.n, 1, device=device)
        e.a_prev, e.xi = e.ctrl.clone(), e.qpos.clone()
        e.torch_warp_stream = e.warp_stream = torch.cuda.Stream(device=device)
        e.wp = SimpleNamespace(ScopedStream=lambda stream, **kw: torch.cuda.stream(stream),
                               capture_launch=lambda fn: fn(), from_torch=lambda t: t)
        e.read_graph = TrainingGraph()
        e.graph = lambda: e.qpos[:, :1].add_(e.ctrl)
        e.spec = SimpleNamespace(id=f"mock{i}")
        e.wm = e.wd = None
        e.mw = SimpleNamespace(reset_data=lambda *args, reset: resets.append((i, reset.clone())))
        e.reset = lambda ended: None
        return SimpleNamespace(env=e, history=torch.full_like(e.ctrl, .5*(i+1)), exploration=None,
                               action_graph=TrainingGraph())

    learner.bodies = list(map(robot, learner.active_robot_indices))
    for step in range(7):
        if step == 6:
            learner.bodies[1].env.qacc[2, 0] = torch.nan
        for i, _, _, _, row in learner._transitions():
            delta = (i+1)*.5
            assert (row['s'][:, 0] == step*delta).all()
            bad = (torch.arange(8, device=device) == 2) & (step == 6 and i == 1)
            assert torch.equal(row["terminated"], bad) and torch.equal(row["invalid"], bad)
            assert (row["s1"][:, 0] == (step+1)*delta - bad.float()*delta).all()
            assert (row["r"] == (~bad).float()*(step+1)*delta).all()
    assert len(resets) == 1 and resets[0][0] == 1 and resets[0][1].nonzero().flatten().tolist() == [2]


if __name__ == "__main__":
    torch.manual_seed(42)
    cuda = torch.device("cuda:0")
    check_sampler(cuda)
    check_value(cuda)
    check_transitions(cuda)
    print("CUDA sampler, Value optimizer and stream checks passed, peak MiB", torch.cuda.max_memory_allocated()/2**20)
