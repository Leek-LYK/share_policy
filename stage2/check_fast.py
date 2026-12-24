"""Check fast tracking math. Run with torchrun --standalone --nproc-per-node=2 --module stage2.check_fast."""
from copy import deepcopy

import torch
import torch.distributed as dist

from multi_robot_mimic.imagination_objective import actor_objective
from multi_robot_mimic.networks import MaskedNorm, SharedNorm, flush_moments
from multi_robot_mimic.replay import Replay
from multi_robot_mimic.returns import actor_return


def check_moments():
    # Simulate the feature masks and scalar live counts used in collection.
    reference = [SharedNorm(5), MaskedNorm(11), MaskedNorm(27)]
    for norm in reference:
        norm.max_count = 55
    batched = deepcopy(reference)
    for i in range(10):
        if i == 5:
            # Exercise both the vectorized case and heterogeneous count caps.
            reference[0].max_count = batched[0].max_count = 90
        pending = []
        for a, b in zip(reference, batched, strict=True):
            x = torch.randn(11, a.mean.numel()) + dist.get_rank()
            mask = torch.rand(11, a.count.numel()) > .3
            if i == 0 or a.count.ndim:
                mask[:, 0] = False
            a.update(x, mask)
            b.update(x, mask, pending=pending)
        flush_moments(pending)
        for a, b in zip(reference, batched, strict=True):
            torch.testing.assert_close(a.state_dict(), b.state_dict())


def check_windows():
    replay = Replay(19, 6, 'cpu', 4)
    k = 7
    for i in range(50):
        row = {key: torch.zeros_like(t[0]) for key, t in replay.data.items()}
        row['s'].fill_(i)
        row['invalid'] = torch.arange(6) == (i % 10)
        row['terminated'][0] = i % 8 == 2
        row['truncated'][1] = i % 9 == 5
        replay.add(row)
        if replay.size < k:
            continue
        torch.manual_seed(i)
        age = torch.randint(replay.size-k+1, (64, 1))
        env = torch.randint(replay.N, (64, 1))
        expected = replay._at(age + torch.arange(k), env)
        torch.manual_seed(i)
        actual = replay.tracking_window(replay.tracking_indices(64, k))
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value)
        live = torch.ones(64, dtype=torch.bool)
        for t in range(k):
            assert torch.equal(actual['mask'][:, t], live & ~expected['invalid'][:, t])
            live &= ~(expected['terminated'][:, t] | expected['truncated'][:, t])


def check_objective():
    r = torch.randn(32, 64, requires_grad=True)
    d = torch.rand_like(r)
    d[::7, :3] = 1.
    d.requires_grad_()
    v = torch.randn(64, requires_grad=True)
    ref, _, active = actor_return(r, d, v, .99)
    out, new_active, _ = actor_objective(r, d, v, .99, loop_cumprod=True)
    torch.testing.assert_close(active, new_active)
    torch.testing.assert_close(ref, out)
    torch.testing.assert_close(torch.autograd.grad(ref.sum(), (r,d,v)),
                               torch.autograd.grad(out.sum(), (r,d,v)), atol=2e-5, rtol=1e-5)


if __name__ == '__main__':
    dist.init_process_group('gloo')
    try:
        torch.manual_seed(17 + dist.get_rank())
        check_moments()
        check_windows()
        check_objective()
        print('Moments, ring windows and actor objective gradients OK', dist.get_rank())
    finally:
        dist.destroy_process_group()
