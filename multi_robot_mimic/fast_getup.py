"""Fixed-shape kernels shared by tracking and get-up training. Sampling, NCCL and optimizers stay outside capture."""
import torch
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten

from .geometry import matvec


class TrainingGraph:
    """Capture a local inference or forward/backward pass with stable CUDA buffers.

    For backward passes, the caller owns the model and the function must clear
    gradients with set_to_none=True before backward. Consume outputs before the
    next call, as the graph reuses their storage.
    """
    def __init__(self, module=None):
        self.module = module
        self.warmups = 3
        self.graph = None

    def __call__(self, fn, *inputs):
        if self.warmups:
            self.warmups -= 1
            return fn(*inputs)
        flat, structure = tree_flatten(inputs)
        if self.graph is None:
            self.structure = structure
            self.buffers = [x.detach().clone() for x in flat]
            static = tree_unflatten(self.buffers, structure)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.results = tree_map_only(torch.Tensor, torch.Tensor.detach, fn(*static))
            self.grads = []
            if self.module is not None:
                self.grads = [(p, p.grad) for p in self.module.parameters()]
                print(f"Captured {type(self.module).__name__} forward/backward on {flat[0].device}", flush=True)
        else:
            if structure != self.structure or any(x.shape != buf.shape or x.dtype != buf.dtype
                                                   for x, buf in zip(flat, self.buffers, strict=True)):
                raise ValueError("Training graph inputs changed shape or layout")
            torch._foreach_copy_(self.buffers, flat)
            for p, grad in self.grads:
                p.grad = grad
        self.graph.replay()
        return self.results


def sensor_observation(state, action, mask, offset, default, noise):
    """Sensor-only Actor input in signed shared slots, including joint zero offsets."""
    _, rotation, _, angular, q, qd = state
    obs = torch.cat((-rotation[..., 2, :], matvec(rotation.transpose(-1, -2), angular),
                     (q - offset - default) * mask, qd * mask, action * mask), -1)
    if noise is not None:
        obs = obs + (2 * torch.rand_like(obs) - 1) * noise
    return obs


@torch.no_grad()
def collection_norms_frozen(world, policy, bodies, indices):
    """Only skip updates when every *active* feature has reached its count cap."""
    checks = []

    def check(norm, active=None):
        full = norm.count >= norm.max_count
        if active is not None:
            full = full | ~active[:norm.count.numel()].bool()
        checks.append(full.all())

    for b, i in zip(bodies, indices, strict=True):
        mask = b.slots.mask
        check(world.in_norm.bodies[i], world.input_mask(mask, b.morph))
        check(world.body_targets[i])
        if world.body_increments is not None:
            check(world.body_increments[i])
        check(policy.obs_norm.bodies[i], policy.sensor_mask(mask))
        dummy = mask.new_empty(policy.goal_frames, policy.goal_frame_dim)
        check(policy.goal_norm.bodies[i], policy.goal_features(dummy, mask)[1])
    return bool(torch.stack(checks).all())
