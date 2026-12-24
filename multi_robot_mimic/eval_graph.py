"""Graph replay for deterministic, unperturbed full-clip tracking."""
import torch

from .evaluate import observations
from .geometry import unflatten_state


def tracking_rollout(env, mdp, slots, morph, mask, policy, robot, training, target_steps,
                     active, reward_sums, steps, completed, error_sums, cap):
    # The simulator owns its own Warp graph and stream. Capture only the
    # PyTorch code on each side. Every persistent tensor is updated in place.
    history = None
    def prepare():
        nonlocal history
        new, goal = observations(env, mdp, history, training["history_frames"], training["goal_frames"])
        if history is None:
            history = new
        else:
            history.copy_(new)
        action = slots.unpack(policy(slots.observation(history), slots.actor_goal(goal), morph, mask, robot))
        return env.prepare_step(env.state(), action.masked_fill(~active[0, :, None], 0))

    def finish(before):
        tr = env.finish_step(before, env.read_step(before, False), False)
        if error_sums is not None:
            errors = mdp.tracking_errors(unflatten_state(tr["s1"]), env.f)
            error_sums.add_(torch.where(active[0, :, None], errors, 0.))
        reward_sums.add_(torch.where(active, tr["r"], 0))
        steps.add_(active)
        alive = active & ~tr["terminated"]
        completed.logical_or_(alive & tr["truncated"] & (steps == target_steps))
        active.copy_(alive & ~tr["truncated"])

    pre = torch.cuda.CUDAGraph()
    post = torch.cuda.CUDAGraph()
    for i in range(cap):
        if i < 4:
            finish(env.begin_step(prepare()))
        else:
            if i == 4:
                with torch.cuda.graph(pre):
                    prepared = prepare()
            pre.replay()
            before = env.begin_step(prepared)
            if i == 4:
                with torch.cuda.graph(post):
                    finish(before)
            else:
                # finish_step increments this Python counter during capture only.
                env.sim_steps += env.n
            post.replay()
        if (i + 1) % 32 == 0 and not active.any():
            break
