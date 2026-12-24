"""Check Stage 3 batched FK, actor observations and graph gradients."""
import argparse
import json
from types import SimpleNamespace
from pathlib import Path

import torch

from multi_robot_mimic.fast_getup import TrainingGraph, sensor_observation
from multi_robot_mimic.geometry import quat_to_mat
from multi_robot_mimic.replay import Replay
from multi_robot_mimic.robot import RobotKinematics, SlotMap, load_robot, semantic_union
from multi_robot_mimic.task import RobotMDP


def check_robot(spec, slots):
    kin = RobotKinematics(spec, "cpu")
    sm = SlotMap(spec, slots, "cpu", sensor_only=True)
    mdp = RobotMDP(spec, SimpleNamespace(kin=kin), "cpu", sensor_only=True)
    def rand(n):
        return torch.randn(3, 5, n, requires_grad=True)
    state = (rand(3), quat_to_mat(torch.nn.functional.normalize(rand(4), dim=-1)),
             rand(3), rand(3), rand(spec.J), rand(spec.J))
    baseline = kin.forward(*state)
    kin.prepare_batched_fk()
    packed = kin.forward(*state)
    torch.testing.assert_close(baseline, packed)
    grad = tuple(torch.randn_like(x) for x in baseline)
    torch.testing.assert_close(torch.autograd.grad(baseline, state, grad),
                               torch.autograd.grad(packed, state, grad), atol=2e-5, rtol=1e-5)
    a, xi = rand(spec.J), rand(spec.J+4)
    actual = sensor_observation(sm.state(state), sm.pack(a), sm.mask, sm.pack(xi[..., 1:1+spec.J]),
                                sm.pack(mdp.default_q), None)
    expected = sm.observation(mdp.obs(state, a, xi, None))
    torch.testing.assert_close(actual, expected)


def check_replay():
    replay = Replay(19, 6, "cpu", 4, getup=True)
    ids = torch.arange(200) // 10
    ends = torch.arange(9, 200, 10)
    for step in range(46):
        row = {k: torch.zeros_like(t[0]) for k, t in replay.data.items()}
        row["s"].fill_(step)
        row["f"].fill_(step)
        row["invalid"][1] = step % 11 == 2
        row["cut"][2] = step % 7 == 4
        row["terminated"][3] = step % 13 == 0
        row["truncated"][4] = step % 9 == 3
        row["immune"][5] = True
        replay.add(row)
        if step < 7:
            continue
        assert replay.eligible(ends[ids]).equal(replay.eligible(ends, clip_id=ids))
        torch.manual_seed(step)
        ref = replay.sample_window(64, 8)
        torch.manual_seed(step)
        actual = replay.getup_window(replay.getup_indices(64, 8))
        for name, value in actual.items():
            assert value.equal(ref[name]), (step, name)
    print("Replay OK")


def check_graph():
    inference = TrainingGraph()
    history = torch.zeros(2, 10, device="cuda")
    for step in range(9):
        history = inference(lambda x: x + 1, history)
        assert (history == step + 1).all()
    model = torch.nn.Linear(10, 3, device="cuda")
    graph = TrainingGraph(model)
    def backward(x, y):
        model.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        loss.backward()
        return loss.detach()
    for _ in range(9):
        x, y = torch.randn(16, 10, device="cuda"), torch.randn(16, 3, device="cuda")
        ref = backward(x, y)
        grads = [p.grad.clone() for p in model.parameters()]
        torch.testing.assert_close(graph(backward, x, y), ref)
        for p, g in zip(model.parameters(), grads):
            torch.testing.assert_close(p.grad, g)
            with torch.no_grad():
                p.add_(p.grad, alpha=-0.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Stage 3 resolved_config.json")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    cfg = json.loads(args.config.read_text())
    specs = [load_robot(robot, cfg["sim"]) for robot in cfg["robots"]]
    for spec in specs:
        check_robot(spec, semantic_union(specs))
        print(spec.id, "OK")
    check_replay()
    if args.cuda:
        check_graph()
        print("Graph gradients OK")
