"""DAgger signals: which decisions the student got wrong (stopping, missed turns), their weights, the weighted loss and
the margin loss."""
import json

import torch

from lightnav import tasks as T
from lightnav.data import Row
from lightnav.questions import KEYS, NUM_ACTIONS, STOP
from test_tasks import _train_module

F75, L45, R45 = KEYS.index("forward 75"), KEYS.index("left 45"), KEYS.index("right 45")


def _rollouts(path, decisions):
    with open(path, "w") as f:
        f.write(json.dumps({"episode_id": "7", "rows": decisions}) + "\n")
    return str(path)


def _d(step, frames, label, student, dist=None, facing=None):
    d = {"step": step, "frames": frames, "label": label, "student": student}
    if dist is not None:
        d["dist"] = dist
    if facing is not None:                  # degrees to the expert's waypoint after the student's / expert's answer
        d["what_if"] = {"student": {"turn_target": facing[0]}, "expert": {"turn_target": facing[1]}}
    return d


def test_overshoots_and_false_stops_far_from_the_goal_count_but_stops_inside_the_radius_do_not(tmp_path):
    path = _rollouts(tmp_path / "episodes.jsonl", [
        _d(0, 1, F75, STOP, dist=8.0),      # false stop, 8 m away
        _d(1, 3, F75, STOP, dist=2.0),      # stops inside 3 m: a success in VLN-CE, not a false stop
        _d(2, 5, STOP, L45, dist=0.4),      # the expert stops, the student turns on: overshoot
        _d(3, 6, F75, STOP),                # no distance in the rollout: taken from the replay
        _d(4, 8, F75, STOP),                # no distance anywhere: left out
        _d(5, 9, L45, F75, dist=9.0),       # disagrees, but not about stopping, and no what_if
        _d(6, 10, F75, None),               # the student was not asked
    ])
    replay = {"dagger1:7": (10.0, [10.0] * 6 + [6.5])}    # frame index 5 (the decision with 6 frames) is 10 m away
    got = T.disagreements(path, "dagger1", {k: (v[0], v[1][:6]) for k, v in replay.items()})
    assert got == {"dagger1:7-0": ("false_stop", STOP), "dagger1:7-2": ("overshoot", L45),
                   "dagger1:7-3": ("false_stop", STOP)}
    assert "dagger1:7-3" not in T.disagreements(path, "dagger1")


def test_a_missed_turn_is_an_answer_that_leaves_the_agent_facing_the_waypoint_much_worse(tmp_path):
    path = _rollouts(tmp_path / "episodes.jsonl", [
        _d(0, 1, L45, F75, facing=(60.0, 15.0)),    # straight on where the expert turns: 45 deg worse
        _d(1, 2, L45, R45, facing=(90.0, 0.0)),     # the wrong way
        _d(2, 3, F75, L45, facing=(20.0, 0.0)),     # worse, but by less than 30 deg
        _d(3, 4, L45, F75, facing=(10.0, 40.0)),    # the student's answer faces it better
    ])
    assert T.disagreements(path, "dagger3") == {"dagger3:7-0": ("missed_turn", F75),
                                                "dagger3:7-1": ("missed_turn", R45)}
    assert T.disagreements(path, "dagger3", turn_degrees=15) == {
        "dagger3:7-0": ("missed_turn", F75), "dagger3:7-1": ("missed_turn", R45), "dagger3:7-2": ("missed_turn", L45)}


def test_signals_weigh_stop_rows_and_false_stops_and_name_the_answer_to_avoid():
    row = lambda step, label: Row("dagger1", "7-%d" % step, "7", step, "go", label, step + 1, "7/")   # noqa: E731
    rows = [row(0, F75), row(2, STOP), row(5, L45), row(9, STOP)]
    wrong = {"dagger1:7-0": ("false_stop", STOP), "dagger1:7-2": ("overshoot", L45), "dagger1:7-5": ("missed_turn", F75)}
    assert T.dagger_signals(rows, wrong, 2.0, 3.0, stop_margin=0.5, turn_margin=0.25) == {
        "dagger1:7-0": (3.0, STOP, 0.5), "dagger1:7-2": (2.0, L45, 0.5), "dagger1:7-5": (1.0, F75, 0.25),
        "dagger1:7-9": (2.0, -1, 0.0)}
    assert T.dagger_signals(rows, wrong, 1.0, 1.0, turn_margin=0.25) == {"dagger1:7-5": (1.0, F75, 0.25)}
    assert T.dagger_signals(rows, wrong) == {}


def test_the_weighted_loss_with_weights_of_one_is_layas_loss():
    from laya.train import rlcd_loss, soft_ce_loss

    train = _train_module()
    torch.manual_seed(0)
    logits = torch.randn(6, NUM_ACTIONS)
    mask = torch.ones(6, NUM_ACTIONS, dtype=torch.bool)
    mask[0, 2:] = False                                     # a matching sample: 2 options
    target = torch.softmax(torch.randn(6, NUM_ACTIONS).masked_fill(~mask, -1e4), -1)
    qtype, ones = torch.zeros(6, dtype=torch.long), torch.ones(6)
    torch.manual_seed(1)
    a = rlcd_loss(logits, target, mask, qtype, 0.3)
    torch.manual_seed(1)
    b = train.weighted_loss(logits, target, mask, qtype, ones, 0.3)
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(soft_ce_loss(logits, target, mask), train.weighted_loss(logits, target, mask, qtype, ones))
    heavier = ones.clone()
    heavier[3] = 4.0
    per_row = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1)
    assert torch.allclose(train.weighted_loss(logits, target, mask, qtype, heavier),
                          train.weighted_loss(logits, target, mask, qtype, ones) + 3 * per_row[3] / 6)


def test_the_margin_loss_pushes_the_avoided_answer_below_the_label_only_where_it_is_too_close():
    train = _train_module()
    logits = torch.zeros(3, NUM_ACTIONS)
    logits[0, STOP], logits[0, F75] = 5.0, 0.0              # label far ahead of the avoided answer: no loss
    logits[1, STOP], logits[1, L45] = 0.0, 0.5              # the avoided answer is ahead: loss 1.0 + 0.5
    mask = torch.ones(3, NUM_ACTIONS, dtype=torch.bool)
    label = torch.tensor([STOP, STOP, F75])
    avoid = torch.tensor([F75, L45, -1])                    # row 2 has nothing to avoid
    ones = torch.ones(3)
    assert torch.isclose(train.margin_loss(logits, mask, label, avoid, ones, 1.0), torch.tensor(1.5 / 3))
    assert torch.isclose(train.margin_loss(logits, mask, label, avoid, torch.tensor([1.0, 0.5, 1.0]), 1.0),
                         torch.tensor(0.75 / 3))
    assert train.margin_loss(logits, mask, label, torch.full((3,), -1), ones, 1.0) == 0
