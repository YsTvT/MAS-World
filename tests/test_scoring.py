import pytest

from masworld.scoring import Checker
from masworld.summary import summarize_construction
from masworld.tasks import Task


def test_orientation_depth_occlusion_and_non_scored_materials():
    task = Task("box", 1, "one log", 20, {(1, 1, 1): ("oak_log", "y")}, (0, 0, 0), (2, 2, 2))
    scorer = Checker(task)
    assert scorer.score({})["view_hit_rate"] == 0
    cells = {(1, 1, 1): ("oak_log", "x")}
    s = scorer.score(cells)
    assert s["block_hit_rate"] == 0 and s["view_hit_rate"] == 1
    cells.update(task.targets)
    cells.update({(1, 1, 0): ("water", "A"), (1, 2, 1): ("lava", "A"), (1, 1, 3): ("sand", "A")})
    assert scorer.score(cells)["block_hit_rate"] == scorer.score(cells)["view_hit_rate"] == 1
    cells[1, 1, 2] = ("glass", "A")
    s = scorer.score(cells)
    assert s["block_hit_rate"] == 1 and s["views"]["south"] == 0 and s["view_hit_rate"] == 0.8
    cells[1, 1, 2] = ("oak_log", "x")
    assert scorer.score(cells)["view_hit_rate"] == 1
    # The bottom view is not scored.
    assert scorer.score({**cells, (1, 0, 1): ("stone", "A")})["view_hit_rate"] == 1


def test_macro_and_coverage():
    def row(uid, bhr, vhr):
        return {
            "episode_id": uid,
            "evaluation_status": "evaluated",
            "checks": {"block_hit_rate": bhr, "view_hit_rate": vhr},
            "success": bhr == vhr == 1,
        }

    rows = [
        row("398", 0.5, 0.3),
        row("399", 1, 1),
        {"episode_id": "400", "evaluation_status": "unassessed", "success": None},
    ]
    result = summarize_construction(rows, expected_episodes=4)
    assert result["macro_block_hit_rate"] == 0.75 and result["macro_view_hit_rate"] == 0.65
    assert result["strict_successes"] == 1 and result["coverage"] == 0.5
    assert result["pending_episodes"] == result["unassessed_episodes"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        summarize_construction([*rows, rows[0]], expected_episodes=4)
    with pytest.raises(ValueError, match="strict"):
        summarize_construction([{**rows[0], "success": True}], expected_episodes=1)
    with pytest.raises(ValueError, match="finite"):
        summarize_construction([row("x", float("nan"), 1)], expected_episodes=1)
