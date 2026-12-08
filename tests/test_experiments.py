"""Automated smoke tests for all 6 rl-atlas experiments and telemetry schema."""

from __future__ import annotations

import json
from pathlib import Path

from experiments import (
    exp01_gridworld_qlearning,
    exp02_alphazero_connect4,
    exp03_ppo_cartpole,
    exp04_dpo_preference,
    exp05_grpo_dapo_verifiable_math,
    exp06_parallel_test_time_search,
)


def _assert_valid_telemetry(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["experiment_id"]
    assert len(data["steps"]) >= 3
    for key in data["series_labels"]:
        assert key in data["steps"][0], f"Missing series key {key}"
    return data


def test_exp01_qlearning(tmp_path: Path) -> None:
    out = tmp_path / "exp01.json"
    run = exp01_gridworld_qlearning.run_experiment(episodes=200, seed=7, out=str(out))
    data = _assert_valid_telemetry(out)
    assert data["summary"]["final_qlearning_greedy"] >= -20.0
    assert run.summary["final_sarsa_greedy"] >= -30.0


def test_exp02_alphazero_connect4(tmp_path: Path) -> None:
    out = tmp_path / "exp02.json"
    run = exp02_alphazero_connect4.run_experiment(
        mode="numpy",
        iterations=3,
        games_per_iter=2,
        mcts_sims=8,
        eval_games=4,
        seed=7,
        out=str(out),
    )
    _assert_valid_telemetry(out)
    assert run.summary["final_win_rate_vs_random"] >= 0.5


def test_exp03_ppo_cartpole(tmp_path: Path) -> None:
    out = tmp_path / "exp03.json"
    run = exp03_ppo_cartpole.run_experiment(updates=12, steps_per_update=128, seed=7, out=str(out))
    _assert_valid_telemetry(out)
    assert run.summary["peak_return"] > 15.0


def test_exp04_dpo_preference(tmp_path: Path) -> None:
    out = tmp_path / "exp04.json"
    run = exp04_dpo_preference.run_toy_dpo(steps=40, seed=7, out=str(out))
    _assert_valid_telemetry(out)
    assert run.summary["final_pref_acc"] > run.summary["initial_pref_acc"]
    assert run.summary["dpo_expected_utility"] > run.summary["ref_expected_utility"]


def test_exp05_grpo_dapo_verifiable_math(tmp_path: Path) -> None:
    out = tmp_path / "exp05.json"
    run = exp05_grpo_dapo_verifiable_math.run_toy_comparison(steps=45, seed=7, out=str(out))
    _assert_valid_telemetry(out)
    assert run.summary["dapo_final_acc"] > 0.55
    assert run.summary["dr_grpo_final_acc"] > 0.55
    # Verifiable answer extractor check
    assert (
        exp05_grpo_dapo_verifiable_math.extract_boxed_or_final_number(
            "<think>6 * 7 = 42</think><answer>42</answer>"
        )
        == "42"
    )


def test_exp06_parallel_test_time_search(tmp_path: Path) -> None:
    out = tmp_path / "exp06.json"
    run = exp06_parallel_test_time_search.run_experiment(problems=80, seed=7, out=str(out))
    _assert_valid_telemetry(out)
    assert run.summary["prm_at_max"] >= run.summary["orm_at_max"]
    assert run.summary["parallel_revise_at_max"] >= run.summary["pass_at_1"]
