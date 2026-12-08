"""Experiment 01 (Era I): Tabular Q-Learning vs. SARSA on Cliff Walking.

Demonstrates the foundational Bellman optimality backup vs. on-policy TD(0):
  Q-Learning (off-policy): learns the optimal cliff-hugging path but suffers
  exploratory cliff falls during epsilon-greedy training.
  SARSA (on-policy): accounts for exploration risk and learns the safer upper route.

Usage:
  python -m experiments.exp01_gridworld_qlearning --episodes 500 --out runs/exp01.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from experiments.telemetry import TelemetryRun


@dataclass
class CliffWalkingEnv:
    rows: int = 4
    cols: int = 12

    def reset(self) -> int:
        self.r, self.c = self.rows - 1, 0
        return self._state()

    def _state(self) -> int:
        return self.r * self.cols + self.c

    def step(self, action: int) -> tuple[int, float, bool, bool]:
        # 0: up, 1: right, 2: down, 3: left
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][action]
        nr = int(np.clip(self.r + dr, 0, self.rows - 1))
        nc = int(np.clip(self.c + dc, 0, self.cols - 1))
        self.r, self.c = nr, nc

        # Bottom row columns 1..cols-2 are the cliff
        if self.r == self.rows - 1 and 1 <= self.c <= self.cols - 2:
            self.r, self.c = self.rows - 1, 0
            return self._state(), -100.0, False, True

        done = self.r == self.rows - 1 and self.c == self.cols - 1
        return self._state(), -1.0, done, False


def choose_action(q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(0, len(q_row)))
    max_val = np.max(q_row)
    best = np.flatnonzero(np.isclose(q_row, max_val))
    return int(rng.choice(best))


def run_experiment(
    episodes: int = 500,
    alpha: float = 0.25,
    gamma: float = 0.99,
    eps_start: float = 0.15,
    eps_end: float = 0.02,
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    rng_q = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed + 1)
    env_q = CliffWalkingEnv()
    env_s = CliffWalkingEnv()
    n_states = env_q.rows * env_q.cols

    q_off = np.zeros((n_states, 4), dtype=np.float64)
    q_on = np.zeros((n_states, 4), dtype=np.float64)

    run = TelemetryRun(
        experiment_id="exp01_gridworld_qlearning",
        title="Cliff Walking: Off-Policy Q-Learning vs. On-Policy SARSA",
        era="era-1",
        algorithm="Tabular Q-Learning & SARSA",
        device="cpu-numpy",
        hyperparams={
            "episodes": episodes,
            "alpha": alpha,
            "gamma": gamma,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "seed": seed,
        },
        series_labels={
            "qlearning_return": "Q-Learning Return (rolling 25)",
            "sarsa_return": "SARSA Return (rolling 25)",
            "qlearning_eval": "Q-Learning Greedy Eval",
            "sarsa_eval": "SARSA Greedy Eval",
        },
    )

    ret_q_hist: list[float] = []
    ret_s_hist: list[float] = []
    falls_q, falls_s = 0, 0
    log_every = max(1, episodes // 40)

    def greedy_eval(q_table: np.ndarray) -> float:
        e = CliffWalkingEnv()
        s = e.reset()
        total = 0.0
        for _ in range(100):
            a = int(np.argmax(q_table[s]))
            s, r, done, _ = e.step(a)
            total += r
            if done:
                break
        return total

    for ep in range(1, episodes + 1):
        eps = eps_start + (eps_end - eps_start) * (ep / episodes)

        # Off-policy Q-Learning episode
        s = env_q.reset()
        total_q = 0.0
        for _ in range(200):
            a = choose_action(q_off[s], eps, rng_q)
            s_next, r, done, fell = env_q.step(a)
            falls_q += int(fell)
            td_target = r if done else r + gamma * float(np.max(q_off[s_next]))
            q_off[s, a] += alpha * (td_target - q_off[s, a])
            s = s_next
            total_q += r
            if done:
                break
        ret_q_hist.append(total_q)

        # On-policy SARSA episode
        s = env_s.reset()
        a = choose_action(q_on[s], eps, rng_s)
        total_s = 0.0
        for _ in range(200):
            s_next, r, done, fell = env_s.step(a)
            falls_s += int(fell)
            a_next = choose_action(q_on[s_next], eps, rng_s)
            td_target = r if done else r + gamma * float(q_on[s_next, a_next])
            q_on[s, a] += alpha * (td_target - q_on[s, a])
            s, a = s_next, a_next
            total_s += r
            if done:
                break
        ret_s_hist.append(total_s)

        if ep % log_every == 0 or ep == episodes:
            run.log(
                ep,
                qlearning_return=float(np.mean(ret_q_hist[-25:])),
                sarsa_return=float(np.mean(ret_s_hist[-25:])),
                qlearning_eval=greedy_eval(q_off),
                sarsa_eval=greedy_eval(q_on),
            )

    run.summary = {
        "final_qlearning_greedy": greedy_eval(q_off),
        "final_sarsa_greedy": greedy_eval(q_on),
        "qlearning_cliff_falls": falls_q,
        "sarsa_cliff_falls": falls_s,
        "optimal_path_return": -13.0,
    }
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era I: Q-Learning vs SARSA on Cliff Walking")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    episodes = 160 if args.smoke else args.episodes
    run = run_experiment(episodes=episodes, seed=args.seed, out=args.out)
    print(f"[Exp 01] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
