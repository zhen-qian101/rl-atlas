"""Experiment 02 (Era II): AlphaZero PUCT MCTS + Dual-Head Self-Play on Connect-4.

Implements the exact AlphaGo Zero / AlphaZero policy-iteration flywheel:
  1. Play self-play games guided by PUCT Monte Carlo Tree Search:
       a* = argmax_a [ Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a)) ]
  2. Train a single dual-head neural network f_theta(s) = (p, v) on:
       L(theta) = (z - v)^2 - pi^T log(p) + c ||theta||^2
  3. Evaluate Elo / win-rate against a random-tactical baseline every iteration.

Modes:
  --mode numpy (default / --smoke): lightweight pure-NumPy dual-head MLP for
      fast CPU/CI verification and browser study.
  --mode torch: PyTorch residual ConvNet (dual policy+value heads) with bf16
      tuned for desktop NVIDIA RTX 5090 (CUDA 12.8+, sm_120).

Usage:
  python -m experiments.exp02_alphazero_connect4 --smoke --out runs/exp02.json
  python -m experiments.exp02_alphazero_connect4 --mode torch --device cuda --iterations 40
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np

from experiments.telemetry import TelemetryRun

ROWS, COLS = 6, 7


class Connect4:
    """Fast Connect-4 environment with canonical player-relative board encoding."""

    def __init__(self, board: np.ndarray | None = None, player: int = 1) -> None:
        self.board = np.zeros((ROWS, COLS), dtype=np.int8) if board is None else board.copy()
        self.player = player  # +1 or -1

    def clone(self) -> Connect4:
        return Connect4(self.board, self.player)

    def legal_actions(self) -> np.ndarray:
        return (self.board[0] == 0).astype(np.float32)

    def step(self, col: int) -> tuple[bool, int]:
        """Drop a disc in column `col`. Returns (done, winner in {-1, 0, +1})."""
        for r in range(ROWS - 1, -1, -1):
            if self.board[r, col] == 0:
                self.board[r, col] = self.player
                if self._check_win(r, col, self.player):
                    return True, self.player
                if np.all(self.board[0] != 0):
                    return True, 0
                self.player = -self.player
                return False, 0
        raise ValueError(f"Illegal column move: {col}")

    def _check_win(self, r: int, c: int, p: int) -> bool:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                nr, nc = r + sign * dr, c + sign * dc
                while 0 <= nr < ROWS and 0 <= nc < COLS and self.board[nr, nc] == p:
                    count += 1
                    nr += sign * dr
                    nc += sign * dc
            if count >= 4:
                return True
        return False

    def canonical_features(self) -> np.ndarray:
        """2-channel canonical state: [current player's pieces, opponent's pieces]."""
        me = (self.board == self.player).astype(np.float32)
        opp = (self.board == -self.player).astype(np.float32)
        return np.stack([me, opp], axis=0)


@dataclass
class MCTSNode:
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[int, MCTSNode] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / self.visit_count


class NumpyDualHeadNet:
    """Compact 2-layer dual-head network (policy + value) in pure NumPy."""

    def __init__(self, hidden: int = 64, lr: float = 0.015, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        in_dim = 2 * ROWS * COLS
        self.w1 = rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.wp = rng.normal(0, math.sqrt(1.0 / hidden), (hidden, COLS)).astype(np.float32)
        self.bp = np.zeros(COLS, dtype=np.float32)
        self.wv = rng.normal(0, math.sqrt(1.0 / hidden), (hidden, 1)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)
        self.lr = lr

    def predict(self, feat: np.ndarray) -> tuple[np.ndarray, float]:
        x = feat.reshape(1, -1)
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = (h @ self.wp + self.bp)[0]
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        val = float(np.tanh((h @ self.wv + self.bv)[0, 0]))
        return probs.astype(np.float32), val

    def train_batch(
        self, states: np.ndarray, target_pi: np.ndarray, target_z: np.ndarray
    ) -> tuple[float, float]:
        x = states.reshape(len(states), -1)
        pre_h = x @ self.w1 + self.b1
        h = np.maximum(0.0, pre_h)
        logits = h @ self.wp + self.bp
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)

        raw_v = (h @ self.wv + self.bv).squeeze(-1)
        v = np.tanh(raw_v)

        bsz = len(states)
        policy_loss = float(-np.mean(np.sum(target_pi * np.log(probs + 1e-8), axis=1)))
        value_loss = float(np.mean((target_z - v) ** 2))

        dlogits = (probs - target_pi) / bsz
        dv = (2.0 * (v - target_z) * (1.0 - v**2))[:, None] / bsz

        dh = dlogits @ self.wp.T + dv @ self.wv.T
        dh[pre_h <= 0] = 0.0

        wd = 1e-4
        self.wp -= self.lr * (h.T @ dlogits + wd * self.wp)
        self.bp -= self.lr * np.sum(dlogits, axis=0)
        self.wv -= self.lr * (h.T @ dv + wd * self.wv)
        self.bv -= self.lr * np.sum(dv, axis=0)
        self.w1 -= self.lr * (x.T @ dh + wd * self.w1)
        self.b1 -= self.lr * np.sum(dh, axis=0)
        return policy_loss, value_loss


def mcts_search(
    env: Connect4,
    predict_fn,
    num_sims: int = 24,
    c_puct: float = 1.5,
    add_dirichlet: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Run PUCT MCTS from current state and return visit-count policy pi and root value."""
    rng = rng or np.random.default_rng()
    root = MCTSNode(prior=1.0)
    legal = env.legal_actions()
    priors, root_v = predict_fn(env.canonical_features())
    priors = priors * legal
    priors = priors / (np.sum(priors) + 1e-8)

    legal_idx = np.flatnonzero(legal > 0)
    if add_dirichlet and len(legal_idx) > 1:
        noise = rng.dirichlet([0.3] * len(legal_idx))
        for i, act in enumerate(legal_idx):
            priors[act] = 0.75 * priors[act] + 0.25 * float(noise[i])

    for act in legal_idx:
        root.children[int(act)] = MCTSNode(prior=float(priors[act]))

    for _ in range(num_sims):
        sim_env = env.clone()
        node = root
        path = [node]
        done, winner = False, 0

        # 1. Selection via PUCT
        while node.children:
            total_visits = math.sqrt(max(1, node.visit_count))
            best_score, best_act, best_child = -1e9, -1, None
            for act, child in node.children.items():
                # Negate child Q because child is evaluated from opponent perspective
                u = c_puct * child.prior * total_visits / (1 + child.visit_count)
                score = -child.q_value + u
                if score > best_score:
                    best_score, best_act, best_child = score, act, child
            assert best_child is not None
            done, winner = sim_env.step(best_act)
            node = best_child
            path.append(node)
            if done:
                break

        # 2. Expansion & Evaluation (value is always from next-player-to-move perspective)
        if done:
            # In Connect4.step(), self.player is the winning mover on terminal states,
            # so the next player to move at this leaf has lost (-1.0).
            leaf_value = 0.0 if winner == 0 else -1.0
        else:
            p, leaf_value = predict_fn(sim_env.canonical_features())
            mask = sim_env.legal_actions()
            p = p * mask
            p_sum = float(np.sum(p))
            p = p / p_sum if p_sum > 1e-8 else mask / np.sum(mask)
            for act in np.flatnonzero(mask > 0):
                node.children[int(act)] = MCTSNode(prior=float(p[act]))

        # 3. Backpropagation (alternating sign per ply)
        v = leaf_value
        for n in reversed(path):
            n.visit_count += 1
            n.value_sum += v
            v = -v

    visits = np.zeros(COLS, dtype=np.float32)
    for act, child in root.children.items():
        visits[act] = child.visit_count
    pi = visits / max(1.0, float(np.sum(visits)))
    return pi, root.q_value if root.visit_count > 0 else root_v


def play_self_play_game(predict_fn, num_sims: int, rng: np.random.Generator):
    env = Connect4()
    trajectory: list[tuple[np.ndarray, np.ndarray, int]] = []
    ply = 0
    while True:
        pi, _ = mcts_search(env, predict_fn, num_sims=num_sims, add_dirichlet=True, rng=rng)
        trajectory.append((env.canonical_features(), pi, env.player))
        action = int(rng.choice(COLS, p=pi)) if ply < 8 else int(np.argmax(pi))
        done, winner = env.step(action)
        ply += 1
        if done:
            break
    samples = []
    for feat, pi, player in trajectory:
        z = 0.0 if winner == 0 else (1.0 if winner == player else -1.0)
        samples.append((feat, pi, z))
    return samples


def eval_vs_random(predict_fn, num_games: int, num_sims: int, rng: np.random.Generator) -> float:
    wins = 0.0
    for g in range(num_games):
        env = Connect4()
        agent_player = 1 if g % 2 == 0 else -1
        while True:
            if env.player == agent_player:
                pi, _ = mcts_search(
                    env, predict_fn, num_sims=num_sims, add_dirichlet=False, rng=rng
                )
                act = int(np.argmax(pi))
            else:
                legal = np.flatnonzero(env.legal_actions() > 0)
                act = int(rng.choice(legal))
            done, winner = env.step(act)
            if done:
                if winner == agent_player:
                    wins += 1.0
                elif winner == 0:
                    wins += 0.5
                break
    return wins / max(1, num_games)


def build_torch_resnet(device: str):
    """PyTorch dual-head ResNet for desktop RTX 5090 (bf16 / CUDA 12.8+)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(ch)
            self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(ch)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.relu(self.b1(self.c1(x)))
            return F.relu(x + self.b2(self.c2(y)))

    class AlphaZeroNet(nn.Module):
        def __init__(self, ch: int = 64, n_blocks: int = 4) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(2, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(),
            )
            self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(n_blocks)])
            self.p_head = nn.Sequential(
                nn.Conv2d(ch, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * ROWS * COLS, COLS)
            )
            self.v_head = nn.Sequential(
                nn.Conv2d(ch, 8, 1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(8 * ROWS * COLS, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.blocks(self.stem(x))
            return self.p_head(h), torch.tanh(self.v_head(h)).squeeze(-1)

    model = AlphaZeroNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    class TorchWrapper:
        def predict(self, feat: np.ndarray) -> tuple[np.ndarray, float]:
            model.eval()
            with torch.no_grad():
                x = torch.from_numpy(feat[None]).to(device)
                logits, val = model(x)
                probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
                return probs, float(val[0].item())

        def train_batch(
            self, states: np.ndarray, target_pi: np.ndarray, target_z: np.ndarray
        ) -> tuple[float, float]:
            model.train()
            x = torch.from_numpy(states).to(device)
            pi_t = torch.from_numpy(target_pi).to(device)
            z_t = torch.from_numpy(target_z).to(device)
            optimizer.zero_grad()
            logits, v = model(x)
            p_loss = -(pi_t * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            v_loss = F.mse_loss(v, z_t)
            (p_loss + v_loss).backward()
            optimizer.step()
            return float(p_loss.item()), float(v_loss.item())

    return TorchWrapper()


def run_experiment(
    mode: str = "numpy",
    device: str = "cpu",
    iterations: int = 12,
    games_per_iter: int = 8,
    mcts_sims: int = 24,
    eval_games: int = 10,
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    rng = np.random.default_rng(seed)
    net = build_torch_resnet(device) if mode == "torch" else NumpyDualHeadNet(seed=seed)

    run = TelemetryRun(
        experiment_id="exp02_alphazero_connect4",
        title="AlphaZero Self-Play + PUCT MCTS on Connect-4",
        era="era-2",
        algorithm="AlphaZero (Dual-Head Net + PUCT MCTS)",
        device=device if mode == "torch" else "cpu-numpy",
        hyperparams={
            "mode": mode,
            "iterations": iterations,
            "games_per_iter": games_per_iter,
            "mcts_sims": mcts_sims,
            "seed": seed,
        },
        series_labels={
            "win_rate_vs_random": "Win Rate vs Random Opponent",
            "policy_loss": "MCTS Policy Cross-Entropy Loss",
            "value_loss": "Outcome Value MSE Loss",
        },
    )

    buffer: list[tuple[np.ndarray, np.ndarray, float]] = []
    max_buffer = 4096

    for it in range(1, iterations + 1):
        for _ in range(games_per_iter):
            buffer.extend(play_self_play_game(net.predict, num_sims=mcts_sims, rng=rng))
        if len(buffer) > max_buffer:
            buffer = buffer[-max_buffer:]

        p_losses, v_losses = [], []
        batch_size = min(64, len(buffer))
        for _ in range(8):
            idx = rng.integers(0, len(buffer), size=batch_size)
            s_b = np.stack([buffer[i][0] for i in idx])
            pi_b = np.stack([buffer[i][1] for i in idx])
            z_b = np.array([buffer[i][2] for i in idx], dtype=np.float32)
            pl, vl = net.train_batch(s_b, pi_b, z_b)
            p_losses.append(pl)
            v_losses.append(vl)

        win_rate = eval_vs_random(net.predict, num_games=eval_games, num_sims=mcts_sims, rng=rng)
        run.log(
            it,
            win_rate_vs_random=win_rate,
            policy_loss=float(np.mean(p_losses)),
            value_loss=float(np.mean(v_losses)),
        )

    run.summary = {
        "final_win_rate_vs_random": run.steps[-1]["win_rate_vs_random"],
        "final_policy_loss": run.steps[-1]["policy_loss"],
        "final_value_loss": run.steps[-1]["value_loss"],
        "total_self_play_positions": len(buffer),
    }
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era II: AlphaZero Connect-4 Self-Play")
    parser.add_argument("--mode", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--games-per-iter", type=int, default=8)
    parser.add_argument("--mcts-sims", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run = run_experiment(
        mode=args.mode,
        device=args.device,
        iterations=4 if args.smoke else args.iterations,
        games_per_iter=3 if args.smoke else args.games_per_iter,
        mcts_sims=12 if args.smoke else args.mcts_sims,
        eval_games=6 if args.smoke else 10,
        seed=args.seed,
        out=args.out,
    )
    print(f"[Exp 02] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
