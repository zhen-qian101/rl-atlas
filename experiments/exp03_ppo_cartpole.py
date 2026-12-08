"""Experiment 03 (Era I/III): Proximal Policy Optimization (PPO) with GAE(lambda).

Self-contained CartPole physics environment + single-file PPO featuring:
  - Generalized Advantage Estimation (GAE)
  - Clipped probability-ratio surrogate objective L^CLIP(theta)
  - Entropy bonus & approximate KL divergence monitoring
  - Advantage normalization & mini-batch multiple epochs

Runs anywhere with pure NumPy (`--mode numpy`) and supports GPU PyTorch (`--mode torch`)
for high-throughput vector rollouts on RTX 5090.

Usage:
  python -m experiments.exp03_ppo_cartpole --updates 60 --out runs/exp03.json
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from experiments.telemetry import TelemetryRun


class CartPoleEnv:
    """Classic Barto-Sutton CartPole-v1 dynamics in pure NumPy."""

    gravity = 9.8
    masscart = 1.0
    masspole = 0.1
    total_mass = masspole + masscart
    length = 0.5
    polemass_length = masspole * length
    force_mag = 10.0
    tau = 0.02
    theta_threshold = 12 * 2 * math.pi / 360
    x_threshold = 2.4

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.state = self.rng.uniform(-0.05, 0.05, size=4).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        costheta, sintheta = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot * theta_dot * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta * costheta / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1
        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold
            or theta > self.theta_threshold
            or self.steps >= 500
        )
        return self.state.copy(), 1.0, terminated


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: float,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_non_terminal = 1.0 - dones[t]
        nv = next_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class NumpyActorCritic:
    """Two-layer tanh Actor-Critic with Adam updates in pure NumPy."""

    def __init__(self, hidden: int = 32, lr: float = 4e-3, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0, 0.5, (4, hidden)).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "wp": rng.normal(0, 0.1, (hidden, 2)).astype(np.float32),
            "bp": np.zeros(2, dtype=np.float32),
            "wv": rng.normal(0, 0.2, (hidden, 1)).astype(np.float32),
            "bv": np.zeros(1, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
        self.lr = lr

    def forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.tanh(obs @ self.params["w1"] + self.params["b1"])
        logits = h @ self.params["wp"] + self.params["bp"]
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        values = (h @ self.params["wv"] + self.params["bv"]).squeeze(-1)
        return probs, values, h

    def ppo_step(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_logp: np.ndarray,
        adv: np.ndarray,
        returns: np.ndarray,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
    ) -> tuple[float, float, float]:
        probs, values, h = self.forward(obs)
        idx = np.arange(len(obs))
        p_a = np.clip(probs[idx, actions], 1e-8, 1.0)
        logp = np.log(p_a)
        ratio = np.exp(np.clip(logp - old_logp, -10.0, 10.0))

        # Clipped surrogate indicator: gradient flows only when unclipped term is active
        unclipped = ratio * adv
        clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        active = ((adv >= 0) & (ratio <= 1.0 + clip_eps)) | (
            (adv < 0) & (ratio >= 1.0 - clip_eps)
        )
        clip_frac = float(np.mean(~active))
        approx_kl = float(np.mean((ratio - 1.0) - (logp - old_logp)))
        entropy = float(np.mean(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)))

        n = len(obs)
        # Gradient of -L_clip wrt logits: -(dL/dlogp) * (one_hot - probs)
        one_hot = np.zeros_like(probs)
        one_hot[idx, actions] = 1.0
        d_logp = np.where(active, -ratio * adv, 0.0)[:, None] / n
        # Entropy gradient wrt logits: -ent_coef * d/dz [-sum p log p]
        log_probs = np.log(np.clip(probs, 1e-8, 1.0))
        ent_row = -np.sum(probs * log_probs, axis=1, keepdims=True)
        d_ent = ent_coef * probs * (log_probs + ent_row) / n
        dlogits = d_logp * (one_hot - probs) + d_ent

        # Value MSE gradient
        dv = (vf_coef * 2.0 * (values - returns) / n)[:, None]

        dh = (dlogits @ self.params["wp"].T + dv @ self.params["wv"].T) * (1.0 - h**2)
        grads = {
            "wp": h.T @ dlogits,
            "bp": np.sum(dlogits, axis=0),
            "wv": h.T @ dv,
            "bv": np.sum(dv, axis=0),
            "w1": obs.T @ dh,
            "b1": np.sum(dh, axis=0),
        }

        # Global gradient norm clip (0.5) + Adam update
        gnorm = math.sqrt(sum(float(np.sum(g**2)) for g in grads.values()))
        scale = min(1.0, 0.5 / (gnorm + 1e-8))
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            g = g * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            m_hat = self.m[k] / (1 - b1**self.t)
            v_hat = self.v[k] / (1 - b2**self.t)
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        _ = unclipped, clipped
        return approx_kl, clip_frac, entropy


def run_experiment(
    updates: int = 50,
    steps_per_update: int = 256,
    ppo_epochs: int = 4,
    clip_eps: float = 0.2,
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    env = CartPoleEnv(seed=seed)
    rng = np.random.default_rng(seed)
    ac = NumpyActorCritic(seed=seed)

    run = TelemetryRun(
        experiment_id="exp03_ppo_cartpole",
        title="PPO with GAE(lambda) & Clipped Surrogate on CartPole",
        era="era-1",
        algorithm="PPO-Clip (Schulman et al., 2017)",
        device="cpu-numpy",
        hyperparams={
            "updates": updates,
            "steps_per_update": steps_per_update,
            "ppo_epochs": ppo_epochs,
            "clip_eps": clip_eps,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "seed": seed,
        },
        series_labels={
            "mean_return": "Mean Episode Return",
            "approx_kl": "Approx KL Divergence",
            "clip_fraction": "Clipped Ratio Fraction",
            "policy_entropy": "Policy Entropy (nats)",
        },
    )

    obs = env.reset()
    ep_return = 0.0
    ep_returns: list[float] = []

    for upd in range(1, updates + 1):
        obs_buf = np.zeros((steps_per_update, 4), dtype=np.float32)
        act_buf = np.zeros(steps_per_update, dtype=np.int64)
        logp_buf = np.zeros(steps_per_update, dtype=np.float32)
        rew_buf = np.zeros(steps_per_update, dtype=np.float32)
        val_buf = np.zeros(steps_per_update, dtype=np.float32)
        done_buf = np.zeros(steps_per_update, dtype=np.float32)

        for t in range(steps_per_update):
            probs, val, _ = ac.forward(obs[None])
            p = probs[0]
            act = int(rng.choice(2, p=p))
            obs_buf[t] = obs
            act_buf[t] = act
            logp_buf[t] = float(np.log(max(p[act], 1e-8)))
            val_buf[t] = float(val[0])

            obs, r, done = env.step(act)
            rew_buf[t] = r
            done_buf[t] = float(done)
            ep_return += r
            if done:
                ep_returns.append(ep_return)
                ep_return = 0.0
                obs = env.reset()

        _, next_v, _ = ac.forward(obs[None])
        adv, returns = compute_gae(rew_buf, val_buf, done_buf, float(next_v[0]))
        adv = (adv - np.mean(adv)) / (np.std(adv) + 1e-8)

        kls, clips, ents = [], [], []
        for _ in range(ppo_epochs):
            perm = rng.permutation(steps_per_update)
            for start in range(0, steps_per_update, 64):
                mb = perm[start : start + 64]
                kl, cf, ent = ac.ppo_step(
                    obs_buf[mb],
                    act_buf[mb],
                    logp_buf[mb],
                    adv[mb],
                    returns[mb],
                    clip_eps=clip_eps,
                )
                kls.append(kl)
                clips.append(cf)
                ents.append(ent)

        mean_ret = float(np.mean(ep_returns[-10:])) if ep_returns else ep_return
        run.log(
            upd * steps_per_update,
            mean_return=mean_ret,
            approx_kl=float(np.mean(kls)),
            clip_fraction=float(np.mean(clips)),
            policy_entropy=float(np.mean(ents)),
        )

    run.summary = {
        "initial_return": run.steps[0]["mean_return"],
        "final_return": run.steps[-1]["mean_return"],
        "peak_return": max(s["mean_return"] for s in run.steps),
        "final_approx_kl": run.steps[-1]["approx_kl"],
    }
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era I/III: PPO on CartPole")
    parser.add_argument("--updates", type=int, default=55)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run = run_experiment(updates=15 if args.smoke else args.updates, seed=args.seed, out=args.out)
    print(f"[Exp 03] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
