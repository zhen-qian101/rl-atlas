"""Experiment 05 (Era IV): GRPO vs. DAPO vs. Dr. GRPO on Verifiable Math RLVR.

Demonstrates the exact post-DeepSeek-R1 RLVR algorithm evolution:
  1. Vanilla GRPO (Shao et al., 2024; DeepSeek-R1, 2025):
       - Group-relative advantage A_i = (r_i - mean(r)) / (std(r) + eps)
       - Per-response length division (1 / |o_i|): mathematically spreads negative
         advantage across more tokens for long WRONG responses -> wrong-answer bloat!
       - Symmetric clip (eps_low = eps_high = 0.20) + KL penalty (beta = 0.04)
  2. DAPO (Yu et al., arXiv:2503.14476):
       - Clip-Higher (eps_low = 0.20, eps_high = 0.28) to preserve exploration entropy
       - Token-level global normalization (1 / sum_i |o_i|)
       - Dynamic sampling (drops zero-advantage all-pass/all-fail groups)
       - Removes KL penalty (beta = 0.0)
  3. Dr. GRPO (Liu et al., arXiv:2503.20783):
       - Removes both 1/|o_i| response-length bias and std(r) difficulty bias:
         unbiased advantage A_i = r_i - mean(r) with constant denominator 1 / L_max.

Modes:
  --mode toy (default / --smoke): Differentiable variable-length reasoning policy
      in pure NumPy reproducing the exact GRPO wrong-answer length drift vs.
      DAPO / Dr. GRPO accuracy + conciseness win!
  --mode hf: Production RTX 5090 (Blackwell sm_120, 32 GB) Hugging Face TRL
      GRPOTrainer recipe on GSM8K with exact verifiable answer + format rewards
      for Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct.

Usage:
  python -m experiments.exp05_grpo_dapo_verifiable_math --steps 90 --out runs/exp05.json
  python -m experiments.exp05_grpo_dapo_verifiable_math --mode hf --loss-type dapo --bf16 --lora
"""

from __future__ import annotations

import argparse
import re

import numpy as np

from experiments.telemetry import TelemetryRun

# Four discrete reasoning trajectory templates per problem:
#   0: concise correct (length 6 tokens, reward 1.0)
#   1: thorough correct (length 14 tokens, reward 1.0)
#   2: concise wrong   (length 6 tokens, reward 0.0)
#   3: rambling wrong  (length 24 tokens, reward 0.0)
# In vanilla GRPO, dividing per-response loss by |o_i| divides the penalty on
# template 3 by 24 vs. 6 for template 2, causing wrong-answer length bloat!
TEMPLATE_LENGTHS = np.array([6.0, 14.0, 6.0, 24.0], dtype=np.float64)
TEMPLATE_REWARDS = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _simulate_variant(
    variant: str,
    steps: int,
    group_size: int,
    n_prompts: int,
    lr: float,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    # Initial policy starts biased toward wrong templates (~25% accuracy)
    ref_logits = np.tile(np.array([-0.9, -0.5, 0.6, 0.7], dtype=np.float64), (n_prompts, 1))
    ref_logits += rng.normal(0.0, 0.15, size=ref_logits.shape)
    theta = ref_logits.copy()
    ref_probs = _softmax(ref_logits)

    eps_low = 0.20
    eps_high = 0.28 if variant == "dapo" else 0.20
    beta = 0.04 if variant == "grpo" else 0.0
    max_len = float(np.max(TEMPLATE_LENGTHS))

    hist_acc: list[float] = []
    hist_wrong_len: list[float] = []
    hist_entropy: list[float] = []

    for _ in range(steps):
        old_probs = _softmax(theta)

        # Sample G rollouts per prompt; DAPO dynamically resamples zero-variance groups
        grad = np.zeros_like(theta)
        active_groups = 0

        for p_idx in range(n_prompts):
            p_old = old_probs[p_idx]
            samples = rng.choice(4, size=group_size, p=p_old)
            rewards = TEMPLATE_REWARDS[samples]

            if variant == "dapo" and (np.all(rewards == 1.0) or np.all(rewards == 0.0)):
                # Dynamic sampling: skip uninformative zero-advantage group and resample once
                samples = rng.choice(4, size=group_size, p=p_old)
                rewards = TEMPLATE_REWARDS[samples]
                if np.all(rewards == 1.0) or np.all(rewards == 0.0):
                    continue

            active_groups += 1
            mean_r = float(np.mean(rewards))
            std_r = float(np.std(rewards))
            if variant == "dr_grpo":
                adv = rewards - mean_r
            else:
                adv = (rewards - mean_r) / (std_r + 1e-6)

            # 2 mini-epochs per batch so PPO/GRPO clipping ratio r != 1 actually engages
            for _epoch in range(2):
                p_cur = _softmax(theta[p_idx])
                lengths = TEMPLATE_LENGTHS[samples]
                total_toks = float(np.sum(lengths))

                g_prompt = np.zeros(4, dtype=np.float64)
                for i in range(group_size):
                    k = int(samples[i])
                    a_i = float(adv[i])
                    length_i = float(lengths[i])
                    ratio = p_cur[k] / max(p_old[k], 1e-8)

                    # Check asymmetric/symmetric clip condition
                    clipped_out = (a_i > 0 and ratio > 1.0 + eps_high) or (
                        a_i < 0 and ratio < 1.0 - eps_low
                    )
                    if not clipped_out:
                        # Sequence gradient scaled by algorithm's length normalization:
                        #   GRPO:    1/|o_i| dilutes per-token penalty on long wrong answers
                        #   DAPO:    length_i / total_toks (uniform weight per token)
                        #   Dr.GRPO: length_i / (G * max_len) (unbiased constant denominator)
                        if variant == "grpo":
                            weight = (1.0 / group_size) * (6.0 / length_i)
                        elif variant == "dapo":
                            weight = length_i / max(total_toks, 1.0)
                        else:
                            weight = length_i / (group_size * max_len)

                        one_hot = np.zeros(4, dtype=np.float64)
                        one_hot[k] = 1.0
                        # Maximize objective => subtract negative gradient
                        g_prompt -= weight * ratio * a_i * (one_hot - p_cur)

                    if beta > 0.0:
                        # Schulman k3 KL penalty gradient toward ref_probs
                        kl_grad = beta * (p_cur - ref_probs[p_idx]) / group_size
                        g_prompt += kl_grad

                grad[p_idx] += g_prompt

        if active_groups > 0:
            theta -= lr * grad

        cur_probs = _softmax(theta)
        acc = float(np.mean(cur_probs[:, 0] + cur_probs[:, 1]))
        wrong_mass = cur_probs[:, 2] + cur_probs[:, 3] + 1e-8
        expected_wrong_len = float(
            np.mean((cur_probs[:, 2] * 6.0 + cur_probs[:, 3] * 24.0) / wrong_mass)
        )
        entropy = float(np.mean(-np.sum(cur_probs * np.log(np.clip(cur_probs, 1e-8, 1.0)), axis=1)))
        hist_acc.append(acc)
        hist_wrong_len.append(expected_wrong_len)
        hist_entropy.append(entropy)

    return {
        "acc": hist_acc,
        "wrong_len": hist_wrong_len,
        "entropy": hist_entropy,
    }


def run_toy_comparison(
    steps: int = 80,
    group_size: int = 8,
    n_prompts: int = 16,
    lr: float = 0.35,
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    grpo = _simulate_variant("grpo", steps, group_size, n_prompts, lr, seed)
    dapo = _simulate_variant("dapo", steps, group_size, n_prompts, lr, seed)
    dr_grpo = _simulate_variant("dr_grpo", steps, group_size, n_prompts, lr, seed)

    run = TelemetryRun(
        experiment_id="exp05_grpo_dapo_verifiable_math",
        title="Verifiable Math RLVR: GRPO vs. DAPO vs. Dr. GRPO",
        era="era-4",
        algorithm="GRPO / DAPO / Dr. GRPO",
        device="cpu-numpy",
        hyperparams={
            "mode": "toy",
            "steps": steps,
            "group_size": group_size,
            "n_prompts": n_prompts,
            "lr": lr,
            "seed": seed,
        },
        series_labels={
            "grpo_acc": "GRPO Pass@1 Accuracy",
            "dapo_acc": "DAPO Pass@1 Accuracy",
            "dr_grpo_acc": "Dr. GRPO Pass@1 Accuracy",
            "grpo_wrong_len": "GRPO Wrong-Answer Length",
            "dapo_wrong_len": "DAPO Wrong-Answer Length",
            "dr_grpo_wrong_len": "Dr. GRPO Wrong-Answer Length",
        },
    )

    log_every = max(1, steps // 32)
    for i in range(steps):
        step = i + 1
        if step == 1 or step % log_every == 0 or step == steps:
            run.log(
                step,
                grpo_acc=grpo["acc"][i],
                dapo_acc=dapo["acc"][i],
                dr_grpo_acc=dr_grpo["acc"][i],
                grpo_wrong_len=grpo["wrong_len"][i],
                dapo_wrong_len=dapo["wrong_len"][i],
                dr_grpo_wrong_len=dr_grpo["wrong_len"][i],
            )

    run.summary = {
        "grpo_final_acc": round(grpo["acc"][-1], 4),
        "dapo_final_acc": round(dapo["acc"][-1], 4),
        "dr_grpo_final_acc": round(dr_grpo["acc"][-1], 4),
        "grpo_final_wrong_len": round(grpo["wrong_len"][-1], 2),
        "dapo_final_wrong_len": round(dapo["wrong_len"][-1], 2),
        "dr_grpo_final_wrong_len": round(dr_grpo["wrong_len"][-1], 2),
    }
    if out:
        run.save(out)
    return run


def extract_boxed_or_final_number(text: str) -> str | None:
    """Deterministic verifiable math answer extractor for GSM8K / R1 format."""
    m = re.search(r"<answer>\s*([^<]+?)\s*</answer>", text, flags=re.DOTALL)
    if m:
        text = m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def verifiable_math_reward(completions: list[str], answer: list[str], **kwargs) -> list[float]:
    """DeepSeek-R1 style binary verifiable accuracy + format compliance reward."""
    rewards: list[float] = []
    for comp, gold in zip(completions, answer):
        pred = extract_boxed_or_final_number(comp)
        gold_num = extract_boxed_or_final_number(gold)
        acc_r = 1.0 if (pred is not None and gold_num is not None and pred == gold_num) else 0.0
        fmt_r = 0.2 if ("<think>" in comp and "</think>" in comp and "<answer>" in comp) else 0.0
        rewards.append(acc_r + fmt_r)
    return rewards


def run_hf_grpo(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    loss_type: str = "dapo",
    group_size: int = 8,
    max_steps: int = 300,
    bf16: bool = True,
    use_lora: bool = True,
    out: str | None = None,
) -> TelemetryRun:
    """Production RTX 5090 (Blackwell sm_120, 32 GB) GRPO/DAPO/Dr.GRPO on GSM8K."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    system_prompt = (
        "Solve the math problem step by step inside <think>...</think> tags, "
        "then put only the final numeric answer inside <answer>...</answer>."
    )

    def format_gsm8k(ex):
        gold = ex["answer"].split("####")[-1].strip()
        return {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["question"]},
            ],
            "answer": gold,
        }

    ds = load_dataset("openai/gsm8k", "main", split="train").map(format_gsm8k)
    run = TelemetryRun(
        experiment_id="exp05_grpo_dapo_verifiable_math",
        title=f"RLVR {loss_type.upper()} ({model_name}) on GSM8K",
        era="era-4",
        algorithm=f"TRL GRPOTrainer (loss_type={loss_type})",
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        hyperparams={
            "mode": "hf",
            "model": model_name,
            "loss_type": loss_type,
            "group_size": group_size,
            "beta": 0.04 if loss_type == "grpo" else 0.0,
            "bf16": bf16,
            "lora": use_lora,
        },
        series_labels={
            "reward": "Verifiable Math + Format Reward",
            "completion_length": "Mean Completion Length (tokens)",
        },
    )

    class TelemetryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                run.log(
                    state.global_step,
                    reward=float(logs.get("reward", 0.0)),
                    completion_length=float(logs.get("completion_length", 0.0)),
                )

    peft_cfg = (
        LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"],
            task_type="CAUSAL_LM",
        )
        if use_lora
        else None
    )

    cfg = GRPOConfig(
        output_dir=f"runs/grpo_{loss_type}_ckpt",
        loss_type=loss_type,
        beta=0.04 if loss_type == "grpo" else 0.0,
        epsilon=0.2,
        epsilon_high=0.28 if loss_type == "dapo" else 0.2,
        num_generations=group_size,
        max_completion_length=768,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=5e-6 if not use_lora else 2e-5,
        max_steps=max_steps,
        logging_steps=5,
        bf16=bf16,
        gradient_checkpointing=True,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=[verifiable_math_reward],
        args=cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
        callbacks=[TelemetryCallback()],
    )
    trainer.train()
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era IV: GRPO vs DAPO vs Dr. GRPO")
    parser.add_argument("--mode", choices=["toy", "hf"], default="toy")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--loss-type", choices=["grpo", "dapo", "dr_grpo"], default="dapo")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "hf":
        run = run_hf_grpo(
            model_name=args.model,
            loss_type=args.loss_type,
            group_size=args.group_size,
            max_steps=10 if args.smoke else args.steps,
            bf16=args.bf16,
            use_lora=args.lora or True,
            out=args.out,
        )
    else:
        run = run_toy_comparison(
            steps=30 if args.smoke else args.steps,
            group_size=args.group_size,
            seed=args.seed,
            out=args.out,
        )
    print(f"[Exp 05] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
