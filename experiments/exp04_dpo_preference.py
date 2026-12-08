"""Experiment 04 (Era III): Direct Preference Optimization (DPO).

Implements the exact Rafailov et al. (NeurIPS 2023, arXiv:2305.18290) objective:
  L_DPO(theta) = -E_{(x, y_w, y_l)} [ log sigmoid(
      beta * (log pi_theta(y_w|x) - log pi_ref(y_w|x))
    - beta * (log pi_theta(y_l|x) - log pi_ref(y_l|x))
  ) ]

Modes:
  --mode toy (default / --smoke): Differentiable conditional sequence model in
      pure NumPy trained on synthetic (helpful/concise vs. verbose/off-target)
      preference pairs; logs DPO loss, implicit reward margin, preference win
      accuracy, and KL divergence from pi_ref.
  --mode hf: Production RTX 5090 (Blackwell sm_120, 32 GB) recipe using
      Hugging Face TRL DPOTrainer + PEFT LoRA + bf16 on Qwen2.5-1.5B-Instruct.

Usage:
  python -m experiments.exp04_dpo_preference --steps 80 --out runs/exp04.json
  python -m experiments.exp04_dpo_preference --mode hf --model Qwen/Qwen2.5-1.5B-Instruct --bf16
"""

from __future__ import annotations

import argparse

import numpy as np

from experiments.telemetry import TelemetryRun


def _log_softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def run_toy_dpo(
    steps: int = 80,
    beta: float = 0.25,
    lr: float = 0.08,
    n_prompts: int = 24,
    n_responses: int = 12,
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    """Exact DPO optimization on a conditional discrete policy pi_theta(y|x)."""
    rng = np.random.default_rng(seed)

    # Hidden true utility score r*(x, y) generating preference pairs (y_w > y_l)
    true_utility = rng.normal(0.0, 1.4, size=(n_prompts, n_responses))
    ref_logits = rng.normal(0.0, 0.4, size=(n_prompts, n_responses))
    ref_logp = _log_softmax(ref_logits)
    theta = ref_logits.copy()

    # Sample static preference dataset D = {(x_k, y_w, y_l)} from Bradley-Terry(r*)
    pairs: list[tuple[int, int, int]] = []
    for x in range(n_prompts):
        for _ in range(8):
            y1, y2 = rng.choice(n_responses, size=2, replace=False)
            p_y1 = float(_sigmoid(np.array([true_utility[x, y1] - true_utility[x, y2]]))[0])
            if rng.random() < p_y1:
                pairs.append((x, int(y1), int(y2)))
            else:
                pairs.append((x, int(y2), int(y1)))

    x_idx = np.array([p[0] for p in pairs])
    yw_idx = np.array([p[1] for p in pairs])
    yl_idx = np.array([p[2] for p in pairs])

    run = TelemetryRun(
        experiment_id="exp04_dpo_preference",
        title="Direct Preference Optimization (DPO) Implicit Reward Alignment",
        era="era-3",
        algorithm="DPO (Rafailov et al., 2023)",
        device="cpu-numpy",
        hyperparams={
            "mode": "toy",
            "steps": steps,
            "beta": beta,
            "lr": lr,
            "n_prompts": n_prompts,
            "n_pairs": len(pairs),
            "seed": seed,
        },
        series_labels={
            "dpo_loss": "DPO Binary Cross-Entropy Loss",
            "reward_margin": "Implicit Reward Margin (r_w - r_l)",
            "preference_acc": "Preference Pair Accuracy",
            "kl_from_ref": "KL(pi_theta || pi_ref)",
        },
    )

    log_every = max(1, steps // 32)
    for step in range(1, steps + 1):
        logp = _log_softmax(theta)
        probs = np.exp(logp)

        # Implicit rewards r_hat(x, y) = beta * (log pi_theta(y|x) - log pi_ref(y|x))
        rw = beta * (logp[x_idx, yw_idx] - ref_logp[x_idx, yw_idx])
        rl = beta * (logp[x_idx, yl_idx] - ref_logp[x_idx, yl_idx])
        margin = rw - rl
        sig_neg_margin = _sigmoid(-margin)
        loss = float(-np.mean(np.log(np.clip(_sigmoid(margin), 1e-8, 1.0))))
        acc = float(np.mean(margin > 0.0))
        kl = float(np.mean(np.sum(probs * (logp - ref_logp), axis=-1)))

        # Analytic DPO gradient wrt per-prompt logits (normalized per prompt):
        grad = np.zeros_like(theta)
        pairs_per_prompt = len(pairs) / n_prompts
        weights = -(beta / pairs_per_prompt) * sig_neg_margin
        np.add.at(grad, (x_idx, yw_idx), weights)
        np.add.at(grad, (x_idx, yl_idx), -weights)
        theta -= lr * grad

        if step % log_every == 0 or step == steps or step == 1:
            run.log(
                step,
                dpo_loss=loss,
                reward_margin=float(np.mean(margin)),
                preference_acc=acc,
                kl_from_ref=kl,
            )

    # Measure expected true utility gain over pi_ref
    final_probs = np.exp(_log_softmax(theta))
    ref_probs = np.exp(ref_logp)
    run.summary = {
        "initial_pref_acc": run.steps[0]["preference_acc"],
        "final_pref_acc": run.steps[-1]["preference_acc"],
        "final_reward_margin": run.steps[-1]["reward_margin"],
        "final_kl_from_ref": run.steps[-1]["kl_from_ref"],
        "ref_expected_utility": round(float(np.mean(np.sum(ref_probs * true_utility, axis=-1))), 4),
        "dpo_expected_utility": round(
            float(np.mean(np.sum(final_probs * true_utility, axis=-1))), 4
        ),
    }
    if out:
        run.save(out)
    return run


def run_hf_dpo(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dataset_name: str = "trl-lib/ultrafeedback_binarized",
    max_steps: int = 200,
    beta: float = 0.1,
    bf16: bool = True,
    use_lora: bool = True,
    out: str | None = None,
) -> TelemetryRun:
    """RTX 5090 (Blackwell sm_120, 32 GB) DPO training via Hugging Face TRL + PEFT."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    dtype = torch.bfloat16 if bf16 and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto",
    )
    dataset = load_dataset(dataset_name, split="train[:2000]")

    run = TelemetryRun(
        experiment_id="exp04_dpo_preference",
        title=f"DPO ({model_name}) on {dataset_name}",
        era="era-3",
        algorithm="TRL DPOTrainer + LoRA",
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        hyperparams={
            "mode": "hf",
            "model": model_name,
            "dataset": dataset_name,
            "max_steps": max_steps,
            "beta": beta,
            "bf16": bf16,
            "lora": use_lora,
        },
        series_labels={
            "dpo_loss": "DPO Loss",
            "reward_margin": "Implicit Reward Margin",
            "preference_acc": "Reward Accuracy",
        },
    )

    class TelemetryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                run.log(
                    state.global_step,
                    dpo_loss=float(logs.get("loss", 0.0)),
                    reward_margin=float(logs.get("rewards/margins", 0.0)),
                    preference_acc=float(logs.get("rewards/accuracies", 0.0)),
                )

    peft_cfg = (
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"],
            task_type="CAUSAL_LM",
        )
        if use_lora
        else None
    )

    cfg = DPOConfig(
        output_dir="runs/dpo_ckpt",
        beta=beta,
        learning_rate=5e-6 if not use_lora else 5e-5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_steps=max_steps,
        logging_steps=10,
        bf16=bf16,
        gradient_checkpointing=True,
        report_to="none",
        max_length=1024,
        max_prompt_length=512,
    )
    trainer = DPOTrainer(
        model=model,
        args=cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
        callbacks=[TelemetryCallback()],
    )
    trainer.train()
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era III: Direct Preference Optimization")
    parser.add_argument("--mode", choices=["toy", "hf"], default="toy")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "hf":
        run = run_hf_dpo(
            model_name=args.model,
            max_steps=20 if args.smoke else args.steps,
            beta=args.beta,
            bf16=args.bf16,
            use_lora=args.lora or True,
            out=args.out,
        )
    else:
        run = run_toy_dpo(
            steps=30 if args.smoke else args.steps,
            beta=args.beta,
            seed=args.seed,
            out=args.out,
        )
    print(f"[Exp 04] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
