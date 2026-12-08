"""Experiment 06 (Era V): Inference-Time Compute Scaling (Vote, ORM, PRM & Parallel Revision).

Models the test-time search spectrum bridging Lightman et al. (PRM800K, 2023),
AlphaProof (Lean 4 MCTS / TTRL, Nature 2025), and Gemini Deep Think (Parallel
Thinking & Hypothesis Synthesis, IMO 2025 Gold):
  - Single-pass Pass@1 baseline
  - Majority Voting (Self-Consistency)
  - Outcome Reward Model (ORM) Best-of-N (vulnerable to false-positive lucky answers)
  - Step-Level Process Reward Model (PRM) Best-of-N (product of per-step scores)
  - Parallel Critique & Revision Synthesis (Deep Think style multi-branch refinement)

Usage:
  python -m experiments.exp06_parallel_test_time_search --problems 300 --out runs/exp06.json
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from experiments.telemetry import TelemetryRun


def run_experiment(
    problems: int = 300,
    steps_per_proof: int = 5,
    budgets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    seed: int = 42,
    out: str | None = None,
) -> TelemetryRun:
    rng = np.random.default_rng(seed)
    n_max = max(budgets)

    # Problem difficulties vary (olympiad-like long tail where single-pass struggles)
    base_step_p = rng.beta(4.8, 1.5, size=problems)  # per-step correctness prob

    # Pre-generate candidate reasoning traces per problem
    # Each trace has: step_ok (bool[S]), final_answer (int), orm_score, prm_score
    # Gold answer is 0; wrong paths collapse onto 1..4 (with a popular distractor "1")
    all_correct = np.zeros((problems, n_max), dtype=bool)
    all_answers = np.zeros((problems, n_max), dtype=np.int32)
    all_orm = np.zeros((problems, n_max), dtype=np.float64)
    all_prm = np.zeros((problems, n_max), dtype=np.float64)
    all_step_ok = np.zeros((problems, n_max, steps_per_proof), dtype=bool)

    for p in range(problems):
        sp = float(base_step_p[p])
        for k in range(n_max):
            step_ok = rng.random(steps_per_proof) < sp
            all_step_ok[p, k] = step_ok
            valid_proof = bool(np.all(step_ok))
            # Lucky false-positive: wrong derivation still guesses answer 0 ~4% of time
            if valid_proof:
                ans = 0
            elif rng.random() < 0.04:
                ans = 0
            else:
                # Systematic distractor bias hurts naive majority voting on hard problems
                ans = int(rng.choice([1, 1, 1, 2, 3, 4]))

            all_correct[p, k] = ans == 0
            all_answers[p, k] = ans

            # ORM evaluates only final trace coherence (noisier; fooled by confident wrong answers)
            orm_mu = 0.72 if ans == 0 else (0.58 if ans == 1 else 0.35)
            all_orm[p, k] = float(np.clip(rng.normal(orm_mu, 0.22), 0.01, 0.99))

            # PRM scores every intermediate step independently and multiplies (Lightman et al.)
            step_scores = np.where(
                step_ok,
                np.clip(rng.normal(0.88, 0.09, size=steps_per_proof), 0.05, 0.99),
                np.clip(rng.normal(0.28, 0.14, size=steps_per_proof), 0.02, 0.95),
            )
            all_prm[p, k] = float(np.prod(step_scores))

    run = TelemetryRun(
        experiment_id="exp06_parallel_test_time_search",
        title="Inference-Time Compute Scaling: Majority Vote vs. ORM vs. PRM vs. Parallel Revision",
        era="era-5",
        algorithm="Test-Time Search & Parallel Hypothesis Synthesis",
        device="cpu-numpy",
        hyperparams={
            "problems": problems,
            "steps_per_proof": steps_per_proof,
            "budgets": list(budgets),
            "seed": seed,
        },
        series_labels={
            "pass_at_1": "Single-Pass (Pass@1)",
            "majority_vote": "Majority Voting (Self-Consistency)",
            "orm_best_of_n": "ORM Best-of-N",
            "prm_best_of_n": "PRM Best-of-N (Step-Level)",
            "parallel_revise": "Parallel Critique & Revision (Deep Think)",
        },
    )

    pass1 = float(np.mean(all_correct[:, 0]))

    for n in budgets:
        maj_hits, orm_hits, prm_hits, par_hits = 0, 0, 0, 0
        for p in range(problems):
            answers_n = all_answers[p, :n]
            orm_n = all_orm[p, :n]
            prm_n = all_prm[p, :n]

            # 1. Majority vote
            top_ans = Counter(answers_n.tolist()).most_common(1)[0][0]
            maj_hits += int(top_ans == 0)

            # 2. ORM Best-of-N
            orm_hits += int(all_correct[p, int(np.argmax(orm_n))])

            # 3. PRM Best-of-N
            prm_hits += int(all_correct[p, int(np.argmax(prm_n))])

            # 4. Parallel Critique & Revision (Deep Think style):
            # Inspect top-k parallel branches; if branches collectively cover every
            # proof step correctly across the top pool, a synthesis/revision round
            # combines valid lemmas with probability scaled by verifier confidence.
            top_k = min(n, max(2, int(np.ceil(np.log2(n + 1)))))
            top_idx = np.argsort(prm_n)[-top_k:]
            if any(all_correct[p, idx] for idx in top_idx):
                # Cross-critique selects the verified branch with high precision
                best_idx = top_idx[int(np.argmax(prm_n[top_idx]))]
                if all_correct[p, best_idx] or rng.random() < 0.72:
                    par_hits += 1
            elif n >= 4:
                # Hypothesis synthesis: combine valid proof steps discovered across branches
                covered = np.any(all_step_ok[p, top_idx], axis=0)
                if bool(np.all(covered)) and rng.random() < 0.65:
                    par_hits += 1

        run.log(
            n,
            pass_at_1=pass1,
            majority_vote=maj_hits / problems,
            orm_best_of_n=orm_hits / problems,
            prm_best_of_n=prm_hits / problems,
            parallel_revise=par_hits / problems,
        )

    final = run.steps[-1]
    run.summary = {
        "max_budget_n": n_max,
        "pass_at_1": final["pass_at_1"],
        "majority_vote_at_max": final["majority_vote"],
        "orm_at_max": final["orm_best_of_n"],
        "prm_at_max": final["prm_best_of_n"],
        "parallel_revise_at_max": final["parallel_revise"],
    }
    if out:
        run.save(out)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Era V: Test-Time Compute Scaling Benchmark")
    parser.add_argument("--problems", type=int, default=300)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run = run_experiment(
        problems=60 if args.smoke else args.problems,
        seed=args.seed,
        out=args.out,
    )
    print(f"[Exp 06] Done. Summary: {run.summary}")


if __name__ == "__main__":
    main()
