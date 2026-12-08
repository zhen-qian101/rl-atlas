"""Generate Colab-ready .ipynb notebooks from experiments/ and sync to Google Drive RL/.

Usage:
  python -m experiments.sync_drive --build-notebooks
  python -m experiments.sync_drive --build-notebooks --upload
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
RESEARCH_DIR = ROOT / "research"
DRIVE_RL_FOLDER_ID = "1DqJBfDQIdapswu_mzL-FN_TrEB4LOraa"

NOTEBOOK_SPECS = [
    (
        "01_era1_qlearning_vs_sarsa.ipynb",
        "Era I — Tabular Q-Learning vs. SARSA (Cliff Walking)",
        "Foundational Bellman optimality backup vs. on-policy TD(0) control.",
        "experiments/exp01_gridworld_qlearning.py",
        "python -m experiments.exp01_gridworld_qlearning --episodes 500 --out runs/exp01.json",
    ),
    (
        "02_era2_alphazero_connect4.ipynb",
        "Era II — AlphaZero Self-Play & PUCT MCTS on Connect-4",
        "Dual-head neural policy/value network trained purely via self-play tree search.",
        "experiments/exp02_alphazero_connect4.py",
        (
            "python -m experiments.exp02_alphazero_connect4 "
            "--mode numpy --iterations 12 --out runs/exp02.json"
        ),
    ),
    (
        "03_era1_era3_ppo_cartpole.ipynb",
        "Era I & III — Proximal Policy Optimization (PPO) with GAE(lambda)",
        "Clipped probability-ratio surrogate objective, advantage normalization & KL tracking.",
        "experiments/exp03_ppo_cartpole.py",
        "python -m experiments.exp03_ppo_cartpole --updates 55 --out runs/exp03.json",
    ),
    (
        "04_era3_dpo_preference_alignment.ipynb",
        "Era III — Direct Preference Optimization (DPO)",
        (
            "Closed-form KL-regularized preference optimization without an explicit Reward "
            "Model (CPU toy + RTX 5090 Qwen2.5 LoRA)."
        ),
        "experiments/exp04_dpo_preference.py",
        "python -m experiments.exp04_dpo_preference --mode toy --steps 80 --out runs/exp04.json",
    ),
    (
        "05_era4_grpo_dapo_verifiable_math.ipynb",
        "Era IV — Verifiable Math RLVR: GRPO vs. DAPO vs. Dr. GRPO",
        (
            "Side-by-side comparison of DeepSeek-R1 GRPO, ByteDance DAPO, and Dr. GRPO "
            "length-bias elimination (CPU toy + RTX 5090 Qwen2.5 GSM8K)."
        ),
        "experiments/exp05_grpo_dapo_verifiable_math.py",
        (
            "python -m experiments.exp05_grpo_dapo_verifiable_math "
            "--mode toy --steps 80 --out runs/exp05.json"
        ),
    ),
    (
        "06_era5_parallel_test_time_search.ipynb",
        "Era V — Test-Time Compute Scaling (PRM800K, AlphaProof & Gemini Deep Think)",
        (
            "Benchmarks Pass@1, Majority Voting, ORM, step-level PRM, and Parallel Critique "
            "& Revision across sample budgets N=1..64."
        ),
        "experiments/exp06_parallel_test_time_search.py",
        (
            "python -m experiments.exp06_parallel_test_time_search "
            "--problems 300 --out runs/exp06.json"
        ),
    ),
]


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebooks() -> list[Path]:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for filename, title, summary, script_rel, run_cmd in NOTEBOOK_SPECS:
        script_src = (ROOT / script_rel).read_text(encoding="utf-8")
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {"name": "python", "version": "3.12"},
                "colab": {"name": filename, "provenance": []},
            },
            "cells": [
                _md_cell(
                    f"# {title}\n\n"
                    f"{summary}\n\n"
                    f"- **Repository:** `https://github.com/zhen-qian101/rl-atlas`\n"
                    f"- **Source Script:** `{script_rel}`\n"
                    "- **Desktop RTX 5090 Note:** Install PyTorch with CUDA 12.8+ "
                    "(`--index-url https://download.pytorch.org/whl/cu128`) for Blackwell "
                    "`sm_120` support."
                ),
                _code_cell(
                    "# Clone rl-atlas when running inside Google Colab\n"
                    "import os, pathlib\n"
                    "if not pathlib.Path('experiments').exists():\n"
                    "    !git clone --depth=1 https://github.com/zhen-qian101/rl-atlas.git\n"
                    "    %cd rl-atlas\n"
                    "!pip install -q numpy matplotlib"
                ),
                _code_cell(f"!{run_cmd}"),
                _code_cell(
                    "# Inspect & plot the standardized rl-atlas telemetry output\n"
                    "import json, glob\n"
                    "import matplotlib.pyplot as plt\n\n"
                    "latest = sorted(glob.glob('runs/*.json'))[-1]\n"
                    "data = json.loads(open(latest).read())\n"
                    "print('Summary:', json.dumps(data['summary'], indent=2))\n\n"
                    "steps = [row['step'] for row in data['steps']]\n"
                    "fig, ax = plt.subplots(figsize=(8, 4))\n"
                    "for key, label in data['series_labels'].items():\n"
                    "    ax.plot(steps, [row[key] for row in data['steps']], label=label, lw=1.8)\n"
                    "ax.set_title(data['title'])\n"
                    "ax.set_xlabel('Step / Budget')\n"
                    "ax.grid(True, alpha=0.25)\n"
                    "ax.legend(frameon=False)\n"
                    "plt.tight_layout()\n"
                    "plt.show()"
                ),
                _md_cell(f"## Full Reference Implementation (`{script_rel}`)"),
                _code_cell(script_src),
            ],
        }
        out_path = NOTEBOOKS_DIR / filename
        out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        built.append(out_path)
    return built


def _gdrive_json(args: list[str]) -> object:
    proc = subprocess.run(["gdrive", *args, "--json"], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def _ensure_subfolder(parent_id: str, name: str) -> str:
    folder_mime = "application/vnd.google-apps.folder"
    for attempt in range(2):
        listing = _gdrive_json(["readonly", "ls", parent_id])
        files = listing if isinstance(listing, list) else listing.get("files", [])
        for item in files:
            if item.get("name") == name and item.get("mimeType") == folder_mime:
                return item["id"]
        if attempt == 0:
            subprocess.run(["gdrive", "mutate", "mkdir", name, "--parent", parent_id], check=True)
    raise RuntimeError(f"Failed to locate or create Google Drive subfolder {name!r}")


def _upsert_file(local_path: Path, parent_id: str, mime_type: str | None = None) -> str:
    listing = _gdrive_json(["readonly", "ls", parent_id])
    files = listing if isinstance(listing, list) else listing.get("files", [])
    existing = next((f for f in files if f.get("name") == local_path.name), None)
    if existing:
        cmd = ["gdrive", "mutate", "update", existing["id"], str(local_path)]
    else:
        cmd = ["gdrive", "mutate", "upload", str(local_path), "--parent", parent_id]
    if mime_type:
        cmd.extend(["--mime-type", mime_type])
    subprocess.run(cmd, check=True)
    return local_path.name


def upload_to_drive() -> None:
    research_folder = _ensure_subfolder(DRIVE_RL_FOLDER_ID, "research")
    notebooks_folder = _ensure_subfolder(DRIVE_RL_FOLDER_ID, "notebooks")
    for p in sorted(RESEARCH_DIR.iterdir()):
        if p.is_file():
            _upsert_file(p, research_folder)
    for nb in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        _upsert_file(nb, notebooks_folder, mime_type="application/vnd.google.colaboratory")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Colab notebooks and sync to Drive RL/")
    parser.add_argument("--build-notebooks", action="store_true")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    if args.build_notebooks or not args.upload:
        built = build_notebooks()
        print(f"Built {len(built)} Colab notebooks in {NOTEBOOKS_DIR}")
    if args.upload:
        upload_to_drive()
        print(f"Synced research/ and notebooks/ to Google Drive folder {DRIVE_RL_FOLDER_ID}")


if __name__ == "__main__":
    main()
