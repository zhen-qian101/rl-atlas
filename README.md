# rl-atlas — From AlphaGo to LLM Post-Training & Gemini Deep Think

A minimalist Swiss-editorial interactive learning platform and hands-on Reinforcement Learning experiment workbench tracing the arc from **AlphaGo (2016)** and **AlphaZero / MuZero** through **RLHF / PPO / DPO** to **GRPO / DAPO / Dr. GRPO / GSPO**, **AlphaProof**, **AlphaEvolve**, and **Gemini Deep Think (2025–2026)**.

Built to run completely in the cloud (**GitHub + Google Drive + Cloudflare Workers**) with local **NVIDIA RTX 5090 (32 GB Blackwell `sm_120`)** training scripts and client-side telemetry visualization.

---

## Architecture

```text
rl-atlas/
├── GEMINI.md                     # Gemini rules, default GitHub account & Drive vault map
├── AGENTS.md                     # Shared engineering rules, design tokens & verification commands
├── research/
│   ├── RL_EVOLUTION_DOSSIER.md   # Deep 5-Era technical investigation (2015–2026)
│   ├── PAPER_INDEX.json          # 16 landmark papers with verified metadata & arXiv/DOI links
│   └── RTX5090_STACK_GUIDE.md    # Blackwell sm_120 / CUDA 12.8+ VRAM & recipe guide
├── experiments/                  # 6 runnable RL labs (CPU NumPy + RTX 5090 PyTorch/TRL)
│   ├── exp01_gridworld_qlearning.py
│   ├── exp02_alphazero_connect4.py
│   ├── exp03_ppo_cartpole.py
│   ├── exp04_dpo_preference.py
│   ├── exp05_grpo_dapo_verifiable_math.py
│   ├── exp06_parallel_test_time_search.py
│   └── sync_drive.py             # Generates Colab .ipynb notebooks & syncs to Google Drive RL/
├── notebooks/                    # 6 Colab-ready Jupyter notebooks synced to Google Drive RL/
├── tests/                        # Pytest verification suite
└── web/                          # Vite + React + TypeScript + Vanilla CSS (Cloudflare Workers)
```

---

## Web App Features (`web/`)

Inspired by the structured tracks and mastery checkpoints of **DataCamp** and the clean left-rail reference & *"Try It Yourself"* sandbox clarity of **W3Schools**, rendered in a **Minimalist Swiss-Editorial** aesthetic (warm alabaster light / obsidian carbon dark, `1px` hairlines, `.tnum` tabular figures, WCAG AA contrast):

1. **Historical Atlas & Unified Thesis:** 5-Era timeline (2015–2026) showing how RL swung from games + MCTS → human preference RLHF → verifiable reasoning RLVR → formal verification & parallel test-time thinking.
2. **Guided Learning Tracks:** Step-by-step lessons with mathematical intuition, comparative reference tables, inline concept quizzes, and persistent local progress tracking.
3. **Interactive Paper Reading Room:** Deep structured extractions of 16 landmark papers — key sections, curated verbatim/annotated core insights, term-by-term equation anatomies, verified benchmark tables, Tufte-style SVG charts, and comprehension checks.
4. **Zero-Latency Interactive Simulators:**
   - **MCTS PUCT Explorer** (AlphaGo / AlphaZero exploration-exploitation balance)
   - **PPO Clipped Surrogate & KL Playground** (ratio clipping for positive vs. negative advantages)
   - **DPO Implicit Reward & Margin Visualizer** ($\beta$-temperature, preference gradient weight $\sigma(-\Delta)$)
   - **GRPO vs. DAPO vs. Dr. GRPO Lab** (inspect group advantages, Clip-Higher $\varepsilon_{\text{high}}=0.28$, and wrong-answer length bias live!)
5. **Experiments & RTX 5090 Workbench:**
   - Live in-browser **Python Playground** (on-demand Pyodide WebAssembly Python + deterministic offline runner)
   - **RTX 5090 32 GB VRAM Estimator** comparing SFT, PPO (4 models), DPO, and GRPO/DAPO across 0.5B–14B models in `bf16` and 4-bit QLoRA
   - **Telemetry Plotter** loading real JSON outputs from `experiments/` — drag and drop your desktop RTX 5090 `runs/*.json` files directly into the browser!

---

## Quickstart

### 1. Run Python Experiments & Smoke Tests (CPU / Cloud)

```bash
pip install -e ".[dev]"
ruff check experiments tests && python3 -m pytest -q
python3 -m experiments.exp05_grpo_dapo_verifiable_math --steps 80 --out runs/exp05.json
```

### 2. Run GPU Experiments on Desktop NVIDIA RTX 5090 (32 GB)

See [research/RTX5090_STACK_GUIDE.md](./research/RTX5090_STACK_GUIDE.md) for full details. Blackwell `sm_120` requires **CUDA 12.8+** PyTorch wheels:

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install -e ".[rtx5090]"

# Example: Run DAPO (GRPO without length bias / KL) on Qwen2.5-1.5B-Instruct (GSM8K)
python -m experiments.exp05_grpo_dapo_verifiable_math \
  --mode hf --loss-type dapo --model Qwen/Qwen2.5-1.5B-Instruct \
  --group-size 8 --bf16 --lora --out runs/exp05_rtx5090.json
```

### 3. Run & Deploy the Cloudflare Web App

```bash
cd web
npm ci
npm run dev       # Local Vite dev server
npm run build     # Typecheck + production bundle
npm run deploy    # Publish to Cloudflare Workers Static Assets via Wrangler
```

**Automatic GitHub Actions Deployment:** Add `CLOUDFLARE_API_TOKEN` (with *Workers Scripts: Edit*) and `CLOUDFLARE_ACCOUNT_ID` under **Settings → Secrets and variables → Actions**. Every push to `main` touching `web/**` builds and publishes automatically via `.github/workflows/deploy-web.yml`.

---

## Cloud Vault Sync (Google Drive `RL/`)

Source code lives in GitHub (`zhen-qian101/rl-atlas`). Research dossiers and Colab-ready `.ipynb` notebooks sync to your Google Drive `RL/` folder via:

```bash
python3 -m experiments.sync_drive --build-notebooks --upload
```
