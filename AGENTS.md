# AGENTS.md — rl-atlas

`rl-atlas` is a minimalist interactive learning platform and hands-on experiment workbench covering the evolution of Reinforcement Learning from AlphaGo (2016) to modern LLM post-training, verifiable reasoning RL, AlphaProof, AlphaEvolve, and Gemini Deep Think (2025–2026).

## Architecture & Directory Map

```text
rl-atlas/
├── GEMINI.md                     # Gemini workflow, default GitHub account, Drive vault rules
├── AGENTS.md                     # Shared engineering rules & checks (this file)
├── research/
│   ├── RL_EVOLUTION_DOSSIER.md   # Comprehensive 5-Era RL research report (2015–2026)
│   ├── PAPER_INDEX.json          # Machine-readable catalog of 16 landmark papers
│   └── RTX5090_STACK_GUIDE.md    # Desktop RTX 5090 (sm_120 / CUDA 12.8+) setup & VRAM guide
├── experiments/                  # Runnable PyTorch & NumPy RL labs (CPU smoke + RTX 5090 GPU)
│   ├── telemetry.py              # Standardized JSON telemetry schema & logger
│   ├── exp01_gridworld_qlearning.py
│   ├── exp02_alphazero_connect4.py
│   ├── exp03_ppo_cartpole.py
│   ├── exp04_dpo_preference.py
│   ├── exp05_grpo_dapo_verifiable_math.py
│   ├── exp06_parallel_test_time_search.py
│   └── sync_drive.py             # Generates Colab .ipynb notebooks & syncs to Google Drive RL/
├── notebooks/                    # Colab-ready Jupyter notebooks (generated from experiments/)
├── tests/                        # Pytest verification suite for experiments & telemetry schema
└── web/                          # Vite + React + TypeScript + Vanilla CSS Cloudflare Workers SPA
    ├── wrangler.jsonc            # Cloudflare Workers Static Assets config
    ├── worker/index.ts           # Edge Worker (/api/health + static SPA fallback)
    ├── public/_headers           # Security headers & Content-Security-Policy
    ├── public/sample-runs/       # Real telemetry JSON runs produced by experiments/
    └── src/                      # Curriculum, interactive Paper Reader, Simulators & Workbench
```

## Design System (Minimalist Swiss-Editorial)

- **Tokens (`web/src/index.css`):** Warm alabaster paper light theme (`--canvas: #f7f6f2`, `--surface: #fcfbf9`, `--ink: #151513`, `--accent: #1f4e6e`) and obsidian carbon dark theme (`--canvas: #0e0e0d`, `--surface: #121210`, `--ink: #ecebe6`, `--accent: #87b6d9`).
- **Restraint:** Prefer unified canvas surfaces, `1px` hairline dividers (`--line`, `--line-2`), generous margins, and clear typographic hierarchy over boxed cards, drop shadows, gradients, or heavy pill chrome.
- **Data visualization:** Tufte-inspired monochrome ink-density ramps plus one restrained archival accent; never encode meaning by color alone; use `.tnum` (`font-variant-numeric: tabular-nums`) on all metrics, Elo scores, percentages, and tables.
- **Styling:** Vanilla CSS custom properties and semantic classes (no TailwindCSS).

## Cloudflare & Security Rules

- Deployed via **Cloudflare Workers Static Assets** (`web/wrangler.jsonc` + `.github/workflows/deploy-web.yml`).
- Never place Cloudflare API tokens, Hugging Face tokens, or local weights in git.
- `web/public/_headers` enforces strict CSP; only allow `cdn.jsdelivr.net` for optional on-demand Pyodide WebAssembly Python execution in the interactive playground, keeping all UI fonts/assets self-hosted with zero analytics or trackers.
- Never render untrusted strings via `dangerouslySetInnerHTML`.

## Desktop RTX 5090 Hardware Contract

- Target desktop GPU: **NVIDIA GeForce RTX 5090** (Blackwell `sm_120`, 32 GB GDDR7, ~1.79 TB/s bandwidth).
- Minimum CUDA stack: **CUDA 12.8+** and **PyTorch 2.7+ (`cu128`)** — older `cu121`/`cu124` wheels fail on `sm_120`.
- Default precision: `bfloat16` (`torch.bfloat16`) with Flash/SDPA attention and gradient checkpointing for 3B–7B RLVR/GRPO runs; QLoRA 4-bit (`bitsandbytes` / Unsloth Blackwell) for 7B–14B runs within 32 GB VRAM.
- Every experiment outputs a JSON telemetry file compatible with the web app's **Telemetry Plotter** (`web/src/components/ExperimentsView.tsx`) so desktop RTX 5090 runs can be dragged straight into the browser for inspection.

## Required Verification Checks

Run before finishing any change:

```bash
ruff check experiments tests && python3 -m pytest -q
cd web && npm run typecheck && npm run build
```
