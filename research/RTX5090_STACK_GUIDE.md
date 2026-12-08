# Desktop NVIDIA RTX 5090 (32 GB) Stack & Training Guide for `rl-atlas`

This guide documents the verified software stack, VRAM budgets, and launch recipes for running `rl-atlas` PyTorch & LLM post-training experiments on a desktop **NVIDIA GeForce RTX 5090** (Blackwell architecture, compute capability `sm_120`, 32 GB GDDR7, ~1.79 TB/s memory bandwidth, FP4/FP8/BF16 Tensor Cores).

---

## 1. Critical Blackwell (`sm_120`) Compatibility Rule

> **Important:** PyTorch wheels built against CUDA 12.1 or 12.4 do **not** include `sm_120` kernels and will fail with `NVIDIA GeForce RTX 5090 with CUDA capability sm_120 is not compatible with the current PyTorch installation`.

Always install **CUDA 12.8+ PyTorch wheels (`cu128`)** inside an isolated `uv` or `venv` environment:

```bash
# 1. Create a clean Python 3.12 virtual environment
uv venv .venv --python 3.12
source .venv/bin/activate   # On Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 12.8+ (Blackwell sm_120 support)
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

# 3. Install rl-atlas + RTX 5090 LLM post-training libraries
uv pip install -e ".[rtx5090]"

# 4. Verify sm_120 & BF16 Tensor Cores
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.is_bf16_supported())"
# Expected: 2.7+ / 2.9+ ... NVIDIA GeForce RTX 5090 (12, 0) True
```

Recommended environment variables on RTX 5090 (Linux or WSL2):

```bash
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
```

---

## 2. RTX 5090 (32 GB VRAM) Memory Budget Matrix

Understanding why **GRPO** and **DPO** reshaped single-GPU post-training starts with counting model copies in VRAM:

| Method | Models Held in Memory | 0.5B–1.5B (`bf16` Full) | 3B (`bf16` LoRA) | 7B (`bf16` LoRA) | 7B (4-bit QLoRA) | 14B (4-bit QLoRA) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SFT** | Actor (1×) | ~7–14 GB | ~9 GB | ~18 GB | ~8 GB | ~14 GB |
| **DPO** | Actor + Ref (shared base with LoRA = 1×!) | ~9–18 GB | ~11 GB | ~20 GB | ~10 GB | ~17 GB |
| **PPO (RLHF)** | Actor + Ref + Critic + RM (4× without sharing!) | ~18–29 GB | ~22 GB | OOM (>36 GB) | ~21 GB | OOM |
| **GRPO / DAPO** | Actor + Ref (`beta=0` drops Ref!) + Group Rollout KV Cache | ~10–20 GB | ~14–22 GB | ~24–30 GB | ~13–20 GB | ~24–30 GB |

### Why DAPO / Dr. GRPO shines on a single RTX 5090
1. **No Critic model** (saves ~100% of one model + optimizer states vs PPO).
2. **Setting `beta = 0.0`** (as validated in DAPO / Open-Reasoner-Zero / TRL defaults) removes the frozen reference-model forward pass entirely!
3. **LoRA (`r=16` or `r=32`)** cuts optimizer state memory by >95% while matching full-parameter RLVR accuracy on GSM8K, Countdown, and MATH subsets.
4. **Chunked log-softmax & gradient checkpointing** keep activation spikes under 32 GB even with group size $G = 8$ and completion lengths up to 1,024–2,048 tokens.

---

## 3. Recommended Experiment Ladder on RTX 5090

| Experiment | Script | RTX 5090 Command | Est. VRAM | Est. Runtime |
| :--- | :--- | :--- | :---: | :---: |
| **Exp 01** Tabular Q-Learning | `experiments/exp01_gridworld_qlearning.py` | `python experiments/exp01_gridworld_qlearning.py --episodes 800 --out runs/exp01.json` | CPU (<0.1 GB) | ~2 sec |
| **Exp 02** AlphaZero Connect-4 | `experiments/exp02_alphazero_connect4.py` | `python experiments/exp02_alphazero_connect4.py --device cuda --iterations 40 --games-per-iter 32 --mcts-sims 64 --out runs/exp02.json` | ~1.5 GB | ~10–15 min |
| **Exp 03** PPO Control | `experiments/exp03_ppo_cartpole.py` | `python experiments/exp03_ppo_cartpole.py --device cuda --total-steps 80000 --out runs/exp03.json` | ~0.8 GB | ~1 min |
| **Exp 04** DPO Alignment | `experiments/exp04_dpo_preference.py` | `python experiments/exp04_dpo_preference.py --mode hf --model Qwen/Qwen2.5-1.5B-Instruct --bf16 --lora --out runs/exp04.json` | ~11 GB | ~8–12 min |
| **Exp 05** GRPO / DAPO Verifiable Math | `experiments/exp05_grpo_dapo_verifiable_math.py` | `python experiments/exp05_grpo_dapo_verifiable_math.py --mode hf --loss-type dapo --model Qwen/Qwen2.5-1.5B-Instruct --group-size 8 --bf16 --lora --out runs/exp05.json` | ~14–18 GB | ~20–35 min |
| **Exp 06** Parallel Test-Time Search | `experiments/exp06_parallel_test_time_search.py` | `python experiments/exp06_parallel_test_time_search.py --n-max 64 --problems 200 --out runs/exp06.json` | CPU / GPU | ~5 sec |

---

## 4. Visualizing Desktop RTX 5090 Runs in the Cloudflare Web App

Every script writes a standardized JSON telemetry log (`runs/exp05.json`) following `experiments/telemetry.py`.
Open the hosted `rl-atlas` web app → **Experiments & RTX 5090 Workbench** → **Import Desktop Telemetry JSON**, and drop `runs/exp05.json` directly in the browser (client-side only; zero files leave your machine) to overlay your real RTX 5090 reward, KL, entropy, and response-length trajectories against the built-in reference runs.
