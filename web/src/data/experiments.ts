import type { EraId } from "./papers";

export interface ExperimentSpec {
  id: string;
  eraId: EraId;
  codeName: string;
  title: string;
  algorithm: string;
  summary: string;
  scriptPath: string;
  notebookPath: string;
  sampleRunUrl: string;
  cpuCommand: string;
  rtx5090Command: string;
  rtx5090VramGb: string;
  rtx5090Runtime: string;
  browserPythonSnippet: string;
  keyObservation: string;
}

export const EXPERIMENTS: ExperimentSpec[] = [
  {
    id: "exp01_gridworld_qlearning",
    eraId: "era-1",
    codeName: "EXP 01",
    title: "Cliff Walking: Off-Policy Q-Learning vs. On-Policy SARSA",
    algorithm: "Tabular TD(0) Control",
    summary:
      "Reproduces Sutton & Barto's classic cliff-walking split: Q-Learning learns the optimal -13 cliff edge (153 training falls) while SARSA learns the safer -17 upper path (61 falls).",
    scriptPath: "experiments/exp01_gridworld_qlearning.py",
    notebookPath: "notebooks/01_era1_qlearning_vs_sarsa.ipynb",
    sampleRunUrl: "/sample-runs/exp01.json",
    cpuCommand: "python3 -m experiments.exp01_gridworld_qlearning --episodes 500 --out runs/exp01.json",
    rtx5090Command: "python -m experiments.exp01_gridworld_qlearning --episodes 800 --out runs/exp01.json",
    rtx5090VramGb: "< 0.1 GB (CPU)",
    rtx5090Runtime: "~2 sec",
    keyObservation:
      "Greedy evaluation reaches -13.0 (exact optimal) for Q-Learning vs. -17.0 for SARSA, while SARSA cuts exploratory cliff falls by ~60%.",
    browserPythonSnippet: `import numpy as np

# Mini 4x12 Cliff Walking Q-Learning vs SARSA (200 episodes)
rows, cols = 4, 12
def step(r, c, a):
    dr, dc = [(-1,0),(0,1),(1,0),(0,-1)][a]
    r, c = int(np.clip(r+dr, 0, rows-1)), int(np.clip(c+dc, 0, cols-1))
    if r == 3 and 1 <= c <= 10:
        return 3, 0, -100.0, False, True
    return r, c, -1.0, (r == 3 and c == 11), False

rng = np.random.default_rng(42)
for algo in ["Q-Learning", "SARSA"]:
    Q = np.zeros((rows*cols, 4))
    falls = 0
    for ep in range(250):
        r, c = 3, 0
        s = r*cols + c
        a = int(rng.integers(4)) if rng.random() < 0.1 else int(np.argmax(Q[s]))
        for _ in range(150):
            if algo == "Q-Learning":
                a = int(rng.integers(4)) if rng.random() < 0.1 else int(np.argmax(Q[s]))
            nr, nc, rew, done, fell = step(r, c, a)
            falls += int(fell)
            ns = nr*cols + nc
            na = int(rng.integers(4)) if rng.random() < 0.1 else int(np.argmax(Q[ns]))
            target = rew if done else rew + 0.99 * (np.max(Q[ns]) if algo == "Q-Learning" else Q[ns, na])
            Q[s, a] += 0.3 * (target - Q[s, a])
            r, c, s, a = nr, nc, ns, na
            if done: break
    # Greedy eval
    r, c, tot = 3, 0, 0.0
    for _ in range(50):
        r, c, rew, done, _ = step(r, c, int(np.argmax(Q[r*cols+c])))
        tot += rew
        if done: break
    print(f"{algo:12s} | Greedy Return = {tot:+.1f} | Training Cliff Falls = {falls}")`,
  },
  {
    id: "exp02_alphazero_connect4",
    eraId: "era-2",
    codeName: "EXP 02",
    title: "AlphaZero Self-Play + PUCT MCTS on Connect-4",
    algorithm: "Dual-Head Net + PUCT MCTS",
    summary:
      "Complete AlphaZero flywheel on 6x7 Connect-4: PUCT tree search with Dirichlet root noise, dual-head policy/value training, and PyTorch ResNet bf16 mode for RTX 5090.",
    scriptPath: "experiments/exp02_alphazero_connect4.py",
    notebookPath: "notebooks/02_era2_alphazero_connect4.ipynb",
    sampleRunUrl: "/sample-runs/exp02.json",
    cpuCommand:
      "python3 -m experiments.exp02_alphazero_connect4 --mode numpy --iterations 10 --games-per-iter 6 --mcts-sims 20 --out runs/exp02.json",
    rtx5090Command:
      "python -m experiments.exp02_alphazero_connect4 --mode torch --device cuda --iterations 40 --games-per-iter 32 --mcts-sims 64 --out runs/exp02_5090.json",
    rtx5090VramGb: "~1.5 GB",
    rtx5090Runtime: "~10–15 min",
    keyObservation:
      "Even a tiny pure-NumPy dual-head network reaches 80% win rate vs. random within 10 iterations (~1,050 self-play states) when paired with PUCT MCTS.",
    browserPythonSnippet: `import numpy as np

# Mini PUCT MCTS simulation on a 1-ply tactical Connect-4 decision
# Action 3 wins immediately (true Q = +1.0); other actions give Q ~ 0.0
true_q = np.array([-0.1, 0.0, 0.1, 1.0, 0.05, -0.05, -0.2])
priors = np.array([0.10, 0.15, 0.25, 0.12, 0.18, 0.12, 0.08]) # Prior misses col 3!
N = np.zeros(7)
W = np.zeros(7)
c_puct = 1.5

for sim in range(1, 65):
    Q = np.divide(W, N, out=np.zeros_like(W), where=N > 0)
    U = c_puct * priors * np.sqrt(max(1, N.sum())) / (1 + N)
    a = int(np.argmax(Q + U))
    N[a] += 1
    W[a] += true_q[a]

pi = N / N.sum()
print("Raw neural prior P :", np.round(priors, 3))
print("MCTS improved pi   :", np.round(pi, 3))
print("Prior top move     : col", int(np.argmax(priors)), "-> MCTS discovered winning col", int(np.argmax(pi)))`,
  },
  {
    id: "exp03_ppo_cartpole",
    eraId: "era-1",
    codeName: "EXP 03",
    title: "Proximal Policy Optimization (PPO) with GAE(lambda)",
    algorithm: "PPO-Clip + GAE(0.95)",
    summary:
      "Single-file CartPole physics + Actor-Critic PPO tracking episode return, approximate KL divergence, ratio clip fraction, and policy entropy.",
    scriptPath: "experiments/exp03_ppo_cartpole.py",
    notebookPath: "notebooks/03_era1_era3_ppo_cartpole.ipynb",
    sampleRunUrl: "/sample-runs/exp03.json",
    cpuCommand: "python3 -m experiments.exp03_ppo_cartpole --updates 55 --out runs/exp03.json",
    rtx5090Command: "python -m experiments.exp03_ppo_cartpole --updates 120 --out runs/exp03_5090.json",
    rtx5090VramGb: "~0.8 GB",
    rtx5090Runtime: "~45 sec",
    keyObservation:
      "Return rises from 31.9 to 181.1 peak while approximate KL stays tightly bounded near 0.007 via epsilon=0.2 ratio clipping.",
    browserPythonSnippet: `import numpy as np

# Compute Generalized Advantage Estimation (GAE) for a 6-step trajectory
rewards = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
values  = np.array([4.2, 3.8, 3.1, 2.4, 1.5, 0.6])
dones   = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
gamma, lam = 0.99, 0.95

adv = np.zeros_like(rewards)
gae = 0.0
for t in reversed(range(len(rewards))):
    nv = 0.0 if t == len(rewards) - 1 else values[t + 1]
    delta = rewards[t] + gamma * nv * (1 - dones[t]) - values[t]
    gae = delta + gamma * lam * (1 - dones[t]) * gae
    adv[t] = gae

norm_adv = (adv - adv.mean()) / (adv.std() + 1e-8)
print("Raw GAE advantages :", np.round(adv, 3))
print("Normalized A_hat   :", np.round(norm_adv, 3))`,
  },
  {
    id: "exp04_dpo_preference",
    eraId: "era-3",
    codeName: "EXP 04",
    title: "Direct Preference Optimization (DPO) — Toy & Qwen2.5-1.5B LoRA",
    algorithm: "DPO (Rafailov et al., 2023)",
    summary:
      "Exact closed-form preference optimization: CPU NumPy mode aligns synthetic Bradley-Terry pairs to 96.4% accuracy; --mode hf runs TRL DPOTrainer + bf16 LoRA on RTX 5090.",
    scriptPath: "experiments/exp04_dpo_preference.py",
    notebookPath: "notebooks/04_era3_dpo_preference_alignment.ipynb",
    sampleRunUrl: "/sample-runs/exp04.json",
    cpuCommand: "python3 -m experiments.exp04_dpo_preference --mode toy --steps 80 --out runs/exp04.json",
    rtx5090Command:
      "python -m experiments.exp04_dpo_preference --mode hf --model Qwen/Qwen2.5-1.5B-Instruct --bf16 --lora --steps 200 --out runs/exp04_5090.json",
    rtx5090VramGb: "~11 GB (bf16 LoRA)",
    rtx5090Runtime: "~8–12 min",
    keyObservation:
      "Preference pair accuracy climbs from 0% to 96.4% while KL(pi_theta || pi_ref) stays controlled at 0.007—no Reward Model or Critic needed.",
    browserPythonSnippet: `import numpy as np

# Exact DPO training on 16 prompts x 8 candidate responses
rng = np.random.default_rng(42)
true_r = rng.normal(0, 1.5, (16, 8))
ref_logits = rng.normal(0, 0.3, (16, 8))
def log_softmax(x):
    s = x - x.max(axis=-1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))
ref_lp = log_softmax(ref_logits)
theta = ref_logits.copy()

pairs = []
for x in range(16):
    for _ in range(6):
        a, b = rng.choice(8, 2, replace=False)
        pairs.append((x, int(a), int(b)) if true_r[x,a] > true_r[x,b] else (x, int(b), int(a)))
xi, yw, yl = [np.array(v) for v in zip(*pairs)]
beta = 0.25

for step in [1, 10, 30, 60]:
    for _ in range(1 if step == 1 else (step - (1 if step==10 else (10 if step==30 else 30)))):
        lp = log_softmax(theta)
        margin = beta * ((lp[xi, yw] - ref_lp[xi, yw]) - (lp[xi, yl] - ref_lp[xi, yl]))
        sig_neg = 1.0 / (1.0 + np.exp(np.clip(margin, -20, 20)))
        grad = np.zeros_like(theta)
        w = -(beta / 6.0) * sig_neg
        np.add.at(grad, (xi, yw), w); np.add.at(grad, (xi, yl), -w)
        theta -= 0.15 * grad
    lp = log_softmax(theta)
    margin = beta * ((lp[xi, yw] - ref_lp[xi, yw]) - (lp[xi, yl] - ref_lp[xi, yl]))
    print(f"step {step:2d} | acc={(margin>0).mean()*100:5.1f}% | mean_margin={margin.mean():+.4f}")`,
  },
  {
    id: "exp05_grpo_dapo_verifiable_math",
    eraId: "era-4",
    codeName: "EXP 05",
    title: "Verifiable Math RLVR: GRPO vs. DAPO vs. Dr. GRPO",
    algorithm: "GRPO / DAPO / Dr. GRPO",
    summary:
      "Reproduces the landmark 2025 GRPO length-bias discovery (wrong answers bloating to 20.1 tokens under GRPO vs. 9.9 under DAPO) + production TRL GRPOTrainer GSM8K script for RTX 5090.",
    scriptPath: "experiments/exp05_grpo_dapo_verifiable_math.py",
    notebookPath: "notebooks/05_era4_grpo_dapo_verifiable_math.ipynb",
    sampleRunUrl: "/sample-runs/exp05.json",
    cpuCommand:
      "python3 -m experiments.exp05_grpo_dapo_verifiable_math --mode toy --steps 80 --out runs/exp05.json",
    rtx5090Command:
      "python -m experiments.exp05_grpo_dapo_verifiable_math --mode hf --loss-type dapo --model Qwen/Qwen2.5-1.5B-Instruct --group-size 8 --bf16 --lora --steps 300 --out runs/exp05_5090.json",
    rtx5090VramGb: "~14–18 GB (bf16 LoRA, G=8)",
    rtx5090Runtime: "~20–35 min",
    keyObservation:
      "DAPO reaches 99.7% accuracy with 9.86-token wrong answers vs. vanilla GRPO's 20.05-token wrong-answer bloat—directly matching Liu et al. (Dr. GRPO) Fig. 5!",
    browserPythonSnippet: `import numpy as np

# Reproduce Dr. GRPO & DAPO wrong-answer length bias in 25 lines!
lengths = np.array([6.0, 14.0, 6.0, 24.0])  # [concise_ok, long_ok, concise_wrong, rambling_wrong]
rewards = np.array([1.0,  1.0, 0.0,  0.0])

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

for name in ["Vanilla GRPO (1/|o_i|)", "DAPO (token-level + clip-high)", "Dr. GRPO (unbiased)"]:
    rng = np.random.default_rng(42)
    theta = np.array([-0.9, -0.5, 0.6, 0.7])
    for _ in range(70):
        p_old = softmax(theta)
        s = rng.choice(4, size=8, p=p_old)
        r = rewards[s]
        if "DAPO" in name and (r.all() or not r.any()):
            continue
        adv = (r - r.mean()) if "Dr." in name else (r - r.mean()) / (r.std() + 1e-6)
        p = softmax(theta)
        g = np.zeros(4)
        for k, a in zip(s, adv):
            L = lengths[k]
            wt = (6.0 / (8 * L)) if "Vanilla" in name else (L / lengths[s].sum() if "DAPO" in name else L / (8 * 24.0))
            oh = np.zeros(4); oh[k] = 1.0
            g -= wt * a * (oh - p)
        theta -= 0.4 * g
    p = softmax(theta)
    wrong_len = (p[2]*6 + p[3]*24) / (p[2] + p[3] + 1e-9)
    print(f"{name:32s} | acc={(p[0]+p[1])*100:5.1f}% | wrong_len={wrong_len:5.2f} tok")`,
  },
  {
    id: "exp06_parallel_test_time_search",
    eraId: "era-5",
    codeName: "EXP 06",
    title: "Test-Time Compute Scaling: Vote vs. ORM vs. PRM vs. Parallel Revision",
    algorithm: "PRM800K / Deep Think Scaling",
    summary:
      "Benchmarks five inference-time search strategies across sample budgets N = 1..64 on 300 multi-step proof trees, illustrating why step-level verification and parallel hypothesis synthesis crush single-pass decoding.",
    scriptPath: "experiments/exp06_parallel_test_time_search.py",
    notebookPath: "notebooks/06_era5_parallel_test_time_search.ipynb",
    sampleRunUrl: "/sample-runs/exp06.json",
    cpuCommand:
      "python3 -m experiments.exp06_parallel_test_time_search --problems 300 --out runs/exp06.json",
    rtx5090Command:
      "python -m experiments.exp06_parallel_test_time_search --problems 1000 --out runs/exp06_5090.json",
    rtx5090VramGb: "< 0.2 GB (CPU)",
    rtx5090Runtime: "~3 sec",
    keyObservation:
      "At N = 64 samples, Pass@1 sits at 37.7%, Majority Vote reaches 50.7%, ORM 72.3%, PRM 97.7%, and Parallel Critique & Revision climbs to 99.0%.",
    browserPythonSnippet: `import numpy as np

# Compare Pass@1 vs Majority Vote vs Step-PRM Best-of-N across N=1..32
rng = np.random.default_rng(7)
P, N_max, S = 200, 32, 5
step_p = rng.beta(4.5, 1.6, size=(P, 1, 1))
steps_ok = rng.random((P, N_max, S)) < step_p
valid = steps_ok.all(axis=-1)
prm_score = np.where(steps_ok, rng.uniform(0.78, 0.99, steps_ok.shape), rng.uniform(0.05, 0.45, steps_ok.shape)).prod(axis=-1)

print("Budget N | Pass@1 | Oracle Pass@N | PRM Best-of-N")
for n in [1, 2, 4, 8, 16, 32]:
    pass1 = valid[:, 0].mean()
    oracle = valid[:, :n].any(axis=1).mean()
    best_idx = prm_score[:, :n].argmax(axis=1)
    prm_acc = valid[np.arange(P), best_idx].mean()
    print(f"  N={n:2d}   | {pass1*100:5.1f}% |    {oracle*100:5.1f}%     |    {prm_acc*100:5.1f}%")`,
  },
];
