import type { EraId, QuizQuestion } from "./papers";

export interface EraMeta {
  id: EraId;
  roman: string;
  years: string;
  title: string;
  subtitle: string;
  rewardSource: string;
  searchRole: string;
  flagships: string[];
}

export interface Lesson {
  id: string;
  eraId: EraId;
  order: number;
  title: string;
  durationMin: number;
  summary: string;
  objectives: string[];
  sections: {
    heading: string;
    body: string;
    bullets?: string[];
  }[];
  formula?: {
    label: string;
    latex: string;
  };
  comparisonTable?: {
    caption: string;
    columns: string[];
    rows: string[][];
  };
  tryItPython: {
    title: string;
    description: string;
    code: string;
  };
  relatedPaperId: string;
  relatedExperimentId: string;
  quiz: QuizQuestion;
}

export const ERAS: EraMeta[] = [
  {
    id: "era-1",
    roman: "Era I",
    years: "2015–2017",
    title: "Deep Value & Policy Foundations",
    subtitle: "DQN, AlphaGo, TRPO & PPO — stabilizing deep RL and scaling policy gradients",
    rewardSource: "Exact game score / board win-loss / control reward",
    searchRole: "PUCT MCTS + fast rollouts (AlphaGo); none (DQN, PPO)",
    flagships: ["DQN (2015)", "AlphaGo (2016)", "PPO (2017)"],
  },
  {
    id: "era-2",
    roman: "Era II",
    years: "2017–2020",
    title: "Tabula Rasa Self-Play & World Models",
    subtitle: "AlphaGo Zero, AlphaZero & MuZero — deleting human priors, then deleting known rules",
    rewardSource: "Pure self-play win/loss & unknown Atari rewards",
    searchRole: "MCTS policy-iteration flywheel over rules (AZ) or latent model (MuZero)",
    flagships: ["AlphaGo Zero (2017)", "AlphaZero (2018)", "MuZero (2020)"],
  },
  {
    id: "era-3",
    roman: "Era III",
    years: "2017–2023",
    title: "Human Alignment & Preference Optimization",
    subtitle: "RLHF, InstructGPT, PRM800K & DPO — aligning LLMs via preferences (and hitting the proxy wall)",
    rewardSource: "Learned Bradley-Terry Reward Models (ORM / PRM) & offline pairs",
    searchRole: "Single-pass decoding (RLHF/DPO) or Best-of-N reranking (PRM)",
    flagships: ["InstructGPT (2022)", "PRM800K (2023)", "DPO (2023)"],
  },
  {
    id: "era-4",
    roman: "Era IV",
    years: "2024–2025",
    title: "Verifiable Rewards & Reasoning RL",
    subtitle: "GRPO, RLVR, DeepSeek-R1, DAPO, Dr. GRPO & GSPO — critic-free reasoning emergence",
    rewardSource: "Deterministic rule/math/compiler verifiers (RLVR)",
    searchRole: "Sequential long chain-of-thought (self-verification & backtracking)",
    flagships: ["GRPO (2024)", "DeepSeek-R1 (2025)", "DAPO / Dr. GRPO / GSPO (2025)"],
  },
  {
    id: "era-5",
    roman: "Era V",
    years: "2024–2026",
    title: "Formal Verification, Parallel Search & Experience",
    subtitle: "AlphaProof, AlphaEvolve, Gemini Deep Think & Silver/Sutton's Era of Experience",
    rewardSource: "Lean 4 proof kernel, automated evaluators, execution & critic feedback",
    searchRole: "AlphaZero MCTS in Lean 4 + TTRL; parallel multi-hypothesis synthesis",
    flagships: ["AlphaProof (2025)", "AlphaEvolve (2025)", "Gemini Deep Think (2025–26)"],
  },
];

export const LESSONS: Lesson[] = [
  {
    id: "l1-bellman-dqn-alphago",
    eraId: "era-1",
    order: 1,
    title: "From Bellman Backups to AlphaGo's Policy + Value + MCTS",
    durationMin: 12,
    summary:
      "Understand the core RL loop—value functions, temporal-difference error, and why combining neural intuition with PUCT tree search cracked Go.",
    objectives: [
      "Distinguish off-policy Q-Learning from on-policy SARSA using the Bellman target.",
      "Explain why DQN needed Experience Replay + Target Networks.",
      "Map AlphaGo's four neural/search components onto System-1 prior vs. System-2 search.",
    ],
    sections: [
      {
        heading: "1. The Bellman Engine Behind All RL",
        body: "Every reinforcement learning algorithm—from tabular Cliff Walking to AlphaGo's value head and PPO's GAE critic—estimates expected cumulative future reward. Off-policy Q-learning bootstraps from the greedy maximum action at the next state, whereas on-policy SARSA evaluates the action the exploratory policy actually takes.",
        bullets: [
          "Experience Replay breaks correlated frame sequences into i.i.d. mini-batches.",
          "Target Networks freeze the bootstrap target Q(s', a'; theta^-) so SGD isn't chasing a moving target.",
        ],
      },
      {
        heading: "2. How AlphaGo Solved the 10^170 Branching Wall",
        body: "Chess engines like Stockfish used hand-crafted evaluation functions and brute-force alpha-beta pruning. In Go, the branching factor (~250) and non-local stone influence broke heuristic search. AlphaGo split the problem cleanly: a policy network shrinks search breadth (which moves deserve attention), while a value network shrinks search depth (who is winning at a leaf without rolling out to the end).",
      },
    ],
    formula: {
      label: "Bellman TD Target & AlphaGo PUCT Score",
      latex:
        "y_t = r_t + \\gamma \\max_{a'} Q(s_{t+1}, a'; \\theta^-), \\qquad \\text{PUCT}(s, a) = Q(s, a) + c_{\\text{puct}} P(s, a)\\frac{\\sqrt{N(s)}}{1 + N(s, a)}",
    },
    comparisonTable: {
      caption: "Value-Based vs. Search-Augmented RL in Era I",
      columns: ["Method", "Action Selection", "Sample Reuse", "Strengths"],
      rows: [
        ["Tabular Q-Learning", "argmax Q(s, a)", "Off-policy TD(0)", "Exact convergence in small discrete MDPs"],
        ["DQN (2015)", "argmax Q_theta(s, a)", "Replay Buffer + Target Net", "End-to-end pixels to actions (Atari)"],
        ["AlphaGo (2016)", "PUCT MCTS + Policy/Value CNNs", "30M SL + 30M self-play", "Superhuman strategic planning in Go"],
      ],
    },
    tryItPython: {
      title: "Compute a single PUCT MCTS step in NumPy",
      description: "Change c_puct or prior probabilities P to see how AlphaGo shifts between exploration and exploitation.",
      code: `import numpy as np

# Candidate Go moves at a board state
moves = ["D4 (Joseki)", "Q16 (Corner)", "Move 37 (Shoulder Hit)", "Pass"]
Q = np.array([0.52, 0.55, 0.48, -0.80])   # Backed-up win values
P = np.array([0.45, 0.40, 0.14,  0.01])   # Neural policy prior
N = np.array([40,   45,   4,     1])      # Visit counts so far
c_puct = 1.5

U = c_puct * P * np.sqrt(N.sum()) / (1 + N)
scores = Q + U
for m, q, u, s in zip(moves, Q, U, scores):
    print(f"{m:24s} | Q={q:+.3f}  U={u:+.3f}  PUCT={s:+.3f}")
print("\\nSelected next branch:", moves[int(np.argmax(scores))])`,
    },
    relatedPaperId: "alphago-2016",
    relatedExperimentId: "exp01_gridworld_qlearning",
    quiz: {
      id: "quiz-l1",
      question: "In Cliff Walking, why does SARSA earn a higher average training return than Q-Learning under epsilon-greedy exploration?",
      options: [
        "SARSA uses a larger learning rate alpha.",
        "SARSA is on-policy, so its TD target accounts for the risk of random exploratory steps falling off the cliff and routes safely away from the edge.",
        "Q-Learning cannot converge in deterministic environments.",
        "SARSA searches ahead with MCTS.",
      ],
      correctIndex: 1,
      explanation:
        "Q-Learning learns the cliff-hugging optimal greedy path (-13), so occasional random exploration drops it into the -100 cliff. On-policy SARSA learns the safer upper detour (-17) with far fewer falls.",
    },
  },
  {
    id: "l2-ppo-trust-regions",
    eraId: "era-1",
    order: 2,
    title: "Policy Gradients, GAE & PPO's Clipped Surrogate",
    durationMin: 11,
    summary:
      "Learn why naive policy gradients collapse, how GAE balances bias and variance, and why PPO's simple ratio clip powered a decade of RL and RLHF.",
    objectives: [
      "Derive the probability ratio r_t(theta) = pi_theta / pi_old.",
      "Trace when PPO's clip turns off gradients for A > 0 vs. A < 0.",
      "Connect PPO's Critic requirement directly to LLM post-training memory limits.",
    ],
    sections: [
      {
        heading: "1. Why Step Size Matters More in RL Than Supervised Learning",
        body: "In supervised learning, an oversized gradient step just nudges loss up for one batch on a fixed dataset. In RL, a bad policy update corrupts the data distribution collected in the *next* rollout—causing an unrecoverable death spiral. TRPO solved this via a second-order KL trust region, and PPO distilled the same guardrail into a 3-line first-order clip.",
      },
      {
        heading: "2. GAE(lambda): Taming Advantage Variance",
        body: "Replacing raw return R_t with Advantage A_t = Q(s_t, a_t) - V(s_t) subtracts a state baseline without biasing the policy gradient. Generalized Advantage Estimation exponentially weights multi-step TD residuals delta_t = r_t + gamma V(s_{t+1}) - V(s_t), letting one slider lambda in [0, 1] tune bias vs. variance.",
      },
    ],
    formula: {
      label: "PPO-Clip Objective & GAE Residual",
      latex:
        "\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\qquad \\hat{A}_t = \\sum_{l=0}^{\\infty} (\\gamma\\lambda)^l \\delta_{t+l}",
    },
    tryItPython: {
      title: "Inspect PPO Clipping Behavior Across Ratios",
      description: "Test positive vs. negative advantages and see exactly where the surrogate flattens (zero gradient).",
      code: `import numpy as np

eps = 0.2
ratios = np.linspace(0.6, 1.4, 9)
for adv in [1.0, -1.0]:
    print(f"=== Advantage A = {adv:+.1f} (clip eps={eps}) ===")
    for r in ratios:
        unclipped = r * adv
        clipped = np.clip(r, 1 - eps, 1 + eps) * adv
        obj = min(unclipped, clipped)
        grad_active = "YES" if unclipped <= clipped else "CLIPPED (grad=0)"
        print(f"  r={r:.2f} | unclipped={unclipped:+.2f} | obj={obj:+.2f} | grad: {grad_active}")`,
    },
    relatedPaperId: "ppo-2017",
    relatedExperimentId: "exp03_ppo_cartpole",
    quiz: {
      id: "quiz-l2",
      question: "What happens if an action has POSITIVE advantage (A > 0), and an update accidentally pushes r_t(theta) DOWN to 0.70 (below 1 - eps)?",
      options: [
        "Gradient is zeroed because r_t is outside [0.8, 1.2].",
        "Gradient remains ACTIVE because min(0.70 * A, 0.80 * A) = 0.70 * A, pulling the good action back up!",
        "The episode terminates immediately.",
        "Advantage flips sign to negative.",
      ],
      correctIndex: 1,
      explanation:
        "PPO's min() only clips overly *optimistic* moves in the direction of the advantage. Moving a good action downward stays unclipped so gradient descent immediately corrects it.",
    },
  },
  {
    id: "l3-alphazero-selfplay",
    eraId: "era-2",
    order: 3,
    title: "Tabula Rasa Self-Play: AlphaGo Zero & AlphaZero",
    durationMin: 12,
    summary:
      "See how deleting human data, rollouts, and separate networks turned MCTS + ResNet into a universal self-improving loop across Go, Chess, and Shogi.",
    objectives: [
      "Trace the 3-step self-play flywheel: MCTS policy improvement -> replay buffer -> neural distillation.",
      "Compare AlphaGo (2016) vs. AlphaGo Zero (2017) vs. AlphaZero (2018).",
      "Recognize why Dirichlet root noise is critical to self-play exploration.",
    ],
    sections: [
      {
        heading: "1. Search as a Policy Improvement Operator",
        body: "Given a neural network f_theta(s) = (p, v), running 800 MCTS simulations produces a visit-count policy pi that is strictly stronger than raw p. Training p_theta to predict pi via cross-entropy distills slow System-2 search into fast System-1 intuition. Next iteration, MCTS starts from that stronger intuition and discovers even deeper tactics.",
      },
      {
        heading: "2. The Bitter Lesson in Action",
        body: "AlphaGo Zero started from pure random weights and surpassed AlphaGo Lee (which trained on 30M human expert moves) in 36–40 hours, beating it 100–0 after 3 days. Removing human supervision removed the bias ceiling of human openings.",
      },
    ],
    formula: {
      label: "AlphaZero Self-Play Training Target",
      latex: "\\ell(\\theta) = (z - v_\\theta(s))^2 - \\boldsymbol{\\pi}^\\top \\log \\mathbf{p}_\\theta(s) + c\\|\\theta\\|^2",
    },
    comparisonTable: {
      caption: "From AlphaGo to AlphaZero: Progressive Simplification",
      columns: ["Design Choice", "AlphaGo (2016)", "AlphaGo Zero (2017)", "AlphaZero (2018)"],
      rows: [
        ["Human Game Data", "30M KGS moves", "Zero", "Zero"],
        ["Networks", "Separate SL, RL, Value, Rollout", "Single dual-head ResNet", "Single dual-head ResNet"],
        ["Fast Rollouts", "Yes (linear policy)", "Removed", "Removed"],
        ["Board Symmetries", "Go dihedral x8", "Go dihedral x8", "Removed (general to Chess/Shogi)"],
      ],
    },
    tryItPython: {
      title: "Simulate MCTS Temperature Sharpening & Cross-Entropy Distillation",
      description: "See how temperature tau controls exploration in opening plies vs. deterministic move choice later.",
      code: `import numpy as np

visits = np.array([12, 48, 85, 9, 4, 2, 0], dtype=float)
for tau in [1.0, 0.5, 0.15]:
    scaled = np.power(visits, 1.0 / tau)
    pi = scaled / scaled.sum()
    ent = -np.sum(pi[pi > 0] * np.log(pi[pi > 0]))
    print(f"tau={tau:4.2f} | pi={np.round(pi, 3)} | entropy={ent:.3f}")`,
    },
    relatedPaperId: "alphazero-2017",
    relatedExperimentId: "exp02_alphazero_connect4",
    quiz: {
      id: "quiz-l3",
      question: "Why does AlphaZero inject Dirichlet noise into root node priors P(s_0, a) during self-play?",
      options: [
        "To emulate noisy Atari pixels.",
        "To guarantee the agent explores diverse opening moves instead of replaying the exact same deterministic line every game.",
        "To regularize BatchNorm statistics.",
        "To handicap the white player in Chess.",
      ],
      correctIndex: 1,
      explanation:
        "Without root Dirichlet noise, self-play collapses into narrow repeated openings; injecting noise guarantees every plausible move is occasionally probed.",
    },
  },
  {
    id: "l4-muzero-world-models",
    eraId: "era-2",
    order: 4,
    title: "Planning Without Knowing the Rules: MuZero",
    durationMin: 10,
    summary:
      "Learn how MuZero replaced exact game simulators with a value-equivalent latent dynamics model (h, g, f) to conquer both board games and all 57 Atari games.",
    objectives: [
      "Separate MuZero's three networks: Representation h, Dynamics g, Prediction f.",
      "Explain why predicting (r, v, p) beats reconstructing future pixels.",
      "Understand MuZero Reanalyze's sample-efficiency leap (731% Atari median).",
    ],
    sections: [
      {
        heading: "1. Value-Equivalent Latent States",
        body: "AlphaZero needed a perfect copy of Go or Chess rules to step forward inside MCTS. MuZero asks: what is the *minimum* information a model needs to plan? Only the reward r^k, value v^k, and policy p^k! By rolling out a learned latent transition s^k = g(s^{k-1}, a^k) completely in hidden space, MuZero plans accurately without ever reconstructing a single Atari pixel.",
      },
      {
        heading: "2. Test-Time Compute Scaling With a Learned Model",
        body: "Even though MuZero trained in Go using ~0.1 seconds of search per move, giving its learned dynamics model 10 seconds at test time matched AlphaZero's *exact rules engine*—proving learned latent models can extrapolate deeper than their training horizon.",
      },
    ],
    formula: {
      label: "MuZero Three-Function Latent Recursion",
      latex: "s^0 = h_\\theta(o_{1:t}), \\qquad (r^k, s^k) = g_\\theta(s^{k-1}, a^k), \\qquad (\\mathbf{p}^k, v^k) = f_\\theta(s^k)",
    },
    tryItPython: {
      title: "Compute MuZero n-Step Bootstrapped Value Target",
      description: "Adjust n (real reward horizon) and gamma (0.997 in Atari) to see bootstrap weight decay.",
      code: `import numpy as np

rewards = np.array([0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0])
gamma = 0.997
v_bootstrap = 8.5  # Search value estimate at t + n

for n in [1, 3, 5, 10]:
    disc = gamma ** np.arange(n)
    z_t = float(np.sum(disc * rewards[:n]) + (gamma ** n) * v_bootstrap)
    print(f"n={n:2d} | real_return={np.sum(disc*rewards[:n]):.3f} | bootstrap_wt={gamma**n:.3f} | z_t={z_t:.3f}")`,
    },
    relatedPaperId: "muzero-2020",
    relatedExperimentId: "exp02_alphazero_connect4",
    quiz: {
      id: "quiz-l4",
      question: "How does MuZero Reanalyze achieve 731% median Atari score at 200M frames?",
      options: [
        "It collects 10x more real environment frames.",
        "It revisits stored replay trajectories and re-runs MCTS with the latest network parameters to generate fresher policy/value targets without extra environment steps.",
        "It imports human gameplay demonstrations from YouTube.",
        "It switches from MCTS to tabular Q-learning.",
      ],
      correctIndex: 1,
      explanation:
        "Reanalyze trades cheap GPU compute for expensive environment interactions by continuously upgrading old replay targets with newer MCTS searches.",
    },
  },
  {
    id: "l5-rlhf-instructgpt-prm",
    eraId: "era-3",
    order: 5,
    title: "The RLHF Pipeline: InstructGPT, Reward Hacking & Process Supervision",
    durationMin: 13,
    summary:
      "Follow RL's leap into Large Language Models: Bradley-Terry reward modeling, KL-anchored PPO, and why step-level PRMs outclassed Outcome Reward Models.",
    objectives: [
      "Walk through the 3 stages of InstructGPT: SFT -> Bradley-Terry RM -> PPO-ptx.",
      "Diagnose reward hacking (Goodhart's Law) when optimizing a learned neural proxy.",
      "Contrast Outcome (ORM) vs. Process (PRM) verification on multi-step math.",
    ],
    sections: [
      {
        heading: "1. Translating Human Comparisons Into Scalar Rewards",
        body: "Unlike Go, there is no win/loss simulator for 'write a clear explanation of quantum entanglement'. Christiano et al. (2017) and InstructGPT (2022) solved this by asking raters to rank pairs of outputs (y_w > y_l) and fitting a scalar reward network r_phi under the Bradley-Terry model: P(y_w > y_l) = sigmoid(r_phi(x, y_w) - r_phi(x, y_l)).",
      },
      {
        heading: "2. Why RLHF Hit a Reasoning Ceiling",
        body: "Because r_phi is a finite neural approximation of human taste, strong PPO updates inevitably hack it (verbosity bias, sycophancy, confident hallucinations). Lightman et al. (2023) proved that supervising *every reasoning step* (PRM800K) boosted MATH-500 Best-of-1,860 from 72.4% (ORM) to 78.2%—yet labeling 800,000 steps by hand couldn't scale indefinitely.",
      },
    ],
    formula: {
      label: "Bradley-Terry Preference Likelihood",
      latex: "\\mathcal{L}_{\\text{RM}}(\\phi) = -\\mathbb{E}_{(x, y_w, y_l)}\\Big[ \\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big) \\Big]",
    },
    tryItPython: {
      title: "Compare ORM vs. Product-Aggregated PRM on a Flawed Proof",
      description: "Watch how one subtle algebra mistake (step 4 = 0.08) collapses the PRM product score while mean score hides it.",
      code: `import numpy as np

step_probs_valid = np.array([0.96, 0.94, 0.91, 0.95, 0.93])
step_probs_flawed = np.array([0.97, 0.96, 0.95, 0.08, 0.94]) # 1 fatal step!

for name, s in [("Valid proof ", step_probs_valid), ("Flawed proof", step_probs_flawed)]:
    print(f"{name} | Mean={s.mean():.3f} | Min={s.min():.3f} | PRM Product={np.prod(s):.4f}")`,
    },
    relatedPaperId: "instructgpt-2022",
    relatedExperimentId: "exp06_parallel_test_time_search",
    quiz: {
      id: "quiz-l5",
      question: "What did InstructGPT's headline 1.3B vs. 175B evaluation demonstrate?",
      options: [
        "1.3B models memorize more facts than 175B models.",
        "Post-training RLHF alignment dramatically changes instruction-following utility, allowing a 100x smaller aligned model to beat an unaligned 175B base model in human preference.",
        "Pretraining is unnecessary if you have 33k prompts.",
        "PPO uses fewer GPUs than SFT.",
      ],
      correctIndex: 1,
      explanation:
        "Next-token pretraining learns broad capability, but RLHF unlocks steerability and user intent alignment—producing an ~100x effective parameter leverage on instruction-following prompts.",
    },
  },
  {
    id: "l6-dpo-and-limits",
    eraId: "era-3",
    order: 6,
    title: "Direct Preference Optimization (DPO) & The On-Policy Debate",
    durationMin: 11,
    summary:
      "Derive DPO's closed-form collapse of RLHF into binary cross-entropy, run it on an RTX 5090 with LoRA, and understand why offline preference pairs still needed online RLVR.",
    objectives: [
      "Derive how Z(x) cancels in DPO's Bradley-Terry substitution.",
      "Interpret DPO's implicit reward margin beta * [log(pi/pi_ref)_w - log(pi/pi_ref)_l].",
      "Explain why offline DPO underperforms online RL on long multi-step reasoning.",
    ],
    sections: [
      {
        heading: "1. Your Language Model Is Secretly a Reward Model",
        body: "Rafailov et al. (2023) solved the KL-constrained RLHF objective analytically, proving the optimal reward equals beta * log(pi*(y|x)/pi_ref(y|x)) + beta * log Z(x). Plugging this into Bradley-Terry cancels Z(x), turning the 4-model PPO RLHF pipeline into a single supervised classification step.",
      },
      {
        heading: "2. Why Offline DPO Wasn't Enough for DeepSeek-R1",
        body: "DPO is unbeatable for quick single-GPU stylistic/chat alignment (with LoRA, you hold just *one* base model in RTX 5090 VRAM!). However, because DPO never samples fresh completions from the improving policy, it cannot discover novel reasoning strategies or recover from out-of-distribution mistakes during long chains of thought.",
      },
    ],
    formula: {
      label: "DPO Gradient Weighting (Self-Adjusting Hard-Pair Focus)",
      latex:
        "\\nabla_\\theta \\mathcal{L}_{\\text{DPO}} = -\\beta\\, \\mathbb{E}\\Big[ \\underbrace{\\sigma(\\hat{r}_l - \\hat{r}_w)}_{\\text{higher when misranked}} \\big(\\nabla_\\theta \\log \\pi_\\theta(y_w|x) - \\nabla_\\theta \\log \\pi_\\theta(y_l|x)\\big) \\Big]",
    },
    tryItPython: {
      title: "Run 5 Steps of Exact DPO Gradient Descent on Log-Probabilities",
      description: "Adjust beta and watch the implicit reward margin separate chosen vs. rejected responses.",
      code: `import numpy as np

beta = 0.2
lr = 0.5
logp_ref_w, logp_ref_l = -2.1, -1.9   # Ref initially slightly prefers loser!
logp_w, logp_l = logp_ref_w, logp_ref_l

for step in range(1, 7):
    rw = beta * (logp_w - logp_ref_w)
    rl = beta * (logp_l - logp_ref_l)
    margin = rw - rl
    prob_w = 1.0 / (1.0 + np.exp(-margin))
    loss = -np.log(prob_w)
    weight = 1.0 - prob_w  # sigma(rl - rw)
    print(f"step {step} | loss={loss:.4f} | margin={margin:+.4f} | grad_weight={weight:.3f}")
    logp_w += lr * beta * weight
    logp_l -= lr * beta * weight`,
    },
    relatedPaperId: "dpo-2023",
    relatedExperimentId: "exp04_dpo_preference",
    quiz: {
      id: "quiz-l6",
      question: "Why does LoRA-based DPO use roughly half the GPU VRAM of full-parameter DPO on an RTX 5090?",
      options: [
        "LoRA deletes the tokenizer.",
        "With PEFT LoRA adapters, the frozen base weights serve as pi_ref simply by temporarily disabling the adapter—avoiding a second copy of the full model in VRAM.",
        "LoRA removes the beta hyperparameter.",
        "DPO only updates the final linear layer.",
      ],
      correctIndex: 1,
      explanation:
        "Disabling LoRA adapters during the reference forward pass gives exact log pi_ref(y|x) using zero extra base-weight memory—letting 7B bf16 or 14B QLoRA DPO fit comfortably inside 32 GB.",
    },
  },
  {
    id: "l7-grpo-rlvr-r1",
    eraId: "era-4",
    order: 7,
    title: "Critic-Free Reasoning RL: GRPO, RLVR & DeepSeek-R1",
    durationMin: 14,
    summary:
      "See how replacing learned reward models with deterministic verifiable rewards (RLVR) and dropping PPO's Critic via GRPO unlocked emergent reasoning and the 'Aha Moment'.",
    objectives: [
      "Compute group-relative advantages A_hat_i for a batch of G = 8 rollouts.",
      "Explain why verifiable binary rewards (math/unit tests) cure RLHF reward hacking.",
      "Trace DeepSeek-R1's 4-stage pipeline vs. pure RL DeepSeek-R1-Zero.",
    ],
    sections: [
      {
        heading: "1. The Return of Grounded Rewards (RLVR)",
        body: "AlphaGo never suffered reward hacking because Go's rules objectively declare a winner. RLHF broke that guarantee by substituting a fallible neural reward model. In 2024–2025, OpenAI o1, Tulu 3 (RLVR), and DeepSeek-R1 swung the pendulum *back* to verifiable ground-truth rewards: exact mathematical equivalence, compiler/unit-test pass rates, and structured format checks.",
      },
      {
        heading: "2. Why GRPO Made Online RL Practical Everywhere",
        body: "Instead of training a giant neural Critic V_psi(s) alongside the policy, GRPO samples G completions per prompt and normalizes their rewards inside the group. That single trick slashed ~50% of training memory—turning 1.5B–7B reasoning RL into a desktop RTX 5090 weekend experiment!",
      },
    ],
    formula: {
      label: "GRPO Group Advantage & Schulman k3 KL Estimator",
      latex:
        "\\hat{A}_i = \\frac{r_i - \\mu_G}{\\sigma_G + \\epsilon}, \\qquad \\mathbb{D}_{\\text{KL}}^{(k_3)} = \\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - \\log\\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - 1 \\ge 0",
    },
    tryItPython: {
      title: "Compute GRPO Group Advantages & Spot Zero-Variance Waste",
      description: "Edit the binary reward vector for G=8 rollouts to see how group spread gates the gradient signal.",
      code: `import numpy as np

groups = {
    "Balanced (4/8 right)":   np.array([1, 1, 1, 1, 0, 0, 0, 0], float),
    "Hard (1/8 right)":       np.array([1, 0, 0, 0, 0, 0, 0, 0], float),
    "All fail (0/8 right)":   np.array([0, 0, 0, 0, 0, 0, 0, 0], float),
}
for name, r in groups.items():
    adv = (r - r.mean()) / (r.std() + 1e-8)
    print(f"{name:22s} | std={r.std():.3f} | A_hat={np.round(adv, 2)}")`,
    },
    relatedPaperId: "deepseek-r1-2025",
    relatedExperimentId: "exp05_grpo_dapo_verifiable_math",
    quiz: {
      id: "quiz-l7",
      question: "Why did DeepSeek-R1 add a small cold-start SFT stage before RL rather than shipping DeepSeek-R1-Zero directly?",
      options: [
        "R1-Zero couldn't solve AIME math problems.",
        "Pure RL R1-Zero had strong reasoning (71% AIME) but suffered poor readability and language mixing; cold-start SFT stabilized clean formatting and accelerated convergence to 79.8% AIME.",
        "SFT is mathematically required to run GRPO.",
        "Cold-start SFT removed the need for verifiable rewards.",
      ],
      correctIndex: 1,
      explanation:
        "R1-Zero proved pure RL induces reasoning from scratch, while a few thousand curated cold-start CoT examples cured readability/language-mixing issues and lifted final performance.",
    },
  },
  {
    id: "l8-dapo-drgrpo-gspo",
    eraId: "era-4",
    order: 8,
    title: "Post-GRPO Surgery: DAPO, Dr. GRPO & GSPO",
    durationMin: 12,
    summary:
      "Dissect the exact mathematical biases inside vanilla GRPO that 2025 frontier labs fixed—Clip-Higher, Dynamic Sampling, unbiased token normalization, and MoE sequence ratios.",
    objectives: [
      "Prove why GRPO's 1/|o_i| term lengthens WRONG answers and how Dr. GRPO / DAPO fix it.",
      "Explain why Clip-Higher (eps_high = 0.28) prevents entropy collapse on forking tokens.",
      "Understand GSPO's sequence-level geometric-mean ratio for Mixture-of-Experts RL.",
    ],
    sections: [
      {
        heading: "1. Two Hidden Biases in Vanilla GRPO",
        body: "Liu et al. (Dr. GRPO) and Yu et al. (DAPO) spotted two subtle artifacts in GRPO's Equation 3: (a) dividing each completion's loss by its own length |o_i| reduces per-token penalties on long incorrect chains, causing wrong answers to bloat (~2,000 tokens vs. ~950 unbiased); (b) dividing by group std over-weights extreme easy/hard prompts (where std is tiny) relative to medium prompts.",
      },
      {
        heading: "2. Clip-Higher & GSPO for Production Scale",
        body: "When an exploration token ('Wait,', 'Let's check') starts at low probability p = 0.02, symmetric clipping (1 + 0.2 = 1.2x) barely lets it budge to 0.024—starving exploration and collapsing policy entropy. Raising eps_high to 0.28 (DAPO) preserves entropy. Meanwhile, for sparse MoE models, Qwen's GSPO replaces noisy per-token ratios with a single length-normalized geometric-mean sequence ratio s_i(theta).",
      },
    ],
    formula: {
      label: "DAPO Token-Level Loss vs. Dr. GRPO Unbiased Estimator",
      latex:
        "\\text{DAPO: } \\frac{1}{\\sum_{i=1}^G |o_i|} \\sum_{i,t} L_{i,t}^{\\text{clip}(0.20, 0.28)} \\qquad\\text{vs.}\\qquad \\text{Dr. GRPO: } \\frac{1}{G \\cdot L_{\\max}} \\sum_{i,t} L_{i,t}(r_i - \\mu_G)",
    },
    tryItPython: {
      title: "Measure Vanilla GRPO's Per-Token Penalty Dilution on Long Wrong Answers",
      description: "Compare per-token gradient weight on a 100-token wrong answer vs. a 2,000-token rambling wrong answer.",
      code: `import numpy as np

lengths = np.array([100, 500, 2000], float)
adv = -1.0  # All three responses are wrong!
L_max = 2048.0

print("Wrong response length | GRPO per-token wt (1/|o_i|) | Dr.GRPO wt (1/L_max)")
for L in lengths:
    w_grpo = abs(adv) / L
    w_dr   = abs(adv) / L_max
    print(f"  {int(L):4d} tokens        | {w_grpo:.6f} ({2000/L:4.1f}x vs 2000) | {w_dr:.6f} (uniform!)")`,
    },
    relatedPaperId: "dapo-drgrpo-gspo-2025",
    relatedExperimentId: "exp05_grpo_dapo_verifiable_math",
    quiz: {
      id: "quiz-l8",
      question: "Why did Qwen's GSPO switch from per-token importance ratios to a length-normalized sequence-level importance ratio?",
      options: [
        "Token ratios cannot be computed on GPUs.",
        "In MoE architectures, small updates change expert routing on individual tokens causing erratic per-token ratio spikes; sequence-level ratios match sequence-level rewards and stabilize MoE RL.",
        "GSPO removes the need to tokenize inputs.",
        "Sequence ratios eliminate the need for any verifier.",
      ],
      correctIndex: 1,
      explanation:
        "GSPO aligns importance-sampling granularity with sequence-level verifiable rewards via the geometric mean of token ratios, eliminating MoE routing jitter.",
    },
  },
  {
    id: "l9-alphaproof-alphaevolve",
    eraId: "era-5",
    order: 9,
    title: "Unhackable Verifiers: AlphaProof (Lean 4) & AlphaEvolve",
    durationMin: 12,
    summary:
      "Explore how DeepMind reunited AlphaZero tree search with LLM priors inside Lean 4 (IMO 2024 Silver) and automated code evolution (breaking a 56-year matrix-multiplication record).",
    objectives: [
      "Explain how Lean 4 gives AlphaProof an unhackable ground-truth reward kernel.",
      "Understand Test-Time Reinforcement Learning (TTRL) on hard unseen theorems.",
      "Trace AlphaEvolve's evolutionary diff loop across math and Google infrastructure.",
    ],
    sections: [
      {
        heading: "1. AlphaProof: AlphaZero Reborn Inside a Theorem Prover",
        body: "Every tactic applied in Lean 4 transforms a formal proof state deterministically, and Lean's kernel certifies immediately when all subgoals close. AlphaProof paired Gemini priors with AlphaZero MCTS and Test-Time RL—cracking IMO 2024 Problem 6 (solved by only 5 of 609 humans) for 28/42 Silver.",
      },
      {
        heading: "2. AlphaEvolve: Code as the Universal Action Space",
        body: "AlphaEvolve extended automated discovery beyond formal math to arbitrary executable programs: an ensemble of Gemini models mutates candidate algorithms stored in an evolutionary database, scored by deterministic evaluators. It broke Strassen's 1969 record for 4x4 complex matrix multiplication (48 vs. 49 scalar mults), raised the 11D kissing number lower bound to 593, and sped up Borg scheduling and TPU arithmetic circuits.",
      },
    ],
    formula: {
      label: "Evolutionary & Formal Verification Search Objective",
      latex: "p^* = \\arg\\max_{p \\in \\mathcal{P}_{\\text{code}}} \\mathcal{V}_{\\text{exec}}(p) \\quad \\text{subject to } \\text{Correct}(p) = 1",
    },
    tryItPython: {
      title: "Toy AlphaEvolve Loop: Evolving Polynomial Approximations With an Exact Evaluator",
      description: "Watch an evolutionary mutation + deterministic verifier loop discover lower-error coefficients.",
      code: `import numpy as np

rng = np.random.default_rng(7)
x = np.linspace(-1, 1, 200)
target = np.sin(np.pi * x)

def evaluate(coeffs):
    pred = np.polyval(coeffs, x)
    return -float(np.mean((pred - target) ** 2))  # Higher is better

best = np.zeros(6)
best_score = evaluate(best)
for gen in range(1, 201):
    cand = best + rng.normal(0, 0.15 * (0.985 ** gen), size=best.shape)
    score = evaluate(cand)
    if score > best_score:
        best, best_score = cand, score
    if gen in (1, 25, 75, 200):
        print(f"gen {gen:3d} | MSE = {-best_score:.6f}")`,
    },
    relatedPaperId: "alphaproof-alphaevolve-2025",
    relatedExperimentId: "exp06_parallel_test_time_search",
    quiz: {
      id: "quiz-l9",
      question: "What fundamental property do AlphaGo, AlphaProof, and AlphaEvolve all share?",
      options: [
        "They all train exclusively on human text completions.",
        "They all couple neural generation/priors with search against an exact, unhackable verifier (game rules, Lean 4 kernel, or automated code evaluator).",
        "They all use tabular Q-tables.",
        "They require zero test-time compute.",
      ],
      correctIndex: 1,
      explanation:
        "Across all three systems, exact verification lets compute scale indefinitely without succumbing to Goodhart's Law / reward hacking.",
    },
  },
  {
    id: "l10-deep-think-era-of-experience",
    eraId: "era-5",
    order: 10,
    title: "Parallel Test-Time RL: Gemini Deep Think & The Era of Experience",
    durationMin: 12,
    summary:
      "Close the decade-long arc from AlphaGo (2016) to Gemini Deep Think (IMO 2025 Gold 35/42, ICPC 10/12) and Silver & Sutton's vision of experiential RL agents.",
    objectives: [
      "Contrast sequential chain-of-thought (o1/R1) with parallel hypothesis synthesis (Deep Think).",
      "Compare IMO 2024 (AlphaProof, Lean 4, 3 days) vs. IMO 2025 (Deep Think, natural language, 4.5h Gold).",
      "Articulate the four pillars of Silver & Sutton's Era of Experience (2025).",
    ],
    sections: [
      {
        heading: "1. Parallel Thinking: Turning One MoE Into a Coordinated Reasoning Swarm",
        body: "Sequential CoT models explore one long linear thread—if an early lemma takes a dead-end path, the whole trace pays the token tax. Gemini 2.5 & 3 Deep Think apply multi-step RL to teach the model *how to branch in parallel*: generating competing hypotheses simultaneously, cross-critiquing, executing terminal tests (for ICPC coding), and synthesizing the strongest proof. That leap delivered an officially certified 35/42 Gold Medal at IMO 2025 in pure natural language within 4.5 hours.",
      },
      {
        heading: "2. Completing the Circle: Welcome to the Era of Experience",
        body: "Ten years after AlphaGo, David Silver and Richard Sutton framed modern AI's inflection point: the Era of Human Data (imitation pretraining + human-preference RLHF) is giving way to the **Era of Experience**, where autonomous agents inhabit continuous experience streams, act through tools and code, and learn from grounded real-world rewards beyond human ceilings.",
      },
    ],
    formula: {
      label: "Parallel Hypothesis Synthesis Gain (Upper Bound)",
      latex: "P(\\text{solve with } N \\text{ parallel branches}) = 1 - (1 - p_1)^N \\;\\xrightarrow{\\text{+ cross-revision}}\\; > 1 - (1 - p_1)^N",
    },
    tryItPython: {
      title: "Calculate Parallel Pass@N Scaling Curves",
      description: "See how even a modest single-pass probability p1 = 0.15 climbs dramatically with parallel branches + verification.",
      code: `import numpy as np

for p1 in [0.10, 0.25, 0.45]:
    vals = [1.0 - (1.0 - p1) ** n for n in [1, 4, 8, 16, 32]]
    row = "  ".join(f"N={n:2d}:{v*100:5.1f}%" for n, v in zip([1, 4, 8, 16, 32], vals))
    print(f"p1={p1:.2f} -> {row}")`,
    },
    relatedPaperId: "gemini-deep-think-2025",
    relatedExperimentId: "exp06_parallel_test_time_search",
    quiz: {
      id: "quiz-l10",
      question: "Which of the following is NOT one of the four pillars in Silver & Sutton's 'Welcome to the Era of Experience' (2025)?",
      options: [
        "Continuous streams of experience rather than stateless isolated turns.",
        "Autonomous action through digital tools, code execution, and environments.",
        "Grounded rewards tied to measurable environment outcomes.",
        "Replacing all reinforcement learning with larger static supervised web scrapes.",
      ],
      correctIndex: 3,
      explanation:
        "Silver & Sutton argue precisely the opposite: static human-generated web scrapes are hitting a data wall, making experiential RL with grounded rewards essential to surpass human knowledge.",
    },
  },
];
