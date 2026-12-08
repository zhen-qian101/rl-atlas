export type EraId = "era-1" | "era-2" | "era-3" | "era-4" | "era-5";

export interface PaperSection {
  id: string;
  sectionRef: string;
  heading: string;
  excerpt: string;
  annotation: string;
  keyTakeaways: string[];
}

export interface EquationAnatomy {
  title: string;
  latex: string;
  intuition: string;
  terms: { symbol: string; meaning: string }[];
}

export interface PaperTable {
  caption: string;
  sourceRef: string;
  columns: string[];
  rows: string[][];
  highlightRow?: number;
}

export interface BarChartData {
  title: string;
  sourceRef: string;
  unit: string;
  items: { label: string; value: number; note?: string; accent?: boolean }[];
}

export interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
}

export interface PaperGuide {
  id: string;
  eraId: EraId;
  year: number;
  shortTitle: string;
  title: string;
  authors: string;
  venue: string;
  url: string;
  readingMinutes: number;
  oneLineThesis: string;
  sections: PaperSection[];
  equations: EquationAnatomy[];
  tables: PaperTable[];
  chart?: BarChartData;
  quiz: QuizQuestion;
}

export const PAPERS: PaperGuide[] = [
  {
    id: "alphago-2016",
    eraId: "era-1",
    year: 2016,
    shortTitle: "AlphaGo",
    title: "Mastering the game of Go with deep neural networks and tree search",
    authors: "David Silver, Aja Huang, Chris J. Maddison, Arthur Guez, et al. (DeepMind)",
    venue: "Nature 529, 484–489 (2016)",
    url: "https://doi.org/10.1038/nature16961",
    readingMinutes: 12,
    oneLineThesis:
      "Tamed Go's ~10^170 search space by pairing deep policy and value neural networks with asynchronous PUCT Monte Carlo Tree Search.",
    sections: [
      {
        id: "ag-s1",
        sectionRef: "Section 1 · Supervised & RL Policy Networks",
        heading: "Bootstrapping intuition from 30M human moves, then sharpening via self-play",
        excerpt:
          "We first train a 13-layer SL policy network directly from 30 million expert KGS positions (57.0% move accuracy), then initialize an RL policy network from it and improve it via policy gradient self-play against randomly selected prior iterations.",
        annotation:
          "Crucial architectural insight: the RL policy network beat the SL network in >80% of raw games without search, yet AlphaGo's MCTS actually used the SL policy priors inside the tree because the SL distribution stayed broader (higher entropy), whereas the RL policy peaked sharply on a single move.",
        keyTakeaways: [
          "Sampling past opponents from a checkpoint pool stabilized self-play and prevented overfitting to one deterministic opponent.",
          "A tiny linear fast-rollout policy (24.2% accuracy at 2 us/move) gave rapid Monte Carlo leaf rollouts alongside the neural value head.",
        ],
      },
      {
        id: "ag-s2",
        sectionRef: "Section 2 · Value Network & Overfitting Fix",
        heading: "Preventing value-head memorization via one sample per self-play game",
        excerpt:
          "When trained naively on consecutive positions from full games, the value network severely overfit because successive board states differ by only one stone while sharing the same win/loss label. Generating 30 million distinct positions—each sampled from a separate self-play game—eliminated overfitting.",
        annotation:
          "This exact i.i.d. correlation trap reappears later in LLM RLHF reward-model training (where multiple completions from one prompt share context and must be batched carefully).",
        keyTakeaways: [
          "Decorrelating training samples across episodes is vital whenever terminal rewards are sparse.",
          "Blending neural leaf value v_theta(s_L) with rollout outcome z_L (lambda = 0.5) beat either signal alone.",
        ],
      },
      {
        id: "ag-s3",
        sectionRef: "Section 3 · Asynchronous PUCT MCTS",
        heading: "Narrowing breadth with policy priors, shortening depth with value evaluation",
        excerpt:
          "AlphaGo selects actions inside the search tree by maximizing action-value Q(s, a) plus an exploration bonus proportional to prior probability P(s, a) that decays with visit count N(s, a).",
        annotation:
          "Notice the enduring pattern: neural networks provide fast System-1 priors and evaluations, while tree search acts as System-2 test-time compute—the exact conceptual ancestor of AlphaProof and Gemini Deep Think.",
        keyTakeaways: [
          "Search reduces effective branching from ~250 legal moves to a handful of plausible candidates.",
          "Defeated Fan Hui 5–0 (Oct 2015) and Lee Sedol 4–1 (Mar 2016), including Game 2 Move 37.",
        ],
      },
    ],
    equations: [
      {
        title: "PUCT Tree Selection Rule",
        latex:
          "a_t = \\arg\\max_{a} \\left( Q(s_t, a) + c_{\\text{puct}} P(s_t, a) \\frac{\\sqrt{\\sum_b N(s_t, b)}}{1 + N(s_t, a)} \\right)",
        intuition:
          "Balances exploiting moves with high observed win-rate Q against exploring promising prior moves P that have rarely been visited.",
        terms: [
          { symbol: "Q(s_t, a)", meaning: "Mean backed-up value estimate of taking action a in state s_t" },
          { symbol: "P(s_t, a)", meaning: "Prior probability predicted by the policy neural network" },
          { symbol: "N(s_t, a)", meaning: "Number of times edge (s_t, a) has been traversed during search" },
          { symbol: "c_puct", meaning: "Exploration constant controlling breadth vs. depth of tree search" },
        ],
      },
    ],
    tables: [
      {
        caption: "AlphaGo Network Components & Latency/Accuracy Profile",
        sourceRef: "Silver et al., Nature 2016 (Section 1–2)",
        columns: ["Component", "Architecture", "Training Signal", "Role in Search"],
        rows: [
          ["SL Policy p_sigma", "13-layer CNN (48 input planes)", "30M KGS expert moves (57.0% acc)", "MCTS prior P(s, a)"],
          ["Fast Rollout p_pi", "Linear softmax on local patterns", "KGS human games (24.2% acc, 2 us)", "Rapid leaf-to-end simulation"],
          ["RL Policy p_rho", "13-layer CNN initialized from p_sigma", "REINFORCE self-play (>80% vs SL)", "Generates 30M self-play games"],
          ["Value Net v_theta", "13-layer CNN + scalar tanh head", "30M single-state self-play outcomes", "Leaf evaluation blended with rollout"],
        ],
        highlightRow: 3,
      },
    ],
    chart: {
      title: "AlphaGo Elo Trajectory (Nature 2016 & 2017 Benchmarks)",
      sourceRef: "Silver et al., Nature 2016 / 2017",
      unit: "Elo",
      items: [
        { label: "Crazy Stone (2015 MCTS)", value: 1929 },
        { label: "AlphaGo Fan (2015)", value: 3144 },
        { label: "AlphaGo Lee (2016)", value: 3739 },
        { label: "AlphaGo Master (2017)", value: 4858 },
        { label: "AlphaGo Zero 40-day (2017)", value: 5185, accent: true },
      ],
    },
    quiz: {
      id: "quiz-alphago",
      question:
        "Why did AlphaGo's MCTS plug the Supervised Learning (SL) policy network into PUCT priors instead of the stronger RL policy network?",
      options: [
        "The SL policy was smaller and faster on GPUs.",
        "The SL policy maintained broader move diversity across plausible candidate lines, whereas the RL policy collapsed onto narrow single-move peaks.",
        "The RL policy could not output legal move probabilities.",
        "Human moves were legally required by Go tournament rules.",
      ],
      correctIndex: 1,
      explanation:
        "Although the RL policy played stronger raw moves without search, its sharp low-entropy distribution starved MCTS of alternative candidate branches; the broader SL policy gave MCTS richer exploration priors.",
    },
  },
  {
    id: "ppo-2017",
    eraId: "era-1",
    year: 2017,
    shortTitle: "PPO",
    title: "Proximal Policy Optimization Algorithms",
    authors: "John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov (OpenAI)",
    venue: "arXiv:1707.06347 (2017)",
    url: "https://arxiv.org/abs/1707.06347",
    readingMinutes: 10,
    oneLineThesis:
      "Replaced TRPO's expensive second-order Fisher-vector trust region with a simple first-order clipped probability-ratio surrogate objective that scaled from robotics to RLHF.",
    sections: [
      {
        id: "ppo-s1",
        sectionRef: "Section 3 · Clipped Surrogate Objective",
        heading: "A pessimistic lower bound that stops destructive policy jumps",
        excerpt:
          "Let r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t) denote the probability ratio. Taking the minimum of the unclipped and clipped objectives forms a lower bound on the unclipped objective, removing the incentive to move r_t outside [1 - eps, 1 + eps].",
        annotation:
          "Notice the asymmetry of min(): if an action had positive advantage (A > 0) and ratio exceeds 1 + eps, the gradient becomes strictly zero; if the ratio moved *down* below 1 - eps (the wrong way), gradient still flows to pull it back! The clip only halts overly optimistic updates.",
        keyTakeaways: [
          "Allows multiple epochs of minibatch SGD per collected rollout batch—dramatically improving sample efficiency over vanilla REINFORCE / A2C.",
          "Requires only first-order backpropagation, making it trivially compatible with giant Transformers in LLM RLHF.",
        ],
      },
      {
        id: "ppo-s2",
        sectionRef: "Section 5 · Generalized Advantage Estimation & Critic Coupling",
        heading: "Bias-variance control via GAE(lambda) and shared actor-critic loss",
        excerpt:
          "PPO combines the clipped policy surrogate with a squared-error value-function loss and an entropy bonus to encourage sufficient exploration.",
        annotation:
          "This exact Actor-Critic architecture is what made PPO memory-heavy for 70B+ LLMs (needing a separate Critic network of equal size)—the direct motivation for DeepSeek's critic-free GRPO seven years later.",
        keyTakeaways: [
          "GAE(gamma=0.99, lambda=0.95) smoothly interpolates between low-variance 1-step TD and unbiased Monte Carlo returns.",
          "Monitoring approximate KL divergence lets practitioners trigger early stopping when a minibatch drifts too far.",
        ],
      },
    ],
    equations: [
      {
        title: "PPO-Clip Surrogate Objective",
        latex:
          "L^{\\text{CLIP}}(\\theta) = \\hat{\\mathbb{E}}_t \\left[ \\min\\Big( r_t(\\theta)\\hat{A}_t,\\; \\operatorname{clip}\\big(r_t(\\theta), 1-\\varepsilon, 1+\\varepsilon\\big)\\hat{A}_t \\Big) \\right]",
        intuition:
          "Pushes good actions up and bad actions down, but zeroes out the gradient once the new policy diverges more than +/- epsilon from the rollout policy.",
        terms: [
          { symbol: "r_t(theta)", meaning: "Importance sampling ratio pi_theta(a_t|s_t) / pi_old(a_t|s_t)" },
          { symbol: "A_hat_t", meaning: "Generalized Advantage Estimate (GAE): how much better a_t was than V(s_t)" },
          { symbol: "epsilon", meaning: "Trust-region clip width (typically 0.2 in control and LLM post-training)" },
        ],
      },
    ],
    tables: [
      {
        caption: "Evolution of Policy Gradient Trust-Region Methods",
        sourceRef: "Schulman et al., 2015 & 2017",
        columns: ["Algorithm", "Update Mechanism", "Implementation Complexity", "LLM Post-Training Fit"],
        rows: [
          ["REINFORCE (1992)", "Unconstrained 1-epoch log-prob gradient", "Minimal", "High variance; 1 step per rollout"],
          ["TRPO (2015)", "Hard KL constraint via conjugate gradient + Hessian", "High (2nd-order)", "Impractical at billion-param scale"],
          ["PPO-Clip (2017)", "First-order ratio clipping in [1-eps, 1+eps]", "Low (standard Adam)", "Powers InstructGPT & RLHF; heavy 4-model VRAM"],
        ],
        highlightRow: 2,
      },
    ],
    quiz: {
      id: "quiz-ppo",
      question:
        "In PPO-Clip with epsilon = 0.2, suppose a token has negative advantage (A < 0) and its probability ratio r_t(theta) drops to 0.72. What is the policy gradient contribution of that token?",
      options: [
        "Large negative gradient pushing the probability down even further.",
        "Zero—the lower clip boundary (1 - 0.2 = 0.80) activates and caps further downward pressure.",
        "Positive gradient restoring the ratio back to 1.0.",
        "Undefined unless a KL penalty is added.",
      ],
      correctIndex: 1,
      explanation:
        "For A < 0, clip(0.72, 0.8, 1.2) * A = 0.8 * A is *less* (more negative) than 0.72 * A, so min() selects the constant clipped term 0.8 * A, whose gradient with respect to theta is strictly zero.",
    },
  },
  {
    id: "alphazero-2017",
    eraId: "era-2",
    year: 2017,
    shortTitle: "AlphaGo Zero & AlphaZero",
    title: "Mastering Go, Chess, and Shogi without Human Knowledge via Tabula Rasa Self-Play",
    authors: "David Silver, Julian Schrittwieser, Karen Simonyan, Ioannis Antonoglou, et al. (DeepMind)",
    venue: "Nature 550 (2017) & Science 362 / arXiv:1712.01815 (2018)",
    url: "https://arxiv.org/abs/1712.01815",
    readingMinutes: 12,
    oneLineThesis:
      "Removed every shred of human game knowledge and domain engineering: MCTS serves as a general policy-improvement operator distilled iteratively back into a single dual-head ResNet.",
    sections: [
      {
        id: "az-s1",
        sectionRef: "Nature 2017 · Four Deletions from AlphaGo",
        heading: "Less human knowledge yielded stronger play—the ultimate Bitter Lesson proof",
        excerpt:
          "AlphaGo Zero trains solely from self-play starting from random play: no human games, no handcrafted board features beyond stone history, no Monte Carlo rollouts, and a single residual network with dual policy and value heads.",
        annotation:
          "Within 3 days (4.9M self-play games), AlphaGo Zero beat AlphaGo Lee 100–0. After 40 days (29M games, 40-block ResNet), it reached 5,185 Elo and defeated AlphaGo Master 89–11—rediscovering centuries of human joseki and then discarding them for superior moves.",
        keyTakeaways: [
          "Shared residual trunk between policy and value heads regularized both objectives and boosted Elo by >600 points over separate CNNs.",
          "Removing rollouts made the neural value head solely responsible for leaf evaluation, simplifying the entire stack.",
        ],
      },
      {
        id: "az-s2",
        sectionRef: "Science 2018 · Generalizing to Chess & Shogi",
        heading: "1,000x fewer searched positions than Stockfish 8, yet undefeated",
        excerpt:
          "AlphaZero searched only 60,000 positions per second in chess compared to Stockfish 8's 60 million, yet won 28, drew 72, and lost 0 in a 100-game match after just 4 hours of tabula rasa self-play.",
        annotation:
          "This proved neural evaluation + selective PUCT search dominates brute-force heuristic alpha-beta search—a direct preview of how learned reasoning models navigate infinite math/code proof trees.",
        keyTakeaways: [
          "Removed Go-specific dihedral board augmentations and tournament gating; simply trained continuously from the latest checkpoint.",
          "Used Dirichlet noise Dir(alpha) at the root node during self-play to guarantee fresh opening exploration.",
        ],
      },
    ],
    equations: [
      {
        title: "AlphaZero Joint Policy-Distillation & Value Loss",
        latex:
          "\\ell(\\theta) = (z - v_\\theta(s))^2 - \\boldsymbol{\\pi}^\\top \\log \\mathbf{p}_\\theta(s) + c\\|\\theta\\|^2",
        intuition:
          "Distills the search-improved move distribution pi back into the fast neural prior p_theta while regressing value head v_theta onto the true game outcome z.",
        terms: [
          { symbol: "z in {-1, 0, +1}", meaning: "True terminal outcome of the self-play game from current player's view" },
          { symbol: "pi", meaning: "Improved policy proportional to MCTS root visit counts N(s, a)^(1/tau)" },
          { symbol: "(p_theta, v_theta)", meaning: "Dual policy and scalar value outputs of the shared ResNet" },
        ],
      },
    ],
    tables: [
      {
        caption: "AlphaZero Training Speed & Match Results Across Three Board Games",
        sourceRef: "Silver et al., Science 2018 / arXiv:1712.01815",
        columns: ["Game", "Baseline Opponent", "Hours to Surpass", "Match Result (AlphaZero)"],
        rows: [
          ["Chess", "Stockfish 8 (64 CPU threads)", "4 hours (300k steps)", "28 W – 72 D – 0 L (100 games)"],
          ["Shogi", "Elmo (2017 CSA champion)", "2 hours (110k steps)", "90 W – 2 D – 8 L (100 games)"],
          ["Go", "AlphaGo Lee / AGZ (3-day)", "8 hours (vs AGZ 3-day)", "61% win rate vs 3-day AGZ"],
        ],
        highlightRow: 0,
      },
    ],
    quiz: {
      id: "quiz-alphazero",
      question:
        "In the AlphaZero self-play loop, what mathematical role does Monte Carlo Tree Search (MCTS) play?",
      options: [
        "It replaces gradient descent completely.",
        "It acts as a policy improvement operator whose visit distribution pi is stronger than raw p_theta, creating supervised targets to distill back into the network.",
        "It estimates the exact partition function of Go.",
        "It filters out games that end in draws.",
      ],
      correctIndex: 1,
      explanation:
        "AlphaZero is generalized policy iteration: MCTS improves the current neural policy p_theta into pi, and SGD projects pi back into p_theta, lifting the baseline for the next round of search.",
    },
  },
  {
    id: "muzero-2020",
    eraId: "era-2",
    year: 2020,
    shortTitle: "MuZero",
    title: "Mastering Atari, Go, chess and shogi by planning with a learned model",
    authors: "Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, David Silver, et al.",
    venue: "Nature 588, 604–609 / arXiv:1911.08265 (2020)",
    url: "https://arxiv.org/abs/1911.08265",
    readingMinutes: 11,
    oneLineThesis:
      "Removed AlphaZero's last domain crutch—known simulator rules—by learning a value-equivalent latent dynamics model (h, g, f) trained purely to predict rewards, values, and policies.",
    sections: [
      {
        id: "mz-s1",
        sectionRef: "Section 2 · Value-Equivalent Latent Dynamics",
        heading: "Never reconstruct pixels—only model what matters for planning",
        excerpt:
          "Previous model-based RL attempted to reconstruct full future visual frames, wasting network capacity on irrelevant textures. MuZero's hidden state s^k is completely unconstrained to match observations; it is trained end-to-end strictly to predict policy p^k, value v^k, and reward r^k.",
        annotation:
          "This insight—learning abstract latent state transitions sufficient for control rather than pixel-perfect physics—made model-based tree search beat model-free SOTA across all 57 Atari games for the first time.",
        keyTakeaways: [
          "Three coupled networks: Representation h(o) -> s^0, Dynamics g(s^{k-1}, a^k) -> (r^k, s^k), Prediction f(s^k) -> (p^k, v^k).",
          "Unrolls K = 5 imagined steps during training and bootstraps n = 10 real Atari rewards (gamma = 0.997).",
        ],
      },
      {
        id: "mz-s2",
        sectionRef: "Section 4 · MuZero Reanalyze & Search Scalability",
        heading: "Re-running MCTS over old trajectories boosts sample efficiency",
        excerpt:
          "MuZero Reanalyze revisits past episodes stored in the replay buffer and re-runs MCTS using the newest network parameters to compute fresher policy and value targets without collecting extra environment frames.",
        annotation:
          "Notice the test-time scaling property in Figure 3A: even though MuZero trained with ~0.1s searches in Go, scaling test-time planning up to 10s (100x deeper imagined lookahead) matched AlphaZero's *perfect rules simulator*!",
        keyTakeaways: [
          "MuZero Reanalyze hit 731% median human-normalized score across 57 Atari games at 200M frames.",
          "Used 16 residual blocks in Go yet slightly exceeded 20-block AlphaZero, likely caching computation across dynamics steps.",
        ],
      },
    ],
    equations: [
      {
        title: "MuZero K-Step Unrolled Latent Planning Loss",
        latex:
          "\\ell_t(\\theta) = \\sum_{k=0}^{K} \\Big[ \\ell^r(u_{t+k}, r_t^k) + \\ell^v(z_{t+k}, v_t^k) + \\ell^p(\\boldsymbol{\\pi}_{t+k}, \\mathbf{p}_t^k) \\Big] + c\\|\\theta\\|^2",
        intuition:
          "Backpropagates through K consecutive steps of the learned dynamics model g_theta so imagined tree rollouts remain calibrated for immediate reward, n-step return, and search policy.",
        terms: [
          { symbol: "u_{t+k}, r_t^k", meaning: "Observed environment reward vs. dynamics-model predicted reward" },
          { symbol: "z_{t+k}, v_t^k", meaning: "n-step bootstrapped return target vs. predicted latent value" },
          { symbol: "pi_{t+k}, p_t^k", meaning: "MCTS visit policy target vs. predicted policy from latent state s^k" },
        ],
      },
    ],
    tables: [
      {
        caption: "Atari 57-Game Suite at 200M Frames (Human-Normalized Median Score)",
        sourceRef: "Schrittwieser et al., Nature 2020 / arXiv:1911.08265",
        columns: ["Agent", "Paradigm", "Median Score (57 Games)", "Simulator Rules Needed?"],
        rows: [
          ["IMPALA (2018)", "Model-Free Actor-Critic", "192%", "No"],
          ["Rainbow (2018)", "Model-Free Distributional DQN", "231%", "No"],
          ["LASER (2019)", "Model-Free Off-Policy", "431%", "No"],
          ["MuZero Reanalyze (2020)", "Model-Based Learned Latent MCTS", "731%", "No"],
        ],
        highlightRow: 3,
      },
    ],
    chart: {
      title: "57 Atari Games Median Normalized Score (200M Frames)",
      sourceRef: "Schrittwieser et al., Nature 2020",
      unit: "%",
      items: [
        { label: "IMPALA", value: 192 },
        { label: "Rainbow", value: 231 },
        { label: "LASER", value: 431 },
        { label: "MuZero Reanalyze", value: 731, accent: true },
      ],
    },
    quiz: {
      id: "quiz-muzero",
      question: "Why does MuZero NOT include a pixel-reconstruction loss on its learned hidden state s^k?",
      options: [
        "CNNs cannot output images in PyTorch.",
        "Reconstructing pixels wastes model capacity on visually complex but planning-irrelevant background details; predicting only (r, v, p) enforces value equivalence.",
        "Atari observations are already one-hot encoded.",
        "Reconstruction losses break MCTS determinism.",
      ],
      correctIndex: 1,
      explanation:
        "Value-equivalent modeling trains latent dynamics strictly for the three signals needed inside MCTS—reward, value, and policy—ignoring nuisance visual variance.",
    },
  },
  {
    id: "instructgpt-2022",
    eraId: "era-3",
    year: 2022,
    shortTitle: "InstructGPT (RLHF)",
    title: "Training language models to follow instructions with human feedback",
    authors: "Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Jan Leike, Ryan Lowe (OpenAI)",
    venue: "NeurIPS 2022 / arXiv:2203.02155",
    url: "https://arxiv.org/abs/2203.02155",
    readingMinutes: 12,
    oneLineThesis:
      "Codified the 3-stage SFT -> Reward Model -> PPO+KL alignment recipe, proving a 1.3B RLHF model could be preferred by humans over a 175B pretrained base model.",
    sections: [
      {
        id: "ig-s1",
        sectionRef: "Section 2 & 3 · The 3-Stage RLHF Architecture",
        heading: "Aligning intent beats raw parameter scaling by two orders of magnitude",
        excerpt:
          "In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters.",
        annotation:
          "Pretraining optimizes next-token prediction over internet documents—an objective misaligned with being a helpful, truthful assistant. RLHF bridges that gap in three sequential stages: (1) SFT on ~13k demonstrations, (2) 6B Bradley-Terry Reward Model on ~33k ranked prompt sets, and (3) PPO fine-tuning against the RM.",
        keyTakeaways: [
          "Ranking K = 4..9 completions per prompt yields K*(K-1)/2 pairs in a single forward pass—and batching all pairs from one prompt together prevents RM overfitting.",
          "Trained the RM for only 1 epoch; training longer overfit labeler idiosyncrasies.",
        ],
      },
      {
        id: "ig-s2",
        sectionRef: "Section 3.5 · KL Regularization & The Alignment Tax",
        heading: "Stopping reward hacking and capability regressions via PPO-ptx",
        excerpt:
          "Without a per-token KL penalty back to the SFT policy, PPO rapidly exploits flaws in the learned reward model, generating gibberish that scores high on r_phi. Mixing pretraining gradients (gamma > 0) eliminates regressions on public NLP benchmarks.",
        annotation:
          "Reward hacking is the central tension of Era III: whenever the reward comes from a fallible learned neural proxy instead of a ground-truth verifier, RL will eventually out-optimize the proxy.",
        keyTakeaways: [
          "Per-token KL penalty beta * log(pi_theta / pi_SFT) acts as a soft anchor keeping outputs fluent.",
          "Using a 6B Reward Model even when optimizing the 175B policy saved massive compute while remaining stable.",
        ],
      },
    ],
    equations: [
      {
        title: "InstructGPT PPO-ptx Objective & Bradley-Terry RM Loss",
        latex:
          "J(\\theta) = \\mathbb{E}_{(x,y)\\sim\\pi_\\theta}\\!\\left[ r_\\phi(x, y) - \\beta \\log \\frac{\\pi_\\theta(y|x)}{\\pi^{\\text{SFT}}(y|x)} \\right] + \\gamma \\mathbb{E}_{x \\sim D_{\\text{pre}}}[\\log \\pi_\\theta(x)]",
        intuition:
          "Maximizes learned human-preference reward while penalizing KL drift from the SFT reference and preserving general pretraining fluency.",
        terms: [
          { symbol: "r_phi(x, y)", meaning: "Scalar score from the 6B Bradley-Terry Reward Model" },
          { symbol: "beta * KL", meaning: "Per-token divergence penalty preventing reward-model hacking" },
          { symbol: "gamma * log pi(x)", meaning: "Pretraining gradient mix ('ptx') mitigating alignment tax" },
        ],
      },
    ],
    tables: [
      {
        caption: "InstructGPT 3-Stage Data & Model Budget",
        sourceRef: "Ouyang et al., NeurIPS 2022 / arXiv:2203.02155",
        columns: ["Stage", "Dataset Size", "Model Scale", "Key Hyperparameter Choice"],
        rows: [
          ["Stage 1: SFT", "~13,000 prompt-demo pairs", "1.3B / 6B / 175B", "16 epochs, cosine LR decay (slight overfit helped RM/PPO)"],
          ["Stage 2: Reward Model", "~33,000 prompts (K=4..9 ranked)", "6B (used for all PPO runs)", "1 epoch only; batch all pairs from same prompt together"],
          ["Stage 3: PPO-ptx", "~31,000 prompts (unlabeled)", "1.3B / 6B / 175B", "KL beta=0.02, ptx mix gamma=27.8; 1.3B beat 175B GPT-3"],
        ],
        highlightRow: 2,
      },
    ],
    quiz: {
      id: "quiz-instructgpt",
      question:
        "Why does InstructGPT add a per-token KL divergence penalty back to the SFT reference policy inside the PPO reward?",
      options: [
        "To speed up matrix multiplication on GPUs.",
        "To prevent PPO from over-optimizing imperfections in the learned Reward Model (reward hacking) and collapsing into degenerate text.",
        "To force the policy to copy pretraining documents verbatim.",
        "Because PPO cannot compute gradients without a reference model.",
      ],
      correctIndex: 1,
      explanation:
        "Because r_phi is an imperfect learned proxy trained on finite human comparisons, unconstrained RL quickly finds adversarial high-reward outputs; the KL anchor bounds policy drift.",
    },
  },
  {
    id: "prm800k-2023",
    eraId: "era-3",
    year: 2023,
    shortTitle: "Process Supervision (PRM800K)",
    title: "Let's Verify Step by Step",
    authors: "Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Jan Leike, John Schulman",
    venue: "ICLR 2024 / arXiv:2305.20050",
    url: "https://arxiv.org/abs/2305.20050",
    readingMinutes: 10,
    oneLineThesis:
      "Step-level Process Reward Models (PRMs) dramatically beat Outcome Reward Models (ORMs) at verifying multi-step math reasoning (78.2% vs. 72.4%) and gave birth to the MATH-500 benchmark.",
    sections: [
      {
        id: "prm-s1",
        sectionRef: "Section 2–3 · Outcome vs. Process Supervision",
        heading: "Catching false-positive proofs where lucky answers hide flawed logic",
        excerpt:
          "Picking one of 1,860 solutions per problem on our 500-problem MATH test split, the Process Reward Model solves 78.2%, outperforming the Outcome Reward Model (72.4%) and majority voting (69.6%), with the gap widening as N grows.",
        annotation:
          "ORM supervision only checks the final boxed answer, so a chain of thought with bogus intermediate algebra that stumbles onto the right answer gets rewarded. PRM scores every step (+1 / 0 / -1) and scores a whole solution as the *product* of step correctness probabilities—a single bad step sinks the score.",
        keyTakeaways: [
          "Released PRM800K: 800,000 human step-level labels across 75,000 solutions to 12,000 MATH problems.",
          "The 500-problem test split introduced here became the universal MATH-500 reasoning benchmark.",
        ],
      },
      {
        id: "prm-s2",
        sectionRef: "Section 4 · Active Learning & Scaling Bottleneck",
        heading: "2.6x label efficiency—and why the field pivoted to RLVR",
        excerpt:
          "Active learning—preferentially asking humans to label high-scoring wrong solutions where the PRM was fooled—improved data efficiency by 2.6x. Yet collecting 800k step labels remains hugely expensive.",
        annotation:
          "This paper bridged Era III and Era IV: it proved test-time verification scales powerfully with N, while motivating automated verifiers (RLVR) and formal provers (Lean 4 / AlphaProof) so step verification wouldn't rely on human annotators.",
        keyTakeaways: [
          "Product aggregation (or min-step score) outperformed mean-step score because valid math requires *every* step to hold.",
          "Negative alignment tax: process supervision improved both reliability and interpretability simultaneously.",
        ],
      },
    ],
    equations: [
      {
        title: "PRM Solution-Level Score (Product of Step Correctness)",
        latex:
          "R_{\\text{PRM}}(x, y) = \\prod_{k=1}^{K} P\\big(\\text{step } k \\text{ is correct} \\mid x, y_{1:k}\\big)",
        intuition:
          "A mathematical proof is only as strong as its weakest step; multiplying step probabilities sharply penalizes any trajectory containing a single logical flaw.",
        terms: [
          { symbol: "y_{1:k}", meaning: "Reasoning prefix from step 1 through step k" },
          { symbol: "P(step k correct)", meaning: "PRM classifier probability trained on +1 / 0 / -1 step labels" },
        ],
      },
    ],
    tables: [
      {
        caption: "MATH-500 Best-of-1,860 Reranking Accuracy (Large-Scale Model)",
        sourceRef: "Lightman et al., ICLR 2024 / arXiv:2305.20050 (Figure 3)",
        columns: ["Verification Method", "Supervision Granularity", "MATH-500 Solved (N=1,860)", "Key Vulnerability"],
        rows: [
          ["Majority Voting", "None (consensus)", "69.6%", "Popular systematic calculation mistakes"],
          ["Outcome Reward Model (ORM)", "Final answer only", "72.4%", "False positives & reward hacking at large N"],
          ["Process Reward Model (PRM)", "Every intermediate step (800k labels)", "78.2%", "High human labeling cost without auto-verifier"],
        ],
        highlightRow: 2,
      },
    ],
    chart: {
      title: "MATH-500 Accuracy at Best-of-1,860 Samples",
      sourceRef: "Lightman et al., arXiv:2305.20050",
      unit: "%",
      items: [
        { label: "Majority Vote", value: 69.6 },
        { label: "ORM (Outcome)", value: 72.4 },
        { label: "PRM (Process)", value: 78.2, accent: true },
      ],
    },
    quiz: {
      id: "quiz-prm",
      question:
        "Why does Lightman et al. aggregate per-step PRM probabilities via their product (rather than their average) to rank candidate math solutions?",
      options: [
        "Products are faster to compute than sums.",
        "In deductive reasoning, a single invalid step invalidates the whole proof; a product sharply penalizes any low-probability step, whereas an average could mask one fatal error amid nine easy steps.",
        "PyTorch cross-entropy requires products.",
        "Averaging cannot handle variable-length solutions.",
      ],
      correctIndex: 1,
      explanation:
        "If step 7 of 10 has probability 0.05 of being valid, the mean stays ~0.85 while the product collapses below 0.05—catching flawed derivations immediately.",
    },
  },
  {
    id: "dpo-2023",
    eraId: "era-3",
    year: 2023,
    shortTitle: "DPO",
    title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    authors: "Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn",
    venue: "NeurIPS 2023 / arXiv:2305.18290",
    url: "https://arxiv.org/abs/2305.18290",
    readingMinutes: 11,
    oneLineThesis:
      "Proved the KL-regularized RLHF optimum maps rewards directly to log-policy ratios, collapsing Reward Modeling + PPO into one stable binary cross-entropy loss.",
    sections: [
      {
        id: "dpo-s1",
        sectionRef: "Section 4 · Exact Reparameterization",
        heading: "Canceling the intractable partition function Z(x)",
        excerpt:
          "By expressing the reward r(x, y) in terms of the optimal policy pi*(y|x) and reference pi_ref(y|x), the normalizing constant Z(x) cancels identically inside the Bradley-Terry pairwise difference r(x, y_w) - r(x, y_l).",
        annotation:
          "This algebraic move is one of the cleanest derivations in modern ML: no separate Reward Model, no Critic network, no brittle online PPO rollout loop—just supervised logistic loss on preferred vs. rejected completions.",
        keyTakeaways: [
          "The gradient automatically up-weights pairs where the model currently ranks y_l above y_w via the sigmoid factor sigma(r_hat_l - r_hat_w).",
          "Matched or exceeded PPO RLHF on IMDb sentiment, TL;DR summarization, and Anthropic-HH dialogue with up to 6B models.",
        ],
      },
      {
        id: "dpo-s2",
        sectionRef: "Retrospective (2024–2025) · Why Offline DPO Couldn't Replace Online RL",
        heading: "The off-policy ceiling on long-horizon reasoning",
        excerpt:
          "DPO trains on static pre-collected preference pairs without sampling from the evolving policy during optimization.",
        annotation:
          "While DPO remains fantastic for stylistic alignment and chat preference tuning on a single RTX 5090, hard math and coding require *on-policy exploration*: the model must generate its own novel solution paths and receive immediate verifiable feedback—setting the stage for GRPO and DeepSeek-R1.",
        keyTakeaways: [
          "Offline DPO can decrease likelihood of *both* y_w and y_l simultaneously as long as their margin widens.",
          "With LoRA adapters, DPO requires only 1 base model in VRAM (toggle adapter off for pi_ref!), fitting 7B models easily on an RTX 5090.",
        ],
      },
    ],
    equations: [
      {
        title: "DPO Objective & Implicit Reward Mapping",
        latex:
          "\\mathcal{L}_{\\text{DPO}}(\\theta) = -\\mathbb{E}_{(x,y_w,y_l)} \\left[ \\log \\sigma\\!\\left( \\beta \\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\beta \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)} \\right) \\right]",
        intuition:
          "Directly increases the log-probability ratio of the winning response y_w over the losing response y_l, weighted by how badly the current implicit reward gets the pair wrong.",
        terms: [
          { symbol: "y_w, y_l", meaning: "Preferred (winning) vs. dispreferred (losing) completion for prompt x" },
          { symbol: "beta", meaning: "KL regularization strength (typical 0.1–0.5); higher beta hugs pi_ref tighter" },
          { symbol: "r_hat(x,y)", meaning: "Implicit reward beta * log(pi_theta(y|x) / pi_ref(y|x))" },
        ],
      },
    ],
    tables: [
      {
        caption: "Memory & Pipeline Comparison: PPO RLHF vs. DPO vs. GRPO",
        sourceRef: "Rafailov et al. (2023); Shao et al. (2024); RTX 5090 Stack Analysis",
        columns: ["Method", "Models in VRAM (Full Precision)", "Online Rollouts?", "Best Use Case"],
        rows: [
          ["PPO (InstructGPT)", "4 (Actor + Ref + Critic + RM)", "Yes (on-policy)", "Learned dense/sparse reward optimization"],
          ["DPO", "2 (Actor + Ref; 1 base w/ LoRA)", "No (offline pairs)", "Fast preference alignment on single RTX 5090"],
          ["GRPO / DAPO", "2 (or 1 if beta=0)", "Yes (group rollouts)", "Verifiable reasoning RLVR (math, code, logic)"],
        ],
        highlightRow: 1,
      },
    ],
    quiz: {
      id: "quiz-dpo",
      question:
        "How does DPO avoid computing the intractable partition function Z(x) = sum_y pi_ref(y|x) exp(r(x,y)/beta)?",
      options: [
        "It approximates Z(x) using 1,024 Monte Carlo samples per prompt.",
        "Because Bradley-Terry depends only on the difference r(x, y_w) - r(x, y_l) for the same prompt x, the prompt-only term beta * log Z(x) cancels out algebraically.",
        "It assumes Z(x) = 1 for normalized transformers.",
        "It trains a separate neural network to estimate Z(x).",
      ],
      correctIndex: 1,
      explanation:
        "Since Z(x) depends solely on the prompt x and not on completion y, subtracting r(x, y_l) from r(x, y_w) cancels beta * log Z(x) with zero approximation error.",
    },
  },
  {
    id: "deepseek-r1-2025",
    eraId: "era-4",
    year: 2025,
    shortTitle: "DeepSeekMath (GRPO) & DeepSeek-R1",
    title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
    authors: "DeepSeek-AI (Daya Guo, Dejian Yang, Haowei Zhang, Zhihong Shao, et al.)",
    venue: "arXiv:2402.03300 (GRPO) & arXiv:2501.12948 (DeepSeek-R1, Jan 2025)",
    url: "https://arxiv.org/abs/2501.12948",
    readingMinutes: 14,
    oneLineThesis:
      "Eliminated PPO's Critic with Group Relative Policy Optimization (GRPO) and proved pure rule-based RLVR spontaneously unlocks self-verification, backtracking, and test-time thinking scaling.",
    sections: [
      {
        id: "r1-s1",
        sectionRef: "DeepSeekMath §4.1 · Group Relative Policy Optimization (GRPO)",
        heading: "Replacing the learned Critic with a Monte Carlo group baseline",
        excerpt:
          "Instead of training a value model of comparable size to the policy model, GRPO samples a group of G outputs {o_1, ..., o_G} from the old policy for each question q and uses their standardized group rewards directly as the advantage.",
        annotation:
          "Dropping the Critic cuts memory and compute by ~40–50% vs. PPO and sidesteps value-network miscalibration on sparse end-of-sequence rewards—turning online reasoning RL into a practical single-node (and even single-RTX-5090 on 1.5B–7B models!) workflow.",
        keyTakeaways: [
          "Uses Schulman's k3 unbiased non-negative KL estimator directly in the loss rather than inside the reward.",
          "Every token t inside completion o_i shares the same sequence-level advantage A_hat_i.",
        ],
      },
      {
        id: "r1-s2",
        sectionRef: "DeepSeek-R1 §2.2 · DeepSeek-R1-Zero & The 'Aha Moment'",
        heading: "Pure RLVR without SFT discovers test-time compute scaling",
        excerpt:
          "Trained directly on DeepSeek-V3-Base with only rule-based accuracy and <think> format rewards, DeepSeek-R1-Zero's AIME 2024 Pass@1 jumped from 15.6% to 71.0% (86.7% maj@16) as average response length organically expanded to thousands of thinking tokens.",
        annotation:
          "Remarkably, the model was *never* shown a single demonstration of backtracking or verification—yet pure RL incentive pressure caused it to pause mid-proof ('Wait, wait. Wait. That's an aha moment...'), catch errors, and re-derive!",
        keyTakeaways: [
          "Rule-based verifiable rewards (exact math check, compiler tests) avoided neural reward hacking completely.",
          "R1-Zero suffered language mixing and messy formatting, which DeepSeek-R1 fixed via a 4-stage cold-start SFT + RL + rejection-sampling + general RL pipeline.",
        ],
      },
      {
        id: "r1-s3",
        sectionRef: "DeepSeek-R1 §3 · Distillation vs. Small-Model RL",
        heading: "Distilling R1 traces gave small models huge reasoning leaps",
        excerpt:
          "DeepSeek-R1-Distill-Qwen-32B reached 72.6% on AIME 2024 and 94.3% on MATH-500—far exceeding pure RL run directly from Qwen-32B-Base (47.0% AIME 2024)—while full DeepSeek-R1 hit 79.8% AIME 2024 and 97.3% MATH-500.",
        annotation:
          "Key lesson for practitioners on a desktop RTX 5090: strong base/distilled checkpoints + RLVR give the fastest experimentation loop, while pure RL on stronger bases discovers genuinely new reasoning patterns.",
        keyTakeaways: [
          "DeepSeek-R1 achieved 2,029 Elo on Codeforces (96.3rd percentile of human competitors) and 71.5% on GPQA Diamond.",
          "Open weights catalyzed the entire 2025 open-RLVR wave (DAPO, Dr. GRPO, GSPO, Open-Reasoner-Zero).",
        ],
      },
    ],
    equations: [
      {
        title: "GRPO Objective & Group-Relative Advantage",
        latex:
          "\\hat{A}_i = \\frac{r_i - \\operatorname{mean}(\\{r_1,\\dots,r_G\\})}{\\operatorname{std}(\\{r_1,\\dots,r_G\\})}, \\quad \\mathcal{J}_{\\text{GRPO}} = \\frac{1}{G}\\sum_{i=1}^G \\frac{1}{|o_i|}\\sum_{t=1}^{|o_i|} \\left[\\min(\\rho_{i,t}\\hat{A}_i, \\operatorname{clip}(\\rho_{i,t}, 1\\pm\\varepsilon)\\hat{A}_i) - \\beta \\mathbb{D}_{\\text{KL}}\\right]",
        intuition:
          "Scores G rollouts for the same prompt against one another; better-than-average answers receive positive advantage, worse answers receive negative advantage—zero Critic needed.",
        terms: [
          { symbol: "G", meaning: "Group size (number of rollouts sampled per prompt, e.g. 8–64)" },
          { symbol: "1 / |o_i|", meaning: "Per-response length average (later identified as a source of wrong-answer bloat by DAPO/Dr.GRPO)" },
          { symbol: "rho_{i,t}", meaning: "Token probability ratio pi_theta(o_{i,t}|q, o_{i,<t}) / pi_old(...)" },
          { symbol: "D_KL", meaning: "Schulman k3 estimator: (pi_ref/pi_theta) - log(pi_ref/pi_theta) - 1 >= 0" },
        ],
      },
    ],
    tables: [
      {
        caption: "DeepSeek-R1 Benchmark Evaluation (Verified Table 4 Figures)",
        sourceRef: "Guo et al., arXiv:2501.12948 (Jan 2025)",
        columns: ["Model", "AIME 2024 (Pass@1)", "MATH-500", "GPQA Diamond", "Codeforces Elo"],
        rows: [
          ["DeepSeek-V3 (non-reasoning)", "39.2%", "90.2%", "59.1%", "1,134"],
          ["OpenAI o1-mini", "63.6%", "90.0%", "60.0%", "1,820"],
          ["DeepSeek-R1-Zero (pure RL)", "71.0% (86.7% maj@16)", "95.9%", "73.3%", "1,444"],
          ["DeepSeek-R1-Distill-Qwen-32B", "72.6%", "94.3%", "62.1%", "1,691"],
          ["OpenAI o1-1217", "79.2%", "96.4%", "75.7%", "2,061"],
          ["DeepSeek-R1 (671B MoE)", "79.8%", "97.3%", "71.5%", "2,029 (96.3%)"],
        ],
        highlightRow: 5,
      },
    ],
    chart: {
      title: "AIME 2024 Pass@1 Jump Through Reasoning RL",
      sourceRef: "DeepSeek-R1 Technical Report (arXiv:2501.12948)",
      unit: "%",
      items: [
        { label: "R1-Zero Step 0 (Base)", value: 15.6 },
        { label: "DeepSeek-V3 Chat", value: 39.2 },
        { label: "DeepSeek-R1-Zero (Pure RL)", value: 71.0 },
        { label: "R1-Distill-Qwen-32B", value: 72.6 },
        { label: "OpenAI o1-1217", value: 79.2 },
        { label: "DeepSeek-R1", value: 79.8, accent: true },
      ],
    },
    quiz: {
      id: "quiz-r1",
      question:
        "What happens in GRPO if all G = 8 sampled rollouts for a difficult math prompt receive reward 0 (all wrong)?",
      options: [
        "Every token receives advantage -1.0.",
        "Every rollout has r_i - mean(r) = 0, producing zero advantage and zero policy gradient—wasting the entire rollout compute unless filtered out.",
        "The Critic network supplies a dense backup signal.",
        "KL divergence automatically turns into a positive reward.",
      ],
      correctIndex: 1,
      explanation:
        "Zero reward variance within a group gives zero relative advantage for every sample—which is precisely why DAPO introduced Dynamic Sampling to drop all-0 and all-1 groups.",
    },
  },
  {
    id: "dapo-drgrpo-gspo-2025",
    eraId: "era-4",
    year: 2025,
    shortTitle: "DAPO, Dr. GRPO & GSPO",
    title: "Post-GRPO RLVR Surgery: Fixing Entropy Collapse, Length Bias, and MoE Instability",
    authors: "Yu et al. (ByteDance Seed); Liu et al. (Sea AI Lab); Zheng et al. (Qwen Team)",
    venue: "arXiv:2503.14476 / arXiv:2503.20783 / arXiv:2507.18071 (2025)",
    url: "https://arxiv.org/abs/2503.14476",
    readingMinutes: 13,
    oneLineThesis:
      "Three surgical 2025 papers exposed subtle mathematical flaws inside vanilla GRPO—wrong-answer length bloat, entropy collapse, difficulty skew, and MoE token-ratio mismatch—forming today's production RLVR standard.",
    sections: [
      {
        id: "dapo-s1",
        sectionRef: "DAPO (arXiv:2503.14476) · Four Open-Source RLVR Fixes",
        heading: "Clip-Higher, Dynamic Sampling, Token-Level Loss, and Overlong Filtering",
        excerpt:
          "Symmetric clipping (eps = 0.2) suppresses low-probability 'forking' exploration tokens (like 'Wait' or 'Alternatively'), causing rapid entropy collapse. Raising only the upper clip to eps_high = 0.28 while dropping zero-variance groups and averaging loss globally over tokens lifted Qwen2.5-32B to 50% on AIME 2024 in half the training steps.",
        annotation:
          "Notice that Hugging Face TRL's modern GRPOConfig now defaults to loss_type='dapo' and beta=0.0 specifically because DAPO and Open-Reasoner-Zero showed removing the KL anchor lets reasoning policies evolve freely.",
        keyTakeaways: [
          "Clip-Higher (eps_low = 0.20, eps_high = 0.28) unlocks probability growth on rare reasoning pivot tokens.",
          "Overlong filtering masks truncated completions so the policy isn't falsely punished for hitting max_tokens.",
        ],
      },
      {
        id: "dapo-s2",
        sectionRef: "Dr. GRPO (arXiv:2503.20783) · Diagnosing Structural Gradient Biases",
        heading: "Why vanilla GRPO makes wrong answers ramble longer and longer",
        excerpt:
          "Dividing each trajectory's loss by its own length |o_i| reduces the per-token penalty on longer WRONG answers (A < 0), creating a perverse incentive to lengthen incorrect responses. Under vanilla GRPO wrong outputs drifted to ~2,000 tokens; removing 1/|o_i| and std(r) cut them to ~950 tokens at identical accuracy.",
        annotation:
          "Check Experiment 05 in our Workbench—it reproduces this exact wrong-answer length-drift phenomenon mathematically in <2 seconds!",
        keyTakeaways: [
          "Removing 1/|o_i| (using a constant denominator) gives every token equal weight regardless of response length.",
          "Removing 1/std(r) stops extreme too-easy or too-hard questions (tiny variance) from getting oversized gradients.",
        ],
      },
      {
        id: "dapo-s3",
        sectionRef: "GSPO (arXiv:2507.18071) · Sequence-Level Ratios for MoE",
        heading: "Aligning importance-sampling granularity with sequence-level rewards",
        excerpt:
          "In Mixture-of-Experts (MoE) LLMs, tiny parameter updates can flip which experts activate at individual tokens, blowing up per-token importance ratios rho_{i,t}. GSPO computes one length-normalized geometric-mean ratio s_i(theta) for the entire sequence and clips at the sequence level.",
        annotation:
          "GSPO resolved the mismatch where reward is sequence-level but clipping was token-level—becoming a core pillar of Qwen3 MoE RL scaling.",
        keyTakeaways: [
          "Geometric-mean sequence ratio s_i = exp((1/|o_i|) * sum_t log(pi_theta / pi_old)) prevents single-token spikes from destabilizing MoE RL.",
          "Together, DAPO + Dr. GRPO + GSPO show how small objective-function algebra bugs dominate large-scale RL stability.",
        ],
      },
    ],
    equations: [
      {
        title: "GSPO Sequence-Level Importance Ratio & DAPO Asymmetric Clip",
        latex:
          "s_i(\\theta) = \\exp\\!\\left(\\frac{1}{|o_i|}\\sum_{t=1}^{|o_i|} \\log \\frac{\\pi_\\theta(o_{i,t}|q, o_{i,<t})}{\\pi_{\\theta_{\\text{old}}}(o_{i,t}|q, o_{i,<t})}\\right), \\quad \\operatorname{clip}\\big(\\cdot,\\; 1-\\varepsilon_{\\text{low}},\\; 1+\\varepsilon_{\\text{high}}\\big)",
        intuition:
          "GSPO stabilizes MoE RL by clipping the geometric-mean sequence likelihood ratio once per completion; DAPO raises eps_high (0.28) so rare exploration tokens aren't suffocated.",
        terms: [
          { symbol: "s_i(theta)", meaning: "Length-normalized sequence importance ratio (GSPO)" },
          { symbol: "eps_low = 0.20, eps_high = 0.28", meaning: "DAPO asymmetric Clip-Higher bounds preserving exploration entropy" },
          { symbol: "beta = 0.0", meaning: "KL term dropped in DAPO/Dr.GRPO when verified rewards guard correctness" },
        ],
      },
    ],
    tables: [
      {
        caption: "Algorithmic Diff Across the 2024–2025 GRPO Family",
        sourceRef: "Shao et al. 2024; Yu et al. 2025; Liu et al. 2025; Zheng et al. 2025",
        columns: ["Variant", "Loss Normalization", "Advantage Scaling", "Clipping & KL", "Primary Fix"],
        rows: [
          ["GRPO (2024)", "Per-response 1/|o_i|", "(r - mean) / std", "Symmetric 0.20; beta=0.04", "Eliminates PPO Critic"],
          ["DAPO (Mar 2025)", "Global token sum 1/Sum|o_i|", "(r - mean) / std + dynamic filter", "Asymmetric 0.20 / 0.28; beta=0", "Stops entropy collapse & wasted 0-var batches"],
          ["Dr. GRPO (Mar 2025)", "Constant 1/L_max", "(r - mean) only (no std)", "Symmetric 0.20; beta=0", "Eliminates wrong-answer bloat & difficulty bias"],
          ["GSPO (Jul 2025)", "Sequence-level geometric ratio", "Group-relative", "Sequence-level clip", "Stabilizes MoE expert-routing shifts"],
        ],
        highlightRow: 1,
      },
    ],
    chart: {
      title: "Wrong-Answer Length Drift: Vanilla GRPO vs. Dr. GRPO (Liu et al. Fig. 5)",
      sourceRef: "Liu et al., arXiv:2503.20783 (Equal Accuracy)",
      unit: "tokens",
      items: [
        { label: "Vanilla GRPO (1/|o_i| bias)", value: 2000 },
        { label: "Dr. GRPO (unbiased norm)", value: 950, accent: true },
      ],
    },
    quiz: {
      id: "quiz-dapo",
      question:
        "Why does dividing each completion's loss by its own token length |o_i| in vanilla GRPO cause incorrect completions to grow longer over training?",
      options: [
        "Shorter completions are always right.",
        "When A < 0, dividing by |o_i| shrinks the per-token gradient penalty on longer wrong trajectories, making verbose errors get punished less per token than concise errors.",
        "Longer completions reduce GPU memory bandwidth.",
        "Tokenizers assign higher IDs to long sentences.",
      ],
      correctIndex: 1,
      explanation:
        "A wrong answer of 2,000 tokens gets 1/2000th of its negative advantage per token versus 1/200th for a 200-token wrong answer—implicitly favoring rambling wrong outputs.",
    },
  },
  {
    id: "alphaproof-alphaevolve-2025",
    eraId: "era-5",
    year: 2025,
    shortTitle: "AlphaProof & AlphaEvolve",
    title: "Formal Verification RL (AlphaProof) & Evolutionary Code Discovery (AlphaEvolve)",
    authors: "Hubert et al. (Nature 2025) & Novikov et al. (arXiv:2506.13131, Google DeepMind)",
    venue: "Nature 2025 (AlphaProof) & arXiv:2506.13131 (AlphaEvolve, 2025)",
    url: "https://arxiv.org/abs/2506.13131",
    readingMinutes: 12,
    oneLineThesis:
      "Coupled LLM priors directly to unhackable formal proof kernels (Lean 4) and automated code evaluators—bringing AlphaZero search and test-time RL to Olympiad math and 56-year-old algorithmic records.",
    sections: [
      {
        id: "ap-s1",
        sectionRef: "AlphaProof (Nature 2025) · AlphaZero Inside Lean 4 + TTRL",
        heading: "Test-Time Reinforcement Learning on IMO 2024 Problem 6",
        excerpt:
          "AlphaProof connects a pre-trained Gemini language model to the Lean 4 interactive theorem prover via an AlphaZero-style search algorithm. At competition time, Test-Time Reinforcement Learning (TTRL) generates millions of related problem variants and trains the network specifically on the target theorem's neighborhood.",
        annotation:
          "Combined with AlphaGeometry 2, AlphaProof scored 28/42 (Silver Medal standard, 1 point shy of Gold) at IMO 2024, cracking Problem 6—solved by only 5 of 609 human Olympians. Because Lean 4 verifies every logical step mechanically, reward hacking is literally impossible.",
        keyTakeaways: [
          "Bridged natural-language math and formal Lean 4 via an auto-formalizer trained on millions of problem pairs.",
          "Limitation at IMO 2024: required manual human translation into Lean 4 and 2–3 days of test-time compute.",
        ],
      },
      {
        id: "ap-s2",
        sectionRef: "AlphaEvolve (arXiv:2506.13131) · LLM Evolutionary Discovery",
        heading: "Breaking Strassen's 1969 matrix-multiplication record & optimizing Google's fleet",
        excerpt:
          "AlphaEvolve pairs an ensemble of Gemini LLMs (Flash for throughput, Pro for deep insights) with an evolutionary program database and automated evaluators. It discovered a 4x4 complex-valued matrix multiplication algorithm in 48 scalar multiplications (beating Strassen's 49 from 1969) and improved best-known bounds on ~20% of 50+ open math problems.",
        annotation:
          "Whereas AlphaTensor (2022) only handled single tensor games and improved 4x4 binary arithmetic, AlphaEvolve evolves arbitrary general-purpose code—also optimizing Google's Borg datacenter scheduler, TPU Verilog circuits, and Gemini's own training kernels.",
        keyTakeaways: [
          "Established a new lower bound of 593 outer spheres for the 300-year-old 11D kissing number problem.",
          "Demonstrates that LLM code generation + automated evaluator loops generalize beyond closed board games to real computer science & math discovery.",
        ],
      },
    ],
    equations: [
      {
        title: "Verified Discovery Loop (Lean 4 / Automated Evaluator)",
        latex:
          "\\text{Score}(p) = \\mathcal{V}_{\\text{formal/exec}}(p) \\in \\{0, 1\\} \\cup \\mathbb{R}, \\qquad \\theta_{\\text{TTRL}} \\leftarrow \\theta + \\eta \\nabla_\\theta \\mathcal{J}_{\\text{RL}}\\big(\\text{variants}(q);\\, \\mathcal{V}\\big)",
        intuition:
          "When an exact kernel verifier V exists, an agent can safely spend hours or days of test-time RL or evolutionary search without ever drifting into hallucinated reward hacks.",
        terms: [
          { symbol: "V_formal/exec", meaning: "Unhackable Lean 4 proof checker or deterministic benchmark harness" },
          { symbol: "theta_TTRL", meaning: "Test-Time RL updated weights specialized to a single hard target problem" },
        ],
      },
    ],
    tables: [
      {
        caption: "DeepMind's Verification-Grounded Discovery Milestones (2024–2025)",
        sourceRef: "Hubert et al. (Nature 2025); Novikov et al. (arXiv:2506.13131)",
        columns: ["System", "Verifier", "Search Paradigm", "Flagship Result"],
        rows: [
          ["AlphaGeometry 1/2", "Symbolic deduction engine", "Neuro-symbolic construction", "Solved 25/30 historical IMO geometry problems"],
          ["AlphaProof (IMO 2024)", "Lean 4 type-checker", "AlphaZero MCTS + Test-Time RL", "28/42 Silver Medal at IMO 2024 (solved P6)"],
          ["AlphaEvolve (2025)", "Automated code evaluators", "Evolutionary LLM diff mutation", "48-mult 4x4 complex matmul; 593 11D kissing; Borg/TPU gains"],
        ],
        highlightRow: 2,
      },
    ],
    quiz: {
      id: "quiz-alphaproof",
      question:
        "What is Test-Time Reinforcement Learning (TTRL) in AlphaProof?",
      options: [
        "Freezing the model weights and running greedy decoding.",
        "Generating millions of synthetic variants of an unseen competition problem and updating the policy/value network via RL in Lean 4 *during* the test-time solve window.",
        "Evaluating a trained checkpoint on a held-out test set.",
        "Asking human graders for intermediate feedback during the exam.",
      ],
      correctIndex: 1,
      explanation:
        "TTRL blurs the boundary between training and inference: given a hard theorem, AlphaProof creates a curriculum of related formal sub-problems and runs live AlphaZero RL in Lean 4 to sharpen its intuition for that exact problem.",
    },
  },
  {
    id: "gemini-deep-think-2025",
    eraId: "era-5",
    year: 2025,
    shortTitle: "Gemini Deep Think & Era of Experience",
    title: "Gemini 2.5 & 3 Deep Think (IMO/ICPC Gold) & Welcome to the Era of Experience",
    authors: "Google DeepMind; David Silver & Richard S. Sutton (2025–2026)",
    venue: "IMO 2025 Gold Certified / ICPC 2025 / DeepMind Monograph (2025–2026)",
    url: "https://deepmind.google/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/",
    readingMinutes: 13,
    oneLineThesis:
      "Reunited AlphaGo's search spirit with frontier multimodal LLMs: parallel multi-hypothesis thinking + multi-step RL earned an official IMO 2025 Gold Medal (35/42) in pure natural language within 4.5 hours.",
    sections: [
      {
        id: "dt-s1",
        sectionRef: "IMO 2025 & ICPC 2025 · Parallel Thinking + Multi-Step RL",
        heading: "From 3 days in Lean 4 (IMO 2024) to 4.5 hours in natural language (IMO 2025 Gold)",
        excerpt:
          "An advanced version of Gemini with Deep Think solved 5 of 6 problems at the 2025 International Mathematical Olympiad perfectly, earning an officially certified 35/42 Gold Medal score end-to-end in natural language within the 4.5-hour competition limit—and a related variant solved 10 of 12 problems at the 2025 ICPC World Finals (including a problem no human team cracked).",
        annotation:
          "Rather than swapping out the backbone, Deep Think layers an RL-trained 'thinking policy' and parallel inference runtime over Gemini's sparse MoE Transformer—spawning multiple competing hypotheses simultaneously, critiquing, executing code/tests (for ICPC), and synthesizing revisions.",
        keyTakeaways: [
          "Gemini 2.5 Deep Think jumped from 21.6% (2.5 Pro) to ~34.8% on Humanity's Last Exam (no tools) and ~87–88% on LiveCodeBench v6.",
          "Gemini 3 Deep Think pushed HLE further to ~41% and ARC-AGI-2 to ~45.1% with code execution.",
        ],
      },
      {
        id: "dt-s2",
        sectionRef: "Silver & Sutton (Apr 2025) · Welcome to the Era of Experience",
        heading: "Closing the 10-year circle from AlphaGo to continuous experiential agents",
        excerpt:
          "Human-curated internet data is finite and caps AI at human imitation. The next leap requires agents inhabiting continuous streams of experience, acting autonomously through tools and code, grounded in real-world outcomes rather than bounded human-preference proxies.",
        annotation:
          "Read side by side with AlphaGo (2016), this completes the entire decade-long arc: AlphaGo proved self-generated experience + search surpasses human grandmasters in Go; Deep Think + RLVR + tool execution bring that same engine to mathematics, software engineering, and open scientific discovery.",
        keyTakeaways: [
          "Four pillars: (1) Streams of Experience, (2) Autonomous Action, (3) Grounded Rewards, (4) Beyond Human Reasoning.",
          "RL is no longer a thin final polish ('alignment')—it is the primary compute scaling axis alongside pretraining and parallel inference.",
        ],
      },
    ],
    equations: [
      {
        title: "Three Axes of Modern AI Compute Scaling",
        latex:
          "\\text{Capability} \\;\\propto\\; F\\Big(\\underbrace{C_{\\text{pretrain}}}_{\\text{human data}},\\; \\underbrace{C_{\\text{RL-post}}}_{\\text{verifiable experience}},\\; \\underbrace{C_{\\text{parallel-test}}}_{\\text{branch, verify, revise}}\\Big)",
        intuition:
          "Progress is now driven jointly by pretraining scale, on-policy RL experience (GRPO/DAPO/GSPO/TTRL), and parallel test-time hypothesis synthesis (Deep Think).",
        terms: [
          { symbol: "C_pretrain", meaning: "Broad world priors learned from internet corpora" },
          { symbol: "C_RL-post", meaning: "Policy optimization against grounded verifiers, compilers & critics" },
          { symbol: "C_parallel-test", meaning: "Parallel candidate exploration, execution feedback & cross-revision at inference" },
        ],
      },
    ],
    tables: [
      {
        caption: "Olympiad & Frontier Reasoning Leap (2024 -> 2026)",
        sourceRef: "Google DeepMind IMO 2024/2025 & Model Cards (2025–2026)",
        columns: ["System", "Benchmark / Contest", "Score / Medal", "Time & Translation Constraint"],
        rows: [
          ["AlphaProof + AG2 (2024)", "IMO 2024 (Formal Lean 4)", "28 / 42 (Silver)", "2–3 days; manual Lean translation"],
          ["Gemini 2.5 Pro (2025)", "Humanity's Last Exam (no tools)", "21.6%", "Single sequential thinking pass"],
          ["Gemini 2.5 Deep Think (2025)", "IMO 2025 (Official Certified)", "35 / 42 (Gold, 5/6)", "4.5h official limit; end-to-end natural language"],
          ["Gemini 2.5 Deep Think (2025)", "ICPC 2025 World Finals", "10 / 12 (Gold std)", "5h limit; multi-agent code & terminal feedback"],
          ["Gemini 2.5 Deep Think (2025)", "HLE / LiveCodeBench v6", "~34.8% / ~87–88%", "Parallel hypothesis thinking"],
          ["Gemini 3 Deep Think (2025–26)", "HLE / ARC-AGI-2 (w/ code)", "~41% / ~45.1%", "Next-gen parallel RL reasoning"],
        ],
        highlightRow: 2,
      },
    ],
    chart: {
      title: "Humanity's Last Exam (HLE) Progression Without Tools",
      sourceRef: "Google DeepMind Model Cards (2025–2026)",
      unit: "%",
      items: [
        { label: "Gemini 2.5 Pro", value: 21.6 },
        { label: "Gemini 2.5 Deep Think", value: 34.8 },
        { label: "Gemini 3 Deep Think", value: 41.0, accent: true },
      ],
    },
    quiz: {
      id: "quiz-deepthink",
      question:
        "What major operational breakthrough separated Gemini Deep Think at IMO 2025 (35/42 Gold) from AlphaProof at IMO 2024 (28/42 Silver)?",
      options: [
        "Deep Think used a smaller neural network with no RL.",
        "Deep Think operated end-to-end in natural language directly from official problem statements within the 4.5-hour human time limit, using parallel thinking and multi-step RL without manual Lean 4 translation.",
        "Deep Think memorized the IMO 2025 answer key from the web.",
        "Deep Think used only brute-force minimax search.",
      ],
      correctIndex: 1,
      explanation:
        "AlphaProof needed humans to formalize problems into Lean 4 and took 2–3 days; Gemini Deep Think produced grader-certified Gold proofs directly in natural language within the official 4.5-hour window.",
    },
  },
];
