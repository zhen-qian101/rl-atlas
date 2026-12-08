# From AlphaGo to Gemini Deep Think: A Technical Dossier on Modern Reinforcement Learning (2015–2026)

> **Thesis:** The decade from AlphaGo (2016) to LLM reasoning RL and Gemini Deep Think (2025–2026) is not two separate histories—game-playing RL versus language-model alignment—but a single **pendulum swinging back to search + verifiable rewards**. Deep RL first mastered closed-rule board games with neural policy/value guidance and Monte Carlo Tree Search (MCTS). When RL moved to open-ended language models (RLHF), human preferences replaced exact simulators, creating a noisy reward bottleneck that prompted RL-free shortcuts like DPO. In 2024–2026, **Reinforcement Learning with Verifiable Rewards (RLVR)**, **critic-free group-relative optimization (GRPO/DAPO/GSPO)**, **formal theorem provers (AlphaProof)**, **evolutionary code search (AlphaEvolve)**, and **parallel test-time thinking (Gemini Deep Think)** closed the circle—reuniting neural priors, long-horizon RL, and inference-time search on open-ended mathematical, algorithmic, and scientific domains.

---

## 1. Taxonomy of the Five Eras

| Era | Period | Core Paradigm | Reward Source | Search / Test-Time Compute | Flagship Milestones |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **I. Deep Value & Policy Foundations** | 2015–2017 | Deep Q-learning, SL+RL hybrid self-play, trust-region / clipped policy gradients | Game scores, board win/loss, dense control rewards | MCTS + rollouts (AlphaGo); none (DQN/PPO) | DQN (*Nature* 2015), AlphaGo (*Nature* 2016), TRPO (2015), PPO (2017) |
| **II. Tabula Rasa Self-Play & World Models** | 2017–2020 | Pure self-play without human priors; planning with learned latent dynamics | Exact sparse win/loss or unknown Atari rewards | PUCT MCTS over exact rules (AlphaZero) or learned latent model (MuZero) | AlphaGo Zero (*Nature* 2017), AlphaZero (*Science* 2018), MuZero (*Nature* 2020) |
| **III. Human Alignment & Preference Optimization** | 2017–2023 | Reward modeling from pairwise human comparisons; KL-regularized policy optimization; offline preference learning | Learned Bradley-Terry Reward Models (ORM/PRM) & AI feedback | Single-pass decoding (RLHF/DPO) or Best-of-N reranking (PRM800K) | Christiano et al. (2017), InstructGPT (2022), Constitutional AI (2022), PRM800K (2023), DPO (2023) |
| **IV. Verifiable Rewards & Reasoning RL** | 2024–2025 | Large-scale RLVR with rule/compiler/math verifiers; critic-free group-relative optimization; emergent long CoT | Deterministic outcome/format verifiers (unit tests, exact math grading) | Long sequential chain-of-thought (self-verification, backtracking) | DeepSeekMath / GRPO (2024), OpenAI o1 (2024), Tulu 3 RLVR (2024), DeepSeek-R1 (2025), DAPO / Dr. GRPO / GSPO (2025) |
| **V. Formal Verification, Parallel Search & Experience** | 2024–2026 | Test-time RL in formal proof assistants; LLM evolutionary code search; parallel multi-hypothesis reasoning policies | Formal proof kernels (Lean 4), automated code evaluators, execution feedback & critics | AlphaZero MCTS in Lean 4; evolutionary populations; parallel thinking & revision swarms | AlphaProof (*Nature* 2025), AlphaEvolve (2025), Gemini 2.5 & 3 Deep Think (2025–2026), Silver & Sutton *Era of Experience* (2025) |

---

## 2. Era I — Deep Value & Policy Foundations (2015–2017)

### 2.1 DQN (Mnih et al., *Nature* 2015)
- **Core breakthrough:** Stabilized off-policy Q-learning with deep convolutional function approximators using two mechanisms: **(1) Experience Replay** (breaking temporal correlations in SGD mini-batches) and **(2) Periodic Target Networks** ($\theta^-$ held fixed for $C$ steps to prevent moving-target divergence).
- **Loss function:**
  $$L_i(\theta_i) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}}\left[\left(r + \gamma \max_{a'} Q(s', a'; \theta_i^-) - Q(s, a; \theta_i)\right)^2\right]$$
- **Historical role:** Proved end-to-end pixels-to-actions RL could surpass human play across Atari 2600 (29 of 49 games >75% human level, 23 superhuman), launching modern Deep RL.

### 2.2 AlphaGo (Silver et al., *Nature* 2016)
- **Problem:** Go has state space $\approx 10^{170}$ and branching factor $b \approx 250$, defeating pure alpha-beta search (Stockfish-style) because no hand-crafted heuristic reliably evaluates middle-game positions.
- **Four-component pipeline:**
  1. **SL Policy Network** $p_\sigma(a|s)$: 13-layer CNN trained on 30M KGS human expert positions (57.0% move-prediction accuracy; fast rollout policy $p_\pi$ reached 24.2% at 2 µs/move).
  2. **RL Policy Network** $p_\rho(a|s)$: Initialized from $p_\sigma$ and improved via REINFORCE self-play against randomly sampled prior checkpoints (winning >80% against $p_\sigma$).
  3. **Value Network** $v_\theta(s)$: Trained on 30M distinct self-play positions (one position per game to avoid overfitting correlated moves) to predict game outcome $z \in \{-1, +1\}$.
  4. **Asynchronous PUCT MCTS:** Combines neural priors $P(s,a)$, neural leaf evaluations $v_\theta(s_L)$, and fast rollouts $z_L$ via:
     $$a_t = \arg\max_a \left( Q(s_t, a) + c_{\text{puct}} P(s_t, a) \frac{\sqrt{\sum_b N(s_t, b)}}{1 + N(s_t, a)} \right)$$
- **Milestones:** Defeated European champion Fan Hui 5–0 (Oct 2015) and 18-time world champion Lee Sedol 4–1 (Mar 2016), including Game 2 **Move 37** (a 1-in-10,000 shoulder hit human experts thought impossible until the board unfolded).

### 2.3 TRPO & PPO (Schulman et al., 2015; arXiv:1707.06347, 2017)
- **Why policy gradients broke:** Standard REINFORCE suffers high variance and catastrophic policy collapse if a single gradient step moves $\pi_\theta$ too far from the data-collecting policy $\pi_{\theta_{\text{old}}}$.
- **TRPO** constrained the KL divergence $\bar{D}_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta) \le \delta$ using second-order conjugate gradients and Fisher-vector products—accurate but complex and incompatible with architectures sharing policy/value weights or dropout.
- **PPO** replaced second-order constraints with a first-order **clipped surrogate objective** using probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ and Generalized Advantage Estimation $\hat{A}_t^{\text{GAE}(\gamma,\lambda)}$:
  $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\Big( r_t(\theta) \hat{A}_t,\; \operatorname{clip}\big(r_t(\theta), 1-\varepsilon, 1+\varepsilon\big) \hat{A}_t \Big) \right]$$
- **Why clipping works:** When $\hat{A}_t > 0$, probability increases are capped once $r_t > 1+\varepsilon$; when $\hat{A}_t < 0$, decreases are capped once $r_t < 1-\varepsilon$. Because it uses ordinary Adam/SGD, PPO scaled seamlessly from MuJoCo locomotion to Dota 2 (OpenAI Five) and later to 175B-parameter RLHF (InstructGPT).

---

## 3. Era II — Tabula Rasa Self-Play & Learned World Models (2017–2020)

### 3.1 AlphaGo Zero (Silver et al., *Nature* 2017)
- **Key simplification:** Deleted *all* human game records, handcrafted board features (48 planes → 17 raw stone-history planes), separate policy/value CNNs, and fast Monte Carlo rollouts.
- **Architecture & Loss:** A single dual-headed residual tower $f_\theta(s) = (\mathbf{p}, v)$ (20 or 40 ResNet blocks) trained jointly so the raw policy matches MCTS visit proportions $\boldsymbol{\pi}$ and value predicts eventual game outcome $z$:
  $$\ell(\theta) = (z - v)^2 - \boldsymbol{\pi}^\top \log \mathbf{p} + c\|\theta\|^2$$
- **Policy Iteration Interpretation:** MCTS acts as a **policy improvement operator** ($\boldsymbol{\pi}$ is strictly stronger than raw $\mathbf{p}$), and supervised gradient descent distills the search policy back into $f_\theta$, creating a self-amplifying flywheel.

#### Authentic AlphaGo Elo Progression (*Nature* 2017)

| System | Human Data Used | Network Architecture | Self-Play Games | Reported Elo |
| :--- | :--- | :--- | :--- | :--- |
| **AlphaGo Fan** (2015) | 30M KGS moves | Separate 13-layer SL/RL policy & value CNNs | ~1.2M + SL | **3,144** |
| **AlphaGo Lee** (2016) | 30M KGS moves | Distributed CNNs + fast rollouts | ~30M positions | **3,739** |
| **AlphaGo Master** (2017) | Human games + ResNet | Upgraded features + ResNet | Millions | **4,858** |
| **AlphaGo Zero (3 days)** | **Zero** | Single 20-block dual-head ResNet | 4.9M | > AlphaGo Lee (100–0) |
| **AlphaGo Zero (40 days)** | **Zero** | Single 40-block dual-head ResNet | 29.0M | **5,185** (89–11 vs Master) |

### 3.2 AlphaZero (Silver et al., *Science* 2018; arXiv:1712.01815)
- Generalized AlphaGo Zero across **Go, Chess, and Shogi** with one unified algorithm:
  - Removed Go-specific dihedral board symmetries (invalid in Chess/Shogi).
  - Replaced binary win/loss with expected outcome supporting draws.
  - Replaced the tournament gatekeeper with continuous self-play from the single newest network.
- **Compute to superhuman mastery (5,000 TPU v1 self-play + 64 TPU v2 training):**
  - **Chess:** Surpassed Stockfish 8 after **4 hours** (300k steps); 28 wins, 72 draws, 0 losses in 100-game match (at 1 min/move, searching only ~60k positions/sec vs Stockfish's ~60M positions/sec—a 1,000× search-efficiency gain from neural evaluation!).
  - **Shogi:** Surpassed Elmo after **2 hours**.
  - **Go:** Surpassed AlphaGo Zero (3-day) after **8 hours**.

### 3.3 MuZero (Schrittwieser et al., *Nature* 2020; arXiv:1911.08265)
- **Removing the final assumption:** AlphaZero still required a *perfect rules simulator* to expand MCTS nodes. Real-world robotics, Atari video games, and open domains lack exact known transition dynamics.
- **Value-Equivalent Latent World Model:** Instead of reconstructing high-dimensional pixels $o_{t+k}$ (which wastes capacity on irrelevant background textures), MuZero learns three neural functions grounded solely in quantities required for planning:
  1. **Representation:** $s^0 = h_\theta(o_1, \dots, o_t)$
  2. **Dynamics:** $(r^k, s^k) = g_\theta(s^{k-1}, a^k)$
  3. **Prediction:** $(\mathbf{p}^k, v^k) = f_\theta(s^k)$
- **Joint unroll loss over $K=5$ imagined steps** predicting policy $\boldsymbol{\pi}_{t+k}$, bootstrapped $n$-step value $z_{t+k}$ ($n=10, \gamma=0.997$ on Atari), and immediate reward $u_{t+k}$:
  $$\ell_t(\theta) = \sum_{k=0}^{K} \left[ \ell^r(u_{t+k}, r_t^k) + \ell^v(z_{t+k}, v_t^k) + \ell^p(\boldsymbol{\pi}_{t+k}, \mathbf{p}_t^k) \right] + c\|\theta\|^2$$
- **Authentic Benchmark Results (*Nature* 2020 / arXiv:1911.08265):**
  - Matched or slightly exceeded AlphaZero in Go, Chess, and Shogi *without ever being given the rules* (even with 16 ResNet blocks vs AlphaZero's 20).
  - On 57 Atari games (200M frames budget), **MuZero Reanalyze** achieved **731% median human-normalized score** (vs IMPALA **192%**, Rainbow **231%**, LASER **431%**), beating prior SOTA model-free R2D2 on 42/57 games.

---

## 4. Era III — Human Alignment & Preference Optimization (2017–2023)

### 4.1 Deep RL from Human Preferences & InstructGPT (Christiano et al., 2017; Ouyang et al., NeurIPS 2022 / arXiv:2203.02155)
- **The alignment gap:** Next-token prediction (pretraining) optimizes internet likelihood, not helpfulness, truthfulness, or instruction-following.
- **The 3-Stage RLHF Pipeline (InstructGPT):**
  1. **SFT ($\pi^{\text{SFT}}$):** Fine-tune GPT-3 on ~13k human-written prompt–demonstration pairs.
  2. **Reward Model ($r_\phi$):** Train a 6B scalar reward head on ~33k prompts with ranked $K$-way completions ($4 \le K \le 9$, yielding $\binom{K}{2}$ pairs) via the **Bradley-Terry** pairwise cross-entropy loss:
     $$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]$$
  3. **RL Fine-Tuning (PPO-ptx):** Optimize the policy with PPO against $r_\phi$, constrained by a per-token KL divergence penalty back to $\pi^{\text{SFT}}$ (to stop reward hacking) plus a pretraining gradient mix ($\gamma \log \pi_\theta(x)$ to prevent "alignment tax" regressions on NLP benchmarks):
     $$J(\theta) = \mathbb{E}_{(x,y)\sim \pi_\theta}\left[ r_\phi(x, y) - \beta \log \frac{\pi_\theta(y|x)}{\pi^{\text{SFT}}(y|x)} \right] + \gamma \mathbb{E}_{x \sim D_{\text{pretrain}}}[\log \pi_\theta(x)]$$
- **Landmark finding:** Human evaluators preferred outputs from the **1.3B-parameter InstructGPT** over the **175B-parameter GPT-3**—demonstrating that post-training alignment unlocks ~100× effective parameter efficiency on user intent.

### 4.2 Constitutional AI (Bai et al., 2022) & Process Supervision / PRM800K (Lightman et al., 2023 / arXiv:2305.20050)
- **Constitutional AI (RLAIF):** Replaced costly human harmfulness labeling with AI critique/revision guided by an explicit written constitution, feeding synthetic preference pairs into RM+PPO.
- **Outcome vs. Process Reward Models (Lightman et al., *Let's Verify Step by Step*, ICLR 2024):**
  - **ORM** scores only whether the final answer is right—allowing *false positives* (lucky right answer from flawed algebra).
  - **PRM** scores every intermediate reasoning step ($+1$ / $0$ / $-1$), trained on **PRM800K** (800,000 step-level human labels across 75,000 solutions).
  - **Authentic Best-of-1,860 results on MATH (500-problem test split—the origin of today's MATH-500 benchmark!):**
    - Majority Voting: **69.6%**
    - Outcome Reward Model (ORM): **72.4%**
    - Process Reward Model (PRM): **78.2%** (and active learning proved **2.6× more label-efficient**).

### 4.3 Direct Preference Optimization — DPO (Rafailov et al., NeurIPS 2023 / arXiv:2305.18290)
- **Insight:** The KL-regularized RLHF objective has a closed-form analytical optimum:
  $$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x, y)\right) \iff r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$
- Substituting this exact reparameterization into the Bradley-Terry likelihood cancels the intractable partition function $Z(x)$ completely:
  $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$
- **Why DPO swept open-source AI (2023–2024):** Eliminated the separate Reward Model, Critic network, and brittle online PPO rollouts—reducing memory by ~2× and turning preference alignment into stable binary cross-entropy.
- **Fundamental limitation revealed in 2024–2025:** Standard DPO is **offline/off-policy**—it cannot explore new reasoning chains beyond its static dataset $(y_w, y_l)$ and suffers distribution shift on long multi-step reasoning tasks. Online RL was poised for a comeback.

---

## 5. Era IV — Verifiable Rewards & Reasoning RL (2024–2025)

### 5.1 DeepSeekMath & GRPO (Shao et al., Feb 2024 / arXiv:2402.03300)
- **The PPO memory bottleneck at LLM scale:** Standard PPO requires holding **four LLM-sized models** simultaneously in VRAM (Policy $\pi_\theta$, Reference $\pi_{\text{ref}}$, Reward Model $r_\phi$, and Value/Critic network $V_\psi$). Worse, training an accurate per-token Critic $V_\psi$ when reward only arrives at the final token is notoriously noisy.
- **Group Relative Policy Optimization (GRPO):** Drops the Critic network entirely! For each prompt $q$, sample a group of $G$ completions $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot|q)$, score each with reward $r_i$, and compute a **group-normalized advantage**:
  $$\hat{A}_{i,t} = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon_{\text{std}}}$$
- **Objective (DeepSeekMath Eq. 3)** with per-token clipping and Schulman's non-negative unbiased $k_3$ KL estimator:
  $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\left(\rho_{i,t}\hat{A}_{i,t},\; \operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\right) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right) \right]$$
  $$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - 1$$

### 5.2 RLVR, OpenAI o1 & DeepSeek-R1 (Sep 2024 – Jan 2025; arXiv:2411.15124, arXiv:2501.12948)
- **Paradigm shift:** OpenAI o1 (Sep 2024) revealed **test-time compute scaling** via hidden RL-trained chain-of-thought. AllenAI's **Tulu 3** (Lambert et al., Nov 2024) formalized **RLVR (Reinforcement Learning with Verifiable Rewards)**—replacing learned neural reward models with deterministic binary graders (exact math answer match, unit-test pass/fail, instruction-constraint check), eliminating reward hacking!
- **DeepSeek-R1-Zero (Jan 2025):** Applied pure GRPO directly to base DeepSeek-V3-Base (671B MoE) with **zero SFT** and only two rule-based rewards: accuracy + `<think>...</think>` format compliance.
  - **Emergent Reasoning Behaviors:** Without ever being taught *how* to think, R1-Zero spontaneously scaled its thinking length from hundreds to >10,000 tokens, invented self-verification, backtracking, and the famous **"Aha moment"** (*"Wait, wait. Wait. That's an aha moment I can flag here..."*).
  - **AIME 2024 trajectory:** Pass@1 surged from **15.6%** → **71.0%** (majority@16 reached **86.7%**, matching OpenAI o1-0912).
- **DeepSeek-R1 (4-stage pipeline):** Cold-start SFT (thousands of clean CoT trajectories to cure R1-Zero's language-mixing/readability issues) → Reasoning RL (GRPO + language-consistency reward) → Rejection Sampling + general SFT (800k samples) → Second RL stage (verifiable + helpfulness/safety).
- **Authentic DeepSeek-R1 Benchmark Table (arXiv:2501.12948):**

| Model | AIME 2024 (Pass@1) | MATH-500 (Pass@1) | GPQA Diamond | Codeforces Elo | MMLU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DeepSeek-V3 (Base/Chat) | 39.2% | 90.2% | 59.1% | 1,134 | 88.5% |
| OpenAI o1-mini | 63.6% | 90.0% | 60.0% | 1,820 | 85.2% |
| OpenAI o1-1217 | 79.2% | 96.4% | **75.7%** | **2,061** | **91.8%** |
| **DeepSeek-R1 (671B MoE)** | **79.8%** | **97.3%** | 71.5% | 2,029 (96.3%) | 90.8% |
| **DeepSeek-R1-Distill-Qwen-32B** | 72.6% | 94.3% | 62.1% | 1,691 | — |
| **DeepSeek-R1-Distill-Qwen-7B** | 55.5% | 92.8% | 49.1% | 1,189 | — |

- **Crucial Distillation Discovery:** For small models (1.5B–32B), distilling reasoning traces from a giant RL-trained teacher initially outperformed running pure RL from scratch on the small model—yet pure RL on strong base models remained essential to push the intelligence ceiling forward.

### 5.3 Post-GRPO Surgery: DAPO, Dr. GRPO & GSPO (2025)
In March–July 2025, three landmark papers uncovered subtle mathematical biases hidden inside vanilla GRPO:

1. **DAPO (ByteDance Seed, Mar 2025, arXiv:2503.14476):** Reached **50% on AIME 2024** using Qwen2.5-32B-Base in half the steps via four targeted fixes:
   - **Clip-Higher** ($\varepsilon_{\text{low}}=0.20,\; \varepsilon_{\text{high}}=0.28$): Standard symmetric clipping choked low-probability "exploration / forking" tokens, causing entropy collapse.
   - **Dynamic Sampling:** Discard prompts where all $G$ rollouts are correct ($r_i=1$) or all wrong ($r_i=0$) because $\hat{A}_i \equiv 0$ wastes gradient compute; refill batches until informative groups fill the budget.
   - **Token-Level Policy Gradient Loss:** Replace per-response $\frac{1}{G}\sum_i \frac{1}{|o_i|}\sum_t$ with global token average $\frac{1}{\sum_i |o_i|}\sum_i \sum_t$, preventing long noisy trajectories from diluting gradient weight per token.
   - **Overlong Reward Shaping + No KL ($\beta=0$):** Soft length penalty + masking truncated rollouts; removing KL freed the reasoning model to diverge dramatically from its base distribution.
2. **Dr. GRPO (Liu et al., Mar 2025, arXiv:2503.20783):** Proved mathematically that vanilla GRPO contains **two structural biases**:
   - **Response-length bias ($\frac{1}{|o_i|}$):** When an answer is *wrong* ($\hat{A}_i < 0$), dividing by $|o_i|$ makes longer wrong answers suffer *smaller per-token penalties*—actively incentivizing rambling incorrect outputs! Removing $\frac{1}{|o_i|}$ (dividing by a fixed constant max-length) cut incorrect response length from ~2,000 tokens to ~950 tokens at identical accuracy.
   - **Difficulty bias ($\div \operatorname{std}(r)$):** Dividing by group standard deviation over-weights extreme easy/hard questions (where variance is tiny) relative to medium-difficulty questions. Removing $\operatorname{std}$ normalization yields an unbiased policy gradient estimator.
3. **GSPO — Group Sequence Policy Optimization (Qwen Team, Jul 2025, arXiv:2507.18071):** Identified a granularity mismatch in GRPO: rewards are assigned at the **sequence level**, but importance ratios $\rho_{i,t}$ are computed per-token—which destabilizes Mixture-of-Experts (MoE) routing when expert activation shifts between $\pi_{\theta_{\text{old}}}$ and $\pi_\theta$. GSPO defines a **length-normalized sequence-level importance ratio** (geometric mean of token ratios):
   $$s_i(\theta) = \left(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}\right)^{\!1/|o_i|} = \exp\!\left(\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \log \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}\right)$$
   clipping cleanly at the sequence level and powering Qwen3-series MoE RL stability.

---

## 6. Era V — Formal Verification, Parallel Search & The Era of Experience (2024–2026)

### 6.1 AlphaProof & AlphaGeometry 2 (Hubert et al., *Nature* 2025; IMO 2024)
- **The bridge from AlphaZero to Olympiad math:** Coupled a pre-trained Gemini-based policy/value network directly to the **Lean 4 formal theorem prover**, where Lean's type-checker serves as an **exact, unhackable verifier**.
- **Test-Time Reinforcement Learning (TTRL):** Given a hard unseen problem at competition time, AlphaProof generates millions of related problem variants, runs AlphaZero-style tree search in Lean 4, and updates its neural weights *at test time* on the problem neighborhood!
- **Result:** Combined with AlphaGeometry 2, scored **28/42 (Silver Medal standard, 1 point shy of Gold)** at IMO 2024, solving 4 of 6 problems—including **Problem 6**, the hardest problem of the Olympiad (solved by only 5 of 609 human contestants). Required manual Lean translation and 2–3 days of compute.

### 6.2 AlphaEvolve (Novikov et al., Google DeepMind, May/Jun 2025 / arXiv:2506.13131)
- **Evolutionary LLM Coding Agent:** Pairs an ensemble of Gemini LLMs (fast Flash for breadth + Pro for deep mutation) with an evolutionary program database and **automated deterministic evaluators**.
- **Breakthrough results:**
  - Discovered a search procedure yielding a **$4 \times 4$ complex-valued matrix multiplication algorithm in 48 scalar multiplications**, beating Strassen's 1969 record (49) for the first time in 56 years.
  - Across >50 open mathematical problems, matched SOTA on ~75% and **improved best-known bounds on ~20%** (including a new lower bound of **593 spheres** for the 11-dimensional kissing number problem).
  - Delivered real production systems gains at Google: Borg data-center scheduling (+0.7% global fleet compute recovery), TPU Verilog arithmetic circuit simplification, and FlashAttention/matrix-multiply kernel speedups accelerating Gemini training itself.

### 6.3 Gemini 2.5 & Gemini 3 Deep Think (Google DeepMind, 2025–2026)
- **From sequential CoT to Parallel Thinking + Multi-Step RL:** Rather than training a separate backbone, **Deep Think** operates as a reinforcement-learned reasoning policy and inference runtime layered atop Gemini's multimodal sparse MoE Transformer.
- **Core Mechanisms:**
  - **Parallel Hypothesis Generation & Synthesis:** Spawns multiple reasoning trajectories simultaneously, explores competing proof/algorithmic avenues in parallel, cross-critiques, revises, and synthesizes candidate solutions before committing.
  - **RL for "When and How to Think":** Trained via multi-step reinforcement learning over reasoning traces, theorem proving, and execution-grounded terminal feedback (for competitive programming, multiple agents propose code, run tests in terminals, and iteratively repair).
- **Verified Frontier Milestones (2025–2026):**
  - **IMO 2025 Gold Medal (Officially Certified):** Solved **5 of 6 problems perfectly (35/42 points)**—operating **end-to-end in natural language** directly from official problem text within the **4.5-hour human time limit** (eliminating AlphaProof's manual Lean translation and 3-day runtime!).
  - **ICPC 2025 World Finals (Gold-Medal Standard):** Solved **10 of 12 problems** within the official 5-hour window, including a problem solved by zero human finalist teams.
  - **Frontier Benchmarks:** Gemini 2.5 Deep Think reached **~34.8%** on Humanity's Last Exam (HLE, no tools, vs 21.6% for 2.5 Pro) and **~87–88%** on LiveCodeBench v6; **Gemini 3 Deep Think** pushed HLE to **~41%** and ARC-AGI-2 to **~45.1%** with code execution.

### 6.4 "Welcome to the Era of Experience" (David Silver & Richard Sutton, April 2025)
- Closing the historical loop, the creator of AlphaGo (David Silver) and the father of modern RL (Richard Sutton) articulated why the "Era of Human Data" (static internet pretraining + human-preference RLHF) is hitting a ceiling, calling for four principles of the **Era of Experience**:
  1. **Streams of Experience** — continuous, lifelong agent timelines instead of stateless single-turn Q&A resets.
  2. **Autonomous Action** — direct interaction with terminals, code execution, formal verifiers, digital tools, and physical sensors.
  3. **Grounded Rewards** — learning from measurable world outcomes rather than bounded human-preference proxies.
  4. **Beyond Human Reasoning** — discovering non-human strategies and abstractions just as AlphaGo Zero discovered Move 37 and AlphaProof discovered novel formal lemmas.

---

## 7. Hands-On Learning & Open-Source Ecosystem Map

| Learning Goal | Best Reference Implementations & Tutorials | Included in `rl-atlas` |
| :--- | :--- | :--- |
| Tabular RL & Bellman intuition | Sutton & Barto *RL: An Introduction* (2nd ed.), OpenAI Spinning Up | `experiments/exp01_gridworld_qlearning.py` + In-Browser Python Lab |
| AlphaZero MCTS + Self-Play | DeepMind AlphaZero pseudocode, MiniZero (`arXiv:2310.11305`) | `experiments/exp02_alphazero_connect4.py` + Interactive PUCT Explorer |
| PPO + GAE Implementation Details | CleanRL (`ppo.py`), Costa Huang's 37 PPO Implementation Details | `experiments/exp03_ppo_cartpole.py` + PPO Clip/KL Simulator |
| Preference Alignment (DPO / ORPO) | Hugging Face `trl.DPOTrainer`, Eric Mitchell's reference DPO | `experiments/exp04_dpo_preference.py` + DPO Margin Simulator |
| Reasoning RL (GRPO / DAPO / Dr. GRPO) | `trl.GRPOTrainer` (`loss_type="dapo"` / `"dr_grpo"`), ByteDance `veRL`, OpenRLHF, Unsloth GRPO | `experiments/exp05_grpo_dapo_verifiable_math.py` + GRPO/DAPO Bias Lab |
| Test-Time Scaling & Parallel Verification | Lightman et al. `prm800k`, Hugging Face Search-and-Learn, LeanDojo | `experiments/exp06_parallel_test_time_search.py` + Scaling Curve Explorer |
