import { ERAS, LESSONS } from "../data/curriculum";
import { EXPERIMENTS } from "../data/experiments";
import { PAPERS, type EraId } from "../data/papers";
import type { ProgressState } from "../lib/progress";

interface OverviewViewProps {
  progress: ProgressState;
  onSelectLesson: (lessonId: string) => void;
  onSelectPaper: (paperId: string) => void;
  onSelectEraSimulators: () => void;
  onSelectExperiments: () => void;
}

export function OverviewView({
  progress,
  onSelectLesson,
  onSelectPaper,
  onSelectEraSimulators,
  onSelectExperiments,
}: OverviewViewProps) {
  const openEraFirstLesson = (eraId: EraId) => {
    const first = LESSONS.find((l) => l.eraId === eraId);
    if (first) onSelectLesson(first.id);
  };

  const openEraFirstPaper = (eraId: EraId) => {
    const first = PAPERS.find((p) => p.eraId === eraId);
    if (first) onSelectPaper(first.id);
  };

  return (
    <div>
      <p className="eyebrow">Interactive Field Guide · 2015–2026</p>
      <h1 className="page-title">
        Reinforcement Learning: From AlphaGo to LLM Post-Training &amp; Deep Think
      </h1>
      <p className="page-lead">
        A structured technical atlas tracing how Reinforcement Learning evolved from board-game
        tree search and self-play through human-preference alignment (RLHF &amp; DPO) back to
        verifiable reasoning RL (GRPO, DAPO, DeepSeek-R1), formal proof kernels (AlphaProof), and
        parallel test-time thinking (Gemini Deep Think).
      </p>

      <div className="btn-row">
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => onSelectLesson(LESSONS[0].id)}
        >
          Start Track: Era I Lesson 1
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => onSelectPaper(PAPERS[0].id)}
        >
          Open Paper Reading Room
        </button>
        <button type="button" className="btn" onClick={onSelectEraSimulators}>
          Launch Interactive Simulators
        </button>
        <button type="button" className="btn" onClick={onSelectExperiments}>
          RTX 5090 &amp; Python Workbench
        </button>
      </div>

      <div className="metric-strip">
        <div className="metric-cell">
          <div className="metric-label">Curriculum Progress</div>
          <div className="metric-value tnum">
            {progress.completedLessons.length} / {LESSONS.length}
          </div>
          <div className="metric-note">Structured lessons across 5 eras</div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Papers Studied</div>
          <div className="metric-value tnum">
            {progress.readPapers.length} / {PAPERS.length}
          </div>
          <div className="metric-note">Extracted sections, equations &amp; tables</div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Checkpoints Passed</div>
          <div className="metric-value tnum">{progress.passedQuizzes.length}</div>
          <div className="metric-note">Inline mastery quizzes verified</div>
        </div>
        <div className="metric-cell">
          <div className="metric-label">Runnable Labs</div>
          <div className="metric-value tnum">{EXPERIMENTS.length}</div>
          <div className="metric-note">Browser Python + RTX 5090 (32 GB)</div>
        </div>
      </div>

      <h2 className="section-title">The Five-Era Historical Ledger</h2>
      <p style={{ color: "var(--ink-2)", maxWidth: "70ch", marginTop: 0 }}>
        Read the decade as a single arc: exact grounded rewards and search started in Go (Era I–II),
        detoured through noisy learned human-preference models for early chat alignment (Era III),
        and returned in full force via verifiable reasoning rewards (Era IV) and parallel test-time
        search over math, code, and real tools (Era V).
      </p>

      <div className="era-ledger">
        {ERAS.map((era) => {
          const eraLessons = LESSONS.filter((l) => l.eraId === era.id);
          const doneCount = eraLessons.filter((l) =>
            progress.completedLessons.includes(l.id)
          ).length;
          return (
            <div className="era-row" key={era.id}>
              <div className="era-year tnum">
                <strong style={{ color: "var(--ink)", display: "block" }}>{era.roman}</strong>
                {era.years}
              </div>
              <div>
                <h3 className="era-title">{era.title}</h3>
                <p className="era-sub">{era.subtitle}</p>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                  {era.flagships.map((f) => (
                    <span className="tag" key={f}>
                      {f}
                    </span>
                  ))}
                </div>
              </div>
              <div style={{ fontSize: 13, color: "var(--ink-2)" }}>
                <div>
                  <strong style={{ color: "var(--ink)" }}>Reward:</strong> {era.rewardSource}
                </div>
                <div style={{ marginTop: 4 }}>
                  <strong style={{ color: "var(--ink)" }}>Search:</strong> {era.searchRole}
                </div>
                <div className="mono tnum" style={{ marginTop: 6, fontSize: 11.5, color: "var(--ink-3)" }}>
                  Track progress: {doneCount}/{eraLessons.length} lessons
                </div>
              </div>
              <div className="btn-row" style={{ flexDirection: "column", alignItems: "stretch" }}>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => openEraFirstLesson(era.id)}
                >
                  Study Track
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => openEraFirstPaper(era.id)}
                >
                  Read Papers
                </button>
              </div>
            </div>
          );
        })}
      </div>

      <h2 className="section-title">The Paradigm Pendulum: Reward &amp; Search Evolution</h2>
      <div className="table-scroll">
        <table className="editorial-table">
          <thead>
            <tr>
              <th>Milestone</th>
              <th>Year</th>
              <th>Policy Optimizer</th>
              <th>Reward Signal</th>
              <th>Inference Search</th>
              <th>Verified Headline Result</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>AlphaGo</td>
              <td className="mono tnum">2016</td>
              <td>SL CNN + REINFORCE</td>
              <td>Exact Go win/loss</td>
              <td>PUCT MCTS + rollouts</td>
              <td className="tnum">4–1 vs. Lee Sedol (3,739 Elo)</td>
            </tr>
            <tr>
              <td>AlphaGo Zero / AlphaZero</td>
              <td className="mono tnum">2017–18</td>
              <td>MCTS Distillation</td>
              <td>Tabula rasa self-play</td>
              <td>PUCT MCTS (exact rules)</td>
              <td className="tnum">5,185 Elo; beat Stockfish 8 in 4h</td>
            </tr>
            <tr>
              <td>MuZero</td>
              <td className="mono tnum">2020</td>
              <td>Unrolled MCTS + Reanalyze</td>
              <td>Unknown env rewards</td>
              <td>Learned latent model (h,g,f)</td>
              <td className="tnum">731% Atari median (57 games)</td>
            </tr>
            <tr>
              <td>InstructGPT / DPO</td>
              <td className="mono tnum">2022–23</td>
              <td>PPO-ptx / Closed-form DPO</td>
              <td>Human pairwise preference</td>
              <td>Single forward pass</td>
              <td className="tnum">1.3B InstructGPT &gt; 175B GPT-3</td>
            </tr>
            <tr>
              <td>DeepSeek-R1 / DAPO / GSPO</td>
              <td className="mono tnum">2025</td>
              <td>Critic-free GRPO / DAPO / GSPO</td>
              <td>Verifiable math/code (RLVR)</td>
              <td>Long sequential CoT</td>
              <td className="tnum">79.8% AIME 2024; 97.3% MATH-500</td>
            </tr>
            <tr className="highlight-row">
              <td>AlphaProof &amp; Gemini Deep Think</td>
              <td className="mono tnum">2025–26</td>
              <td>TTRL + Multi-step RL</td>
              <td>Lean 4 / execution / critics</td>
              <td>MCTS &amp; parallel synthesis</td>
              <td className="tnum">IMO 2025 Gold (35/42); ICPC 10/12</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
