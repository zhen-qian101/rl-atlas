import { useMemo, useState } from "react";
import { MathFormula } from "./MathFormula";

type SimId = "mcts" | "ppo" | "dpo" | "grpo";

export function SimulatorsView() {
  const [sim, setSim] = useState<SimId>("grpo");

  return (
    <div>
      <p className="eyebrow">Zero-Latency Interactive Mathematics · Client-Side</p>
      <h1 className="page-title">RL Algorithm Simulators</h1>
      <p className="page-lead">
        Manipulate the core equations from AlphaGo, PPO, DPO, and GRPO/DAPO directly. Watch how
        priors, clipping thresholds, inverse temperature, and group length normalization shift
        gradients in real time.
      </p>

      <div className="section-tabs" role="tablist" aria-label="Interactive simulators">
        {(
          [
            ["mcts", "1. AlphaZero PUCT MCTS"],
            ["ppo", "2. PPO & DAPO Clipping"],
            ["dpo", "3. DPO Implicit Reward"],
            ["grpo", "4. GRPO vs. DAPO / Dr. GRPO"],
          ] as [SimId, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={sim === id}
            className={`section-tab ${sim === id ? "active" : ""}`}
            onClick={() => setSim(id)}
          >
            {label}
          </button>
        ))}
      </div>

      {sim === "mcts" && <MctsSimulator />}
      {sim === "ppo" && <PpoSimulator />}
      {sim === "dpo" && <DpoSimulator />}
      {sim === "grpo" && <GrpoSimulator />}
    </div>
  );
}

/* ---------------------------------------------------------------------------
   1. AlphaGo / AlphaZero PUCT MCTS Exploration Lab
   --------------------------------------------------------------------------- */
function MctsSimulator() {
  const [cPuct, setCPuct] = useState(1.5);
  const [sims, setSims] = useState(80);
  const [move37Prior, setMove37Prior] = useState(0.08);

  const result = useMemo(() => {
    // Move 37 has a low neural prior, yet highest true tactical value (+0.88)
    const moves = [
      { name: "Standard Joseki A", trueQ: 0.42, baseP: 0.48 },
      { name: "Standard Corner B", trueQ: 0.36, baseP: 0.36 },
      { name: "Move 37 (Novelty)", trueQ: 0.88, baseP: move37Prior },
      { name: "Local Capture C", trueQ: -0.15, baseP: 0.16 },
    ];
    const sumP = moves.reduce((acc, m) => acc + m.baseP, 0);
    const P = moves.map((m) => m.baseP / sumP);
    const N = [0, 0, 0, 0];
    const W = [0, 0, 0, 0];

    for (let s = 0; s < sims; s++) {
      const total = Math.max(1, N.reduce((a, b) => a + b, 0));
      let bestIdx = 0;
      let bestScore = -Infinity;
      for (let i = 0; i < moves.length; i++) {
        const q = N[i] === 0 ? 0 : W[i] / N[i];
        const u = (cPuct * P[i] * Math.sqrt(total)) / (1 + N[i]);
        if (q + u > bestScore) {
          bestScore = q + u;
          bestIdx = i;
        }
      }
      N[bestIdx] += 1;
      // Slight deterministic variance wave to emulate leaf evaluation noise
      const noise = Math.sin(s * 1.7 + bestIdx) * 0.06;
      W[bestIdx] += moves[bestIdx].trueQ + noise;
    }

    const totalN = Math.max(1, N.reduce((a, b) => a + b, 0));
    return moves.map((m, i) => ({
      name: m.name,
      prior: P[i],
      visits: N[i],
      pi: N[i] / totalN,
      qEst: N[i] === 0 ? 0 : W[i] / N[i],
      trueQ: m.trueQ,
    }));
  }, [cPuct, sims, move37Prior]);

  const topMcts = result.reduce((best, cur) => (cur.visits > best.visits ? cur : best), result[0]);

  return (
    <section>
      <div className="equation-panel" style={{ marginTop: 0 }}>
        <MathFormula
          latex="a_t = \arg\max_a \left( Q(s, a) + c_{\text{puct}} P(s, a) \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \right)"
          display
        />
      </div>

      <div className="lab-grid">
        <div className="control-panel">
          <div className="control-group">
            <label className="control-label">
              <span>Exploration c_puct</span>
              <strong className="tnum">{cPuct.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={0.2}
              max={4.0}
              step={0.1}
              value={cPuct}
              onChange={(e) => setCPuct(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>MCTS Simulations</span>
              <strong className="tnum">{sims}</strong>
            </label>
            <input
              type="range"
              min={8}
              max={320}
              step={4}
              value={sims}
              onChange={(e) => setSims(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>Prior P(Move 37)</span>
              <strong className="tnum">{(move37Prior * 100).toFixed(0)}%</strong>
            </label>
            <input
              type="range"
              min={0.01}
              max={0.35}
              step={0.01}
              value={move37Prior}
              onChange={(e) => setMove37Prior(Number(e.target.value))}
            />
          </div>
          <p className="metric-note" style={{ margin: 0 }}>
            <strong>Search verdict:</strong> With {sims} simulations, MCTS selects{" "}
            <span style={{ color: "var(--ink)", fontWeight: 600 }}>{topMcts.name}</span> (
            {(topMcts.pi * 100).toFixed(1)}% of visits) even though the raw policy preferred{" "}
            <em>Standard Joseki A</em>.
          </p>
        </div>

        <div className="viz-panel">
          <div className="eyebrow" style={{ marginBottom: 12 }}>
            Raw Policy Prior P(s,a) vs. MCTS Visit Policy pi(a|s)
          </div>
          <div className="table-scroll" style={{ margin: 0 }}>
            <table className="editorial-table">
              <thead>
                <tr>
                  <th>Candidate Move</th>
                  <th>Prior P</th>
                  <th>MCTS Visits N</th>
                  <th>Improved pi</th>
                  <th>Est. Q</th>
                </tr>
              </thead>
              <tbody>
                {result.map((row) => (
                  <tr
                    key={row.name}
                    className={row.name === topMcts.name ? "highlight-row" : undefined}
                  >
                    <td>{row.name}</td>
                    <td className="mono tnum">{(row.prior * 100).toFixed(1)}%</td>
                    <td className="mono tnum">{row.visits}</td>
                    <td className="mono tnum">
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <div style={{ width: 88, height: 8, background: "var(--subtle)" }}>
                          <div
                            style={{
                              width: `${Math.round(row.pi * 100)}%`,
                              height: "100%",
                              background:
                                row.name.includes("Move 37") ? "var(--accent)" : "var(--ink)",
                            }}
                          />
                        </div>
                        <span>{(row.pi * 100).toFixed(1)}%</span>
                      </div>
                    </td>
                    <td className="mono tnum">{row.qEst.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------------------
   2. PPO Clipped Surrogate & DAPO Clip-Higher Visualizer
   --------------------------------------------------------------------------- */
function PpoSimulator() {
  const [adv, setAdv] = useState(1.0);
  const [epsLow, setEpsLow] = useState(0.2);
  const [epsHigh, setEpsHigh] = useState(0.28);
  const [probeR, setProbeR] = useState(1.24);

  const W = 540;
  const H = 230;
  const padL = 48;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const rMin = 0.4;
  const rMax = 1.6;
  const yMin = -2.2;
  const yMax = 2.2;

  const sx = (r: number) => padL + ((r - rMin) / (rMax - rMin)) * (W - padL - padR);
  const sy = (y: number) => padT + (H - padT - padB) * (1 - (y - yMin) / (yMax - yMin));

  const points = useMemo(() => {
    const pts: { r: number; unclipped: number; clipped: number }[] = [];
    for (let i = 0; i <= 120; i++) {
      const r = rMin + (i / 120) * (rMax - rMin);
      const u = r * adv;
      const c = Math.min(Math.max(r, 1 - epsLow), 1 + epsHigh) * adv;
      pts.push({ r, unclipped: u, clipped: Math.min(u, c) });
    }
    return pts;
  }, [adv, epsLow, epsHigh]);

  const unclippedPath = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.r).toFixed(1)},${sy(p.unclipped).toFixed(1)}`)
    .join(" ");
  const clippedPath = points
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.r).toFixed(1)},${sy(p.clipped).toFixed(1)}`)
    .join(" ");

  const probeUnclipped = probeR * adv;
  const probeClipped = Math.min(Math.max(probeR, 1 - epsLow), 1 + epsHigh) * adv;
  const probeObj = Math.min(probeUnclipped, probeClipped);
  const isGradActive =
    (adv >= 0 && probeR <= 1 + epsHigh) || (adv < 0 && probeR >= 1 - epsLow);

  return (
    <section>
      <div className="equation-panel" style={{ marginTop: 0 }}>
        <MathFormula
          latex="L^{\text{CLIP}}(r) = \min\!\Big(r\hat{A},\; \operatorname{clip}(r,\, 1-\varepsilon_{\text{low}},\, 1+\varepsilon_{\text{high}})\hat{A}\Big)"
          display
        />
      </div>

      <div className="lab-grid">
        <div className="control-panel">
          <div className="control-group">
            <label className="control-label">
              <span>Advantage A_hat</span>
              <strong className="tnum">{adv >= 0 ? `+${adv.toFixed(1)}` : adv.toFixed(1)}</strong>
            </label>
            <input
              type="range"
              min={-1.5}
              max={1.5}
              step={0.1}
              value={adv}
              onChange={(e) => setAdv(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>Lower Clip eps_low</span>
              <strong className="tnum">{epsLow.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={0.05}
              max={0.35}
              step={0.01}
              value={epsLow}
              onChange={(e) => setEpsLow(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>Upper Clip eps_high (DAPO = 0.28)</span>
              <strong className="tnum">{epsHigh.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={0.05}
              max={0.4}
              step={0.01}
              value={epsHigh}
              onChange={(e) => setEpsHigh(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>Probe Ratio r_t(theta)</span>
              <strong className="tnum">{probeR.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={0.5}
              max={1.5}
              step={0.02}
              value={probeR}
              onChange={(e) => setProbeR(Number(e.target.value))}
            />
          </div>
          <div style={{ paddingTop: 8, borderTop: "1px solid var(--line)" }}>
            <span className={`tag ${isGradActive ? "tag-ok" : "tag-warn"}`}>
              {isGradActive ? "Gradient ACTIVE" : "CLIPPED (Gradient = 0)"}
            </span>
            <p className="metric-note" style={{ marginTop: 6 }}>
              At r = {probeR.toFixed(2)}, surrogate = {probeObj.toFixed(3)}. Compare symmetric PPO
              (0.20 / 0.20) vs. DAPO Clip-Higher (0.20 / 0.28) at r = 1.24!
            </p>
          </div>
        </div>

        <div className="viz-panel">
          <div className="eyebrow" style={{ marginBottom: 8 }}>
            Surrogate Objective L^CLIP(r) vs. Probability Ratio r
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
            {/* Clip region shading */}
            <rect
              x={sx(1 - epsLow)}
              y={padT}
              width={sx(1 + epsHigh) - sx(1 - epsLow)}
              height={H - padT - padB}
              fill="var(--accent-soft)"
              opacity="0.55"
            />
            <line x1={padL} x2={W - padR} y1={sy(0)} y2={sy(0)} stroke="var(--line-2)" />
            <line x1={sx(1)} x2={sx(1)} y1={padT} y2={H - padB} stroke="var(--line-2)" strokeDasharray="3 3" />

            <path d={unclippedPath} fill="none" stroke="var(--ink-3)" strokeWidth="1.5" strokeDasharray="5 4" />
            <path d={clippedPath} fill="none" stroke="var(--accent)" strokeWidth="2.4" />
            <circle cx={sx(probeR)} cy={sy(probeObj)} r={5} fill="var(--ink)" />

            {[0.5, 0.8, 1.0, 1.2, 1.5].map((r) => (
              <text
                key={r}
                x={sx(r)}
                y={H - 10}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--ink-3)"
              >
                {r.toFixed(1)}
              </text>
            ))}
            {[-2, -1, 0, 1, 2].map((y) => (
              <text
                key={y}
                x={padL - 8}
                y={sy(y) + 4}
                textAnchor="end"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--ink-3)"
              >
                {y}
              </text>
            ))}
          </svg>
          <div className="chart-legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: "var(--accent)" }} />
              Clipped Surrogate L^CLIP(r)
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ borderTop: "2px dashed var(--ink-3)" }} />
              Unclipped r * A
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------------------
   3. DPO Implicit Reward & Margin Visualizer
   --------------------------------------------------------------------------- */
function DpoSimulator() {
  const [beta, setBeta] = useState(0.2);
  const [logRatioW, setLogRatioW] = useState(0.9);
  const [logRatioL, setLogRatioL] = useState(-0.6);

  const rW = beta * logRatioW;
  const rL = beta * logRatioL;
  const margin = rW - rL;
  const probWin = 1 / (1 + Math.exp(-margin));
  const loss = -Math.log(Math.max(probWin, 1e-9));
  const gradWeight = 1 - probWin;

  return (
    <section>
      <div className="equation-panel" style={{ marginTop: 0 }}>
        <MathFormula
          latex="\hat{r}(x, y) = \beta \log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}, \qquad \mathcal{L}_{\text{DPO}} = -\log \sigma(\hat{r}_w - \hat{r}_l)"
          display
        />
      </div>

      <div className="lab-grid">
        <div className="control-panel">
          <div className="control-group">
            <label className="control-label">
              <span>KL Penalty beta</span>
              <strong className="tnum">{beta.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={0.05}
              max={1.0}
              step={0.05}
              value={beta}
              onChange={(e) => setBeta(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>log(pi/pi_ref) on Chosen y_w</span>
              <strong className="tnum">{logRatioW.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={-3.0}
              max={3.0}
              step={0.1}
              value={logRatioW}
              onChange={(e) => setLogRatioW(Number(e.target.value))}
            />
          </div>
          <div className="control-group">
            <label className="control-label">
              <span>log(pi/pi_ref) on Rejected y_l</span>
              <strong className="tnum">{logRatioL.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min={-3.0}
              max={3.0}
              step={0.1}
              value={logRatioL}
              onChange={(e) => setLogRatioL(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="viz-panel">
          <div className="metric-strip" style={{ margin: "0 0 18px" }}>
            <div className="metric-cell">
              <div className="metric-label">Implicit r_hat(y_w)</div>
              <div className="metric-value tnum">{rW >= 0 ? `+${rW.toFixed(3)}` : rW.toFixed(3)}</div>
            </div>
            <div className="metric-cell">
              <div className="metric-label">Implicit r_hat(y_l)</div>
              <div className="metric-value tnum">{rL >= 0 ? `+${rL.toFixed(3)}` : rL.toFixed(3)}</div>
            </div>
            <div className="metric-cell">
              <div className="metric-label">DPO Loss</div>
              <div className="metric-value tnum">{loss.toFixed(3)}</div>
            </div>
            <div className="metric-cell">
              <div className="metric-label">Grad Weight sigma(-Delta)</div>
              <div className="metric-value tnum">{(gradWeight * 100).toFixed(1)}%</div>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: 13.5, color: "var(--ink-2)" }}>
            <strong style={{ color: "var(--ink)" }}>Failure mode watch:</strong> Try setting{" "}
            <code className="mono">log(pi/pi_ref)</code> on <em>both</em> chosen (-0.5) and
            rejected (-2.5) to negative values! Notice DPO Loss still looks great because the margin
            is positive—even though the model is pushing down the likelihood of the preferred
            response! This off-policy likelihood displacement motivated online RLVR.
          </p>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------------------
   4. GRPO vs. DAPO vs. Dr. GRPO Interactive Group Advantage & Length-Bias Lab
   --------------------------------------------------------------------------- */
interface RolloutItem {
  id: number;
  correct: boolean;
  length: number;
}

const INITIAL_GROUP: RolloutItem[] = [
  { id: 1, correct: true, length: 320 },
  { id: 2, correct: true, length: 580 },
  { id: 3, correct: false, length: 240 },
  { id: 4, correct: false, length: 1950 },
  { id: 5, correct: false, length: 420 },
  { id: 6, correct: true, length: 490 },
  { id: 7, correct: false, length: 1620 },
  { id: 8, correct: false, length: 310 },
];

function GrpoSimulator() {
  const [group, setGroup] = useState<RolloutItem[]>(INITIAL_GROUP);

  const stats = useMemo(() => {
    const rewards: number[] = group.map((g) => (g.correct ? 1 : 0));
    const mean = rewards.reduce((a, b) => a + b, 0) / group.length;
    const variance = rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / group.length;
    const std = Math.sqrt(variance);
    const totalTokens = group.reduce((a, g) => a + g.length, 0);
    const zeroVariance = std < 1e-6;
    const maxLen = 2048;

    const rows = group.map((g) => {
      const r = g.correct ? 1 : 0;
      const grpoAdv = zeroVariance ? 0 : (r - mean) / std;
      const drAdv = r - mean;
      // Effective per-token gradient weight magnitude (scaled x1000 for crisp display)
      const grpoPerToken = zeroVariance ? 0 : (grpoAdv / (group.length * g.length)) * 1000;
      const dapoPerToken = zeroVariance ? 0 : (grpoAdv / totalTokens) * 1000;
      const drPerToken = (drAdv / (group.length * maxLen)) * 1000;
      return { ...g, r, grpoAdv, drAdv, grpoPerToken, dapoPerToken, drPerToken };
    });

    return { mean, std, totalTokens, zeroVariance, rows };
  }, [group]);

  const toggleCorrect = (id: number) =>
    setGroup((prev) => prev.map((g) => (g.id === id ? { ...g, correct: !g.correct } : g)));

  const setLength = (id: number, length: number) =>
    setGroup((prev) => prev.map((g) => (g.id === id ? { ...g, length } : g)));

  return (
    <section>
      <p style={{ color: "var(--ink-2)", marginTop: 0 }}>
        Click any rollout’s verdict badge or drag its token length. Compare how{" "}
        <strong>Vanilla GRPO</strong> dilutes the per-token penalty on rambling wrong answers (e.g.
        Rollout #4 at 1,950 tokens vs. Rollout #3 at 240 tokens), whereas{" "}
        <strong>DAPO</strong> and <strong>Dr. GRPO</strong> treat every token uniformly.
      </p>

      <div className="btn-row" style={{ marginBottom: 14 }}>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => setGroup(INITIAL_GROUP)}
        >
          Reset Mixed Group (3/8 Pass)
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => setGroup((prev) => prev.map((g) => ({ ...g, correct: false })))}
        >
          Trigger 0/8 Zero-Variance Group
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() =>
            setGroup((prev) => prev.map((g, i) => ({ ...g, correct: i === 0 })))
          }
        >
          Hard Prompt (1/8 Pass — Difficulty Bias)
        </button>
      </div>

      {stats.zeroVariance && (
        <div className="excerpt-block" style={{ borderLeftColor: "var(--warn)" }}>
          <div className="excerpt-label" style={{ color: "var(--warn)" }}>
            DAPO Dynamic Sampling Triggered
          </div>
          <p className="excerpt-annotation">
            All {group.length} rollouts received identical reward (std = 0). Vanilla GRPO produces{" "}
            <strong>zero gradient</strong> and wastes all {stats.totalTokens.toLocaleString()}{" "}
            generated tokens. DAPO drops this prompt and dynamically resamples until informative
            groups fill the batch.
          </p>
        </div>
      )}

      <div className="table-scroll">
        <table className="editorial-table">
          <thead>
            <tr>
              <th>Rollout</th>
              <th>Verifier</th>
              <th>Length |o_i|</th>
              <th>GRPO A_hat</th>
              <th>Dr. GRPO A</th>
              <th>GRPO / tok (x1e3)</th>
              <th>DAPO / tok (x1e3)</th>
              <th>Dr. GRPO / tok (x1e3)</th>
            </tr>
          </thead>
          <tbody>
            {stats.rows.map((row) => (
              <tr key={row.id}>
                <td className="mono tnum">o_{row.id}</td>
                <td>
                  <button
                    type="button"
                    className={`tag ${row.correct ? "tag-ok" : "tag-danger"}`}
                    style={{ whiteSpace: "nowrap" }}
                    onClick={() => toggleCorrect(row.id)}
                  >
                    {row.correct ? "PASS (1)" : "FAIL (0)"}
                  </button>
                </td>
                <td className="mono tnum">
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <input
                      type="range"
                      min={100}
                      max={2000}
                      step={50}
                      value={row.length}
                      style={{ width: 92 }}
                      aria-label={`Length of rollout ${row.id}`}
                      onChange={(e) => setLength(row.id, Number(e.target.value))}
                    />
                    <span>{row.length}</span>
                  </div>
                </td>
                <td className="mono tnum">{row.grpoAdv.toFixed(2)}</td>
                <td className="mono tnum">{row.drAdv.toFixed(2)}</td>
                <td
                  className="mono tnum"
                  style={{
                    color: !row.correct && row.length > 1000 ? "var(--danger)" : "var(--ink)",
                    fontWeight: !row.correct && row.length > 1000 ? 600 : 400,
                  }}
                >
                  {row.grpoPerToken.toFixed(3)}
                </td>
                <td className="mono tnum">{row.dapoPerToken.toFixed(3)}</td>
                <td className="mono tnum">{row.drPerToken.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
