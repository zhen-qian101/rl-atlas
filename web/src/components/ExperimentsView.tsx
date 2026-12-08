import { useState, type ChangeEvent } from "react";
import { EXPERIMENTS, type ExperimentSpec } from "../data/experiments";
import { REFERENCE_RUNS } from "../data/referenceRuns";
import { runPythonInBrowser } from "../lib/pyodide";
import {
  estimateRtx5090Vram,
  RTX_5090_VRAM_GB,
  type PrecisionMode,
  type TrainingMethod,
} from "../lib/vram";
import { TelemetryLineChart, type TelemetryData } from "./SvgCharts";

interface ExperimentsViewProps {
  selectedExperimentId: string;
  onSelectExperiment: (id: string) => void;
}

export function ExperimentsView({
  selectedExperimentId,
  onSelectExperiment,
}: ExperimentsViewProps) {
  const exp: ExperimentSpec =
    EXPERIMENTS.find((e) => e.id === selectedExperimentId) ?? EXPERIMENTS[0];

  const [code, setCode] = useState(exp.browserPythonSnippet);
  const [pyOut, setPyOut] = useState(
    'Click "Run in Browser (Pyodide)" to execute real Python + NumPy code right inside this Cloudflare page.'
  );
  const [pyRunning, setPyRunning] = useState(false);

  const [telemetry, setTelemetry] = useState<TelemetryData | null>(
    () => REFERENCE_RUNS[exp.id] ?? null
  );
  const [telemetrySource, setTelemetrySource] = useState<string>(
    `Built-in verified run (${exp.scriptPath})`
  );
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  // RTX 5090 VRAM estimator controls
  const [modelB, setModelB] = useState(3.0);
  const [method, setMethod] = useState<TrainingMethod>("dapo");
  const [precision, setPrecision] = useState<PrecisionMode>("bf16_lora");
  const [groupSize, setGroupSize] = useState(8);
  const [maxSeqLen, setMaxSeqLen] = useState(1024);

  const vram = estimateRtx5090Vram({
    modelBillions: modelB,
    method,
    precision,
    groupSize,
    maxSeqLen,
    batchSize: 4,
  });

  const handleRunBrowserPython = async () => {
    setPyRunning(true);
    setPyOut("Loading Pyodide WebAssembly + NumPy...");
    try {
      const res = await runPythonInBrowser(code, (msg) => setPyOut(msg));
      const text = res.stderr ? `${res.stdout}\n[stderr]\n${res.stderr}` : res.stdout;
      setPyOut(`${text.trim()}\n\n— Executed in ${res.durationMs} ms (Pyodide WASM + NumPy)`);
    } catch (err) {
      setPyOut(
        `Browser Pyodide failed (${err instanceof Error ? err.message : String(err)}).\n` +
          `Run locally instead:\n  ${exp.cpuCommand}`
      );
    } finally {
      setPyRunning(false);
    }
  };

  const handleUploadTelemetry = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const raw = await file.text();
      const parsed = JSON.parse(raw) as TelemetryData;
      if (!Array.isArray(parsed.steps) || !parsed.series_labels) {
        throw new Error("File does not match rl-atlas TelemetryRun JSON schema.");
      }
      setTelemetry(parsed);
      setTelemetrySource(`Desktop upload: ${file.name}`);
      setTelemetryError(null);
    } catch (err) {
      setTelemetryError(err instanceof Error ? err.message : String(err));
    }
  };

  const copyCommand = async (cmd: string, label: string) => {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCmd(label);
      setTimeout(() => setCopiedCmd(null), 1800);
    } catch {
      setCopiedCmd(null);
    }
  };

  return (
    <div>
      <p className="eyebrow">Hands-On Labs · Browser Python + Desktop NVIDIA RTX 5090 (32 GB)</p>
      <h1 className="page-title">Experiments &amp; RTX 5090 Workbench</h1>
      <p className="page-lead">
        Run compact Python + NumPy demos directly inside your browser via WebAssembly, inspect
        verified telemetry from our repository scripts, or launch full{" "}
        <code className="mono">bf16</code> PyTorch / TRL training runs on your desktop{" "}
        <strong>NVIDIA RTX 5090 (Blackwell sm_120, CUDA 12.8+)</strong> and drag the resulting
        JSON logs back here to plot.
      </p>

      {/* Experiment Selector Strip */}
      <div className="section-tabs" role="tablist" aria-label="RL Experiments">
        {EXPERIMENTS.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={item.id === exp.id}
            className={`section-tab ${item.id === exp.id ? "active" : ""}`}
            onClick={() => onSelectExperiment(item.id)}
          >
            <span className="mono" style={{ marginRight: 6 }}>
              {item.codeName}
            </span>
            {item.title.split(":")[0]}
          </button>
        ))}
      </div>

      {/* Active Experiment Header */}
      <section>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 10, alignItems: "baseline" }}>
          <h2 className="section-title" style={{ marginTop: 8, borderTop: 0, paddingTop: 0 }}>
            {exp.codeName} — {exp.title}
          </h2>
          <span className="tag">{exp.algorithm}</span>
        </div>
        <p style={{ color: "var(--ink-2)", maxWidth: "74ch", marginTop: 0 }}>{exp.summary}</p>

        <div className="metric-strip">
          <div className="metric-cell">
            <div className="metric-label">GitHub Script</div>
            <div className="mono" style={{ fontSize: 12 }}>{exp.scriptPath}</div>
          </div>
          <div className="metric-cell">
            <div className="metric-label">Colab Notebook (Drive RL/)</div>
            <div className="mono" style={{ fontSize: 12 }}>{exp.notebookPath}</div>
          </div>
          <div className="metric-cell">
            <div className="metric-label">RTX 5090 VRAM</div>
            <div className="mono tnum" style={{ fontSize: 14, fontWeight: 600 }}>{exp.rtx5090VramGb}</div>
          </div>
          <div className="metric-cell">
            <div className="metric-label">Est. RTX 5090 Wall-Clock</div>
            <div className="mono tnum" style={{ fontSize: 14, fontWeight: 600 }}>{exp.rtx5090Runtime}</div>
          </div>
        </div>

        {/* Copyable CLI Commands */}
        <div className="cmd-grid">
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="eyebrow" style={{ margin: 0 }}>RTX 5090 Desktop Launch Command (CUDA 12.8+ / sm_120)</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => copyCommand(exp.rtx5090Command, "gpu")}
              >
                {copiedCmd === "gpu" ? "Copied" : "Copy GPU Command"}
              </button>
            </div>
            <pre className="code-block">{exp.rtx5090Command}</pre>
          </div>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="eyebrow" style={{ margin: 0 }}>CPU / Cloud Smoke Command</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => copyCommand(exp.cpuCommand, "cpu")}
              >
                {copiedCmd === "cpu" ? "Copied" : "Copy CPU Command"}
              </button>
            </div>
            <pre className="code-block">{exp.cpuCommand}</pre>
          </div>
        </div>
      </section>

      {/* Live Browser Python Sandbox */}
      <section>
        <h2 className="section-title">Try It in Browser · Editable Python Playground</h2>
        <div className="btn-row" style={{ marginBottom: 10 }}>
          <button
            type="button"
            className="btn btn-accent btn-sm"
            disabled={pyRunning}
            onClick={handleRunBrowserPython}
          >
            {pyRunning ? "Executing..." : "▶ Run in Browser (Pyodide)"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCode(exp.browserPythonSnippet)}
          >
            Reset Snippet
          </button>
        </div>
        <div className="code-split">
          <textarea
            className="code-editor"
            aria-label="Editable Python lab snippet"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck={false}
          />
          <pre className="code-output">{pyOut}</pre>
        </div>
      </section>

      {/* Telemetry Plotter (Real Reference Runs + Desktop RTX 5090 Upload) */}
      <section>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: 12 }}>
          <h2 className="section-title" style={{ flex: 1 }}>
            Experiment Telemetry Plotter
          </h2>
          <label className="btn btn-sm" style={{ cursor: "pointer" }}>
            Import Desktop RTX 5090 JSON…
            <input
              type="file"
              accept=".json,application/json"
              style={{ display: "none" }}
              onChange={handleUploadTelemetry}
            />
          </label>
        </div>

        <p style={{ color: "var(--ink-2)", marginTop: 0 }}>
          <strong style={{ color: "var(--ink)" }}>Verified finding:</strong> {exp.keyObservation}{" "}
          <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-3)" }}>
            (Active log: {telemetrySource})
          </span>
        </p>

        {telemetryError && (
          <p className="tag tag-danger">Telemetry load error: {telemetryError}</p>
        )}

        {telemetry && (
          <>
            <TelemetryLineChart data={telemetry} />
            <div className="table-scroll">
              <table className="editorial-table">
                <thead>
                  <tr>
                    <th>Summary Metric</th>
                    <th>Measured Value</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(telemetry.summary).map(([k, v]) => (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      <td className="mono tnum">{String(v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      {/* RTX 5090 32 GB VRAM Estimator */}
      <section>
        <h2 className="section-title">Desktop RTX 5090 (32 GB GDDR7) VRAM Budget Estimator</h2>
        <p style={{ color: "var(--ink-2)", marginTop: 0 }}>
          Compare why <strong>PPO</strong> (4 models in memory) hits the 32 GB ceiling early,
          whereas <strong>DPO (LoRA)</strong> and <strong>DAPO (beta = 0, no Critic)</strong> fit
          3B–14B models cleanly on a single RTX 5090.
        </p>

        <div className="lab-grid">
          <div className="control-panel">
            <div className="control-group">
              <label className="control-label" htmlFor="vram-method">
                <span>Post-Training Algorithm</span>
              </label>
              <select
                id="vram-method"
                className="editorial-select"
                value={method}
                onChange={(e) => setMethod(e.target.value as TrainingMethod)}
              >
                <option value="sft">SFT (1 model)</option>
                <option value="dpo">DPO (Policy + Ref / shared LoRA)</option>
                <option value="ppo">PPO RLHF (Actor + Ref + Critic + RM)</option>
                <option value="grpo">GRPO (Actor + Ref + G rollouts)</option>
                <option value="dapo">DAPO (Actor only, beta=0 + G rollouts)</option>
              </select>
            </div>

            <div className="control-group">
              <label className="control-label" htmlFor="vram-prec">
                <span>Precision &amp; Parameter Tuning</span>
              </label>
              <select
                id="vram-prec"
                className="editorial-select"
                value={precision}
                onChange={(e) => setPrecision(e.target.value as PrecisionMode)}
              >
                <option value="bf16_full">Full Parameters (bf16)</option>
                <option value="bf16_lora">LoRA r=16 (bf16 base)</option>
                <option value="qlora_4bit">QLoRA 4-bit NF4 (Unsloth / bnb)</option>
              </select>
            </div>

            <div className="control-group">
              <label className="control-label">
                <span>Model Parameters</span>
                <strong className="tnum">{modelB.toFixed(1)}B</strong>
              </label>
              <input
                type="range"
                min={0.5}
                max={14}
                step={0.5}
                value={modelB}
                onChange={(e) => setModelB(Number(e.target.value))}
              />
            </div>

            <div className="control-group">
              <label className="control-label">
                <span>GRPO/DAPO Group Size G</span>
                <strong className="tnum">{groupSize}</strong>
              </label>
              <input
                type="range"
                min={2}
                max={16}
                step={2}
                value={groupSize}
                onChange={(e) => setGroupSize(Number(e.target.value))}
              />
            </div>

            <div className="control-group">
              <label className="control-label">
                <span>Max Context / Completion Tokens</span>
                <strong className="tnum">{maxSeqLen}</strong>
              </label>
              <input
                type="range"
                min={512}
                max={4096}
                step={256}
                value={maxSeqLen}
                onChange={(e) => setMaxSeqLen(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="viz-panel">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 10 }}>
              <div>
                <div className="eyebrow" style={{ margin: 0 }}>Estimated Peak VRAM</div>
                <div className="metric-value tnum" style={{ fontSize: 30, marginTop: 2 }}>
                  {vram.totalGb.toFixed(1)} GB{" "}
                  <span style={{ fontSize: 15, color: "var(--ink-3)", fontFamily: "var(--font-mono)" }}>
                    / {RTX_5090_VRAM_GB.toFixed(0)} GB
                  </span>
                </div>
              </div>
              <span className={`tag ${vram.fitsRtx5090 ? "tag-ok" : "tag-danger"}`}>
                {vram.fitsRtx5090
                  ? `Fits RTX 5090 (+${vram.headroomGb.toFixed(1)} GB free)`
                  : `OOM (+${Math.abs(vram.headroomGb).toFixed(1)} GB over)`}
              </span>
            </div>

            <div className="vram-bar-track" aria-label="VRAM allocation bar">
              <div
                className="vram-seg"
                style={{
                  width: `${Math.min(100, (vram.weightsGb / RTX_5090_VRAM_GB) * 100)}%`,
                  background: "var(--chart-1)",
                }}
                title={`Active weights: ${vram.weightsGb} GB`}
              />
              <div
                className="vram-seg"
                style={{
                  width: `${Math.min(100, (vram.refAndAuxGb / RTX_5090_VRAM_GB) * 100)}%`,
                  background: "var(--chart-2)",
                }}
                title={`Ref / Critic / RM: ${vram.refAndAuxGb} GB`}
              />
              <div
                className="vram-seg"
                style={{
                  width: `${Math.min(100, (vram.optimizerAndGradGb / RTX_5090_VRAM_GB) * 100)}%`,
                  background: "var(--chart-3)",
                }}
                title={`Optimizer + Gradients: ${vram.optimizerAndGradGb} GB`}
              />
              <div
                className="vram-seg"
                style={{
                  width: `${Math.min(100, (vram.activationsAndKvGb / RTX_5090_VRAM_GB) * 100)}%`,
                  background: "var(--chart-5)",
                }}
                title={`Activations + KV Cache: ${vram.activationsAndKvGb} GB`}
              />
            </div>

            <div className="chart-legend" style={{ marginBottom: 14 }}>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "var(--chart-1)" }} />
                Active Weights: <strong className="mono tnum">{vram.weightsGb} GB</strong>
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "var(--chart-2)" }} />
                Ref / Critic / RM: <strong className="mono tnum">{vram.refAndAuxGb} GB</strong>
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "var(--chart-3)" }} />
                Optimizer &amp; Grads: <strong className="mono tnum">{vram.optimizerAndGradGb} GB</strong>
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: "var(--chart-5)" }} />
                Activations &amp; KV: <strong className="mono tnum">{vram.activationsAndKvGb} GB</strong>
              </span>
            </div>

            <p style={{ margin: "0 0 12px", fontSize: 13.5, color: "var(--ink)" }}>
              {vram.recommendation}
            </p>
            <p className="metric-note" style={{ margin: 0 }}>
              Blackwell <code className="mono">sm_120</code> install:{" "}
              <code className="mono">
                uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
              </code>
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
