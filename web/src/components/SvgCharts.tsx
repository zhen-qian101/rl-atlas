import type { BarChartData } from "../data/papers";

export interface TelemetryData {
  schema_version: string;
  experiment_id: string;
  title: string;
  era: string;
  algorithm: string;
  device: string;
  created_at?: string;
  hyperparams: Record<string, unknown>;
  series_labels: Record<string, string>;
  summary: Record<string, unknown>;
  steps: Record<string, number>[];
}

const CHART_COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
];

const DASH_PATTERNS = ["none", "none", "5 3", "2 2", "8 3 2 3"];

export function EditorialBarChart({ data }: { data: BarChartData }) {
  const maxVal = Math.max(...data.items.map((d) => d.value), 1);
  const rowH = 34;
  const topPad = 8;
  const labelW = 195;
  const valW = 76;
  const barAreaW = 360;
  const totalW = labelW + barAreaW + valW;
  const totalH = topPad + data.items.length * rowH + 8;

  return (
    <figure className="chart-figure">
      <figcaption className="chart-caption">
        <span className="chart-title">{data.title}</span>
        <span className="chart-source">{data.sourceRef}</span>
      </figcaption>
      <svg
        viewBox={`0 0 ${totalW} ${totalH}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        role="img"
        aria-label={data.title}
      >
        {data.items.map((item, idx) => {
          const y = topPad + idx * rowH;
          const barW = Math.max(3, (item.value / maxVal) * barAreaW);
          return (
            <g key={item.label} transform={`translate(0, ${y})`}>
              <text
                x={labelW - 12}
                y={16}
                textAnchor="end"
                fontSize="12"
                fill="var(--ink)"
                fontWeight={item.accent ? 600 : 400}
              >
                {item.label}
              </text>
              <rect
                x={labelW}
                y={4}
                width={barAreaW}
                height={16}
                fill="var(--subtle)"
                rx="1.5"
              />
              <rect
                x={labelW}
                y={4}
                width={barW}
                height={16}
                fill={item.accent ? "var(--accent)" : "var(--ink)"}
                opacity={item.accent ? 1 : 0.72}
                rx="1.5"
              />
              <text
                x={labelW + barW + 8}
                y={16}
                fontSize="11.5"
                fontFamily="var(--font-mono)"
                fill="var(--ink)"
                fontWeight={item.accent ? 600 : 400}
                className="tnum"
              >
                {item.value.toLocaleString()}
                {data.unit === "%" ? "%" : ` ${data.unit}`}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

export function TelemetryLineChart({
  data,
  selectedKeys,
}: {
  data: TelemetryData;
  selectedKeys?: string[];
}) {
  const keys = (selectedKeys && selectedKeys.length > 0
    ? selectedKeys
    : Object.keys(data.series_labels)
  ).filter((k) => data.steps.length > 0 && typeof data.steps[0][k] === "number");

  if (data.steps.length < 2 || keys.length === 0) {
    return <p className="metric-note">No numeric telemetry points available.</p>;
  }

  const W = 680;
  const H = 250;
  const padL = 56;
  const padR = 20;
  const padT = 16;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xs = data.steps.map((r) => r.step);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const allVals = keys.flatMap((k) => data.steps.map((r) => r[k]));
  let yMin = Math.min(...allVals);
  let yMax = Math.max(...allVals);
  if (Math.abs(yMax - yMin) < 1e-6) {
    yMin -= 1;
    yMax += 1;
  } else {
    const pad = (yMax - yMin) * 0.08;
    yMin -= pad;
    yMax += pad;
  }

  const sx = (x: number) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const sy = (y: number) => padT + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin));
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(xMin + t * (xMax - xMin)));

  return (
    <figure className="chart-figure">
      <figcaption className="chart-caption">
        <span className="chart-title">{data.title}</span>
        <span className="chart-source">
          {data.algorithm} · {data.device}
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        role="img"
        aria-label={data.title}
      >
        {yTicks.map((val, i) => {
          const y = sy(val);
          return (
            <g key={i}>
              <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--ink-3)"
                className="tnum"
              >
                {Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {xTicks.map((val, i) => {
          const x = sx(val);
          return (
            <text
              key={i}
              x={x}
              y={H - 10}
              textAnchor="middle"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fill="var(--ink-3)"
              className="tnum"
            >
              {val}
            </text>
          );
        })}

        <line x1={padL} x2={W - padR} y1={padT + plotH} y2={padT + plotH} stroke="var(--line-2)" />

        {keys.map((key, idx) => {
          const d = data.steps
            .map((row, i) => `${i === 0 ? "M" : "L"}${sx(row.step).toFixed(1)},${sy(row[key]).toFixed(1)}`)
            .join(" ");
          const last = data.steps[data.steps.length - 1];
          const color = CHART_COLORS[idx % CHART_COLORS.length];
          const dash = DASH_PATTERNS[idx % DASH_PATTERNS.length];
          return (
            <g key={key}>
              <path
                d={d}
                fill="none"
                stroke={color}
                strokeWidth={idx < 2 ? 2.1 : 1.7}
                strokeDasharray={dash === "none" ? undefined : dash}
              />
              <circle cx={sx(last.step)} cy={sy(last[key])} r={3} fill={color} />
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">
        {keys.map((key, idx) => {
          const lastVal = data.steps[data.steps.length - 1][key];
          return (
            <span key={key} className="legend-item">
              <span
                className="legend-swatch"
                style={{
                  background: CHART_COLORS[idx % CHART_COLORS.length],
                  borderTop: idx >= 2 ? `2px dashed ${CHART_COLORS[idx % CHART_COLORS.length]}` : undefined,
                }}
              />
              <span>{data.series_labels[key] ?? key}</span>
              <strong className="mono tnum" style={{ color: "var(--ink)" }}>
                ({Math.abs(lastVal) >= 100 ? lastVal.toFixed(0) : lastVal.toFixed(3)})
              </strong>
            </span>
          );
        })}
      </div>
    </figure>
  );
}
