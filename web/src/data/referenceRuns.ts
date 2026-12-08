import exp01 from "../../public/sample-runs/exp01.json";
import exp02 from "../../public/sample-runs/exp02.json";
import exp03 from "../../public/sample-runs/exp03.json";
import exp04 from "../../public/sample-runs/exp04.json";
import exp05 from "../../public/sample-runs/exp05.json";
import exp06 from "../../public/sample-runs/exp06.json";
import type { TelemetryData } from "../components/SvgCharts";

export const REFERENCE_RUNS: Record<string, TelemetryData> = {
  exp01_gridworld_qlearning: exp01 as TelemetryData,
  exp02_alphazero_connect4: exp02 as TelemetryData,
  exp03_ppo_cartpole: exp03 as TelemetryData,
  exp04_dpo_preference: exp04 as TelemetryData,
  exp05_grpo_dapo_verifiable_math: exp05 as TelemetryData,
  exp06_parallel_test_time_search: exp06 as TelemetryData,
};
