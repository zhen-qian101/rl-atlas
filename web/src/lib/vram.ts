export type TrainingMethod = "sft" | "dpo" | "ppo" | "grpo" | "dapo";
export type PrecisionMode = "bf16_full" | "bf16_lora" | "qlora_4bit";

export interface VramEstimate {
  weightsGb: number;
  refAndAuxGb: number;
  optimizerAndGradGb: number;
  activationsAndKvGb: number;
  totalGb: number;
  fitsRtx5090: boolean;
  headroomGb: number;
  recommendation: string;
}

export const RTX_5090_VRAM_GB = 32.0;

/**
 * First-principles VRAM budget estimator for NVIDIA RTX 5090 (32 GB GDDR7, sm_120).
 * Accounts for active model weights, auxiliary models (ref / critic / reward model),
 * AdamW optimizer states, and rollout KV-cache + gradient-checkpointed activations.
 */
export function estimateRtx5090Vram(params: {
  modelBillions: number;
  method: TrainingMethod;
  precision: PrecisionMode;
  groupSize: number;
  maxSeqLen: number;
  batchSize: number;
}): VramEstimate {
  const { modelBillions: b, method, precision, groupSize, maxSeqLen, batchSize } = params;

  const bytesPerParam = precision === "qlora_4bit" ? 0.62 : 2.0; // 4-bit NF4 + scales vs bf16
  const weightsGb = b * bytesPerParam;

  // Auxiliary models held in VRAM:
  // - SFT: 0 extra models
  // - DPO: shared base with LoRA (~0 extra), or 1 frozen bf16 ref if full-param
  // - PPO: frozen ref + critic (trainable) + reward model (frozen)
  // - GRPO: frozen ref (beta > 0) unless shared LoRA
  // - DAPO: beta = 0 -> NO frozen reference model needed!
  let refAndAuxGb = 0;
  if (method === "dpo") {
    refAndAuxGb = precision === "bf16_full" ? b * 2.0 : 0.15;
  } else if (method === "grpo") {
    refAndAuxGb = precision === "bf16_full" ? b * 2.0 : 0.15;
  } else if (method === "dapo") {
    refAndAuxGb = 0; // beta = 0 removes reference model forward pass
  } else if (method === "ppo") {
    // Critic + Reward Model + Reference (even with LoRA sharing, critic & RM add memory)
    refAndAuxGb = precision === "bf16_full" ? b * 6.0 : b * bytesPerParam * 1.35 + 1.2;
  }

  // Trainable params + gradients + AdamW states (fp32 master + m + v = 12 bytes/trainable param)
  let optimizerAndGradGb = 0;
  if (precision === "bf16_full") {
    // Full bf16 AdamW (~14 bytes/param with grads + fp32 moments), x2 if PPO critic is full
    const mult = method === "ppo" ? 2.0 : 1.0;
    optimizerAndGradGb = b * 12.0 * mult;
  } else {
    // LoRA r=16 (~1.2% of parameters trainable in fp32 AdamW)
    const trainableFraction = 0.015;
    const mult = method === "ppo" ? 1.8 : 1.0;
    optimizerAndGradGb = Math.max(0.45, b * trainableFraction * 16.0 * mult);
  }

  // Activations (with gradient checkpointing) + rollout KV cache for online RL methods
  const effectiveRollouts = method === "grpo" || method === "dapo" ? batchSize * groupSize : batchSize;
  const kvFactor = method === "sft" || method === "dpo" ? 0.22 : 0.42;
  const activationsAndKvGb =
    1.1 +
    (b * 0.18 + 0.12) * (maxSeqLen / 1024) * Math.sqrt(effectiveRollouts) * kvFactor;

  const totalGb = weightsGb + refAndAuxGb + optimizerAndGradGb + activationsAndKvGb;
  const headroomGb = RTX_5090_VRAM_GB - totalGb;
  const fitsRtx5090 = totalGb <= RTX_5090_VRAM_GB - 1.0;

  let recommendation: string;
  if (totalGb <= 24) {
    recommendation =
      "Comfortable fit on RTX 5090 (32 GB). You can enable torch.compile and larger group rollouts.";
  } else if (fitsRtx5090) {
    recommendation =
      "Fits RTX 5090 (32 GB) with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and gradient checkpointing.";
  } else if (precision === "bf16_full") {
    recommendation =
      "Exceeds 32 GB in full bf16. Switch to bf16 + LoRA (r=16) or 4-bit QLoRA for RTX 5090.";
  } else if (method === "ppo") {
    recommendation =
      "PPO's 4-model footprint exceeds 32 GB at this scale. Switch to DAPO/GRPO to eliminate the Critic & RM.";
  } else {
    recommendation =
      "Exceeds 32 GB. Reduce group size G, shorten max completion length, or use 4-bit QLoRA.";
  }

  return {
    weightsGb: Number(weightsGb.toFixed(2)),
    refAndAuxGb: Number(refAndAuxGb.toFixed(2)),
    optimizerAndGradGb: Number(optimizerAndGradGb.toFixed(2)),
    activationsAndKvGb: Number(activationsAndKvGb.toFixed(2)),
    totalGb: Number(totalGb.toFixed(2)),
    fitsRtx5090,
    headroomGb: Number(headroomGb.toFixed(2)),
    recommendation,
  };
}
