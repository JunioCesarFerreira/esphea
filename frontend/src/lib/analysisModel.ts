import type { Analysis, AnalysisConfig, MiddleComplex } from "../api/types";
import { formatNumber } from "./format";
import { homologyLabel } from "./topologyPlots";

const CLOUD_LABELS = { survivors: "survivors", merged: "candidates", first_front: "first front" };
const NORMALIZATION_LABELS = { none: "raw", ideal_nadir: "ideal–nadir", min_max: "min–max" };
const MIDDLE_LABELS: Record<MiddleComplex, string> = {
  rips: "",
  union: " · union VR(Pₜ₋₁ ∪ Pₜ)",
  bridge: " · bridge over VR(Pₜ₋₁) ∪ VR(Pₜ) (retired)",
  bridge_union: " · bridge over VR(Pₜ₋₁ ∪ Pₜ) (retired)",
};

export const ANALYSIS_KIND_LABELS: Record<AnalysisConfig["kind"], string> = {
  topology: "Barcodes per generation",
  zigzag: "Zigzag across generations",
  morphism: "Kept vs. discarded",
};

function homologyRange(maxDimension: number): string {
  return maxDimension === 0 ? "H₀" : `H₀–${homologyLabel(maxDimension)}`;
}

/** One-line summary of an analysis configuration. */
export function describeConfig(c: AnalysisConfig): string {
  const normalization = NORMALIZATION_LABELS[c.normalization ?? "none"];
  if (c.kind === "zigzag") {
    const scales = c.epsilons.map((e) => formatNumber(e)).join(", ");
    const middle = MIDDLE_LABELS[c.middle ?? "rips"];
    return `zigzag · ε ${scales} · ${homologyRange(c.max_dimension ?? 0)} · ${normalization}${middle}`;
  }
  if (c.kind === "morphism") {
    const scales = c.epsilons.map((e) => formatNumber(e)).join(", ");
    return `union → candidates · ε ${scales} · ${homologyRange(c.max_dimension ?? 1)} · ${normalization}`;
  }
  return `${CLOUD_LABELS[c.point_cloud ?? "survivors"]} · ${normalization} · ${homologyRange(c.max_dimension ?? 1)} · ε ≤ ${formatNumber(c.max_epsilon)}`;
}

export function describeAnalysis(analysis: Analysis): string {
  const scope = analysis.config.kind !== "topology" && analysis.batch_id ? " · all runs" : "";
  return describeConfig(analysis.config) + scope;
}
