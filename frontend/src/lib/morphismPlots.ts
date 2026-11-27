/**
 * Pure builders of the charts of a morphism analysis: the map φₜ: H(Wₜ) → H(Cₜ) from the
 * union complex (parents and survivors) to the complex of every candidate, per generation.
 */
import type { Data } from "plotly.js";

import type {
  MorphismBatchSummary,
  MorphismModule,
  MorphismPointwise,
  MorphismSummary,
} from "../api/types";
import { seriesColor, type ChartTheme } from "./chartTheme";
import { bandTraces } from "./plots";

export type PointwiseField =
  | "betti_p"
  | "betti_w"
  | "betti_c"
  | "rank"
  | "kernel"
  | "kernel_parents"
  | "kernel_survivors"
  | "cokernel";

export const MODULE_LABELS: Record<MorphismModule, string> = {
  union: "Parents and survivors (union)",
  image: "Shared (image of φ)",
  rips: "Every candidate",
};

export const MODULE_DESCRIPTIONS: Record<MorphismModule, string> = {
  union:
    "The zigzag of VR(Pₜ₋₁ ∪ Pₜ): the features of the populations, whatever the discarded offspring do.",
  image:
    "The features of the union that survive in the complex of every candidate. A bar of the union that the discarded offspring kill for one generation is split here.",
  rips: "The zigzag of every candidate: the image plus a one-step bar for every class that only the discarded offspring create.",
};

export const FIELD_LABELS: Record<PointwiseField, string> = {
  betti_p: "Population H(Pₜ)",
  betti_w: "Parents and survivors H(Wₜ)",
  betti_c: "Every candidate H(Cₜ)",
  rank: "Shared: rank φₜ",
  kernel: "Kernel: killed by discarded offspring",
  kernel_parents: "… features of the parents Pₜ₋₁",
  kernel_survivors: "… features the survivors Pₜ carry on",
  cokernel: "Cokernel: only with discarded offspring",
};

export type PointwiseView = "homology" | "kernel" | "shares";

export const POINTWISE_VIEWS: Record<PointwiseView, { label: string; fields: PointwiseField[] }> = {
  homology: { label: "Homology", fields: ["betti_p", "betti_w", "betti_c", "rank"] },
  kernel: {
    label: "Kernel and cokernel",
    fields: ["kernel", "kernel_parents", "kernel_survivors", "cokernel"],
  },
  shares: { label: "Shares", fields: [] },
};

/** Defined from generation 1 on (they live on Rₜ); the population from generation 0. */
const firstGeneration = (field: PointwiseField) => (field === "betti_p" ? 0 : 1);

/** ``part / whole`` per generation; null where ``whole`` is 0 and at generation 0. */
export function shareSeries(part: number[], whole: number[]): (number | null)[] {
  return part.map((p, t) => (t === 0 || !whole[t] ? null : p / (whole[t] ?? 1)));
}

export function pointwiseTraces(
  pointwise: MorphismPointwise,
  view: PointwiseView,
  theme: ChartTheme,
): Data[] {
  if (view === "shares") {
    const line = (name: string, y: (number | null)[], index: number): Data => ({
      type: "scatter",
      mode: "lines",
      name,
      x: pointwise.generation.slice(1),
      y: y.slice(1),
      line: { color: seriesColor(theme, index), width: 2 },
      hovertemplate: `${name}<br>generation %{x}<br>%{y:.1%}<extra></extra>`,
    });
    return [
      line("Kernel / H(Wₜ)", shareSeries(pointwise.kernel, pointwise.betti_w), 4),
      line("Cokernel / H(Cₜ)", shareSeries(pointwise.cokernel, pointwise.betti_c), 5),
    ];
  }
  return POINTWISE_VIEWS[view].fields.map((field, index) => {
    const start = firstGeneration(field);
    return {
      type: "scatter",
      mode: "lines",
      name: FIELD_LABELS[field],
      x: pointwise.generation.slice(start),
      y: pointwise[field].slice(start),
      line: {
        color: seriesColor(theme, view === "kernel" ? index + 4 : index),
        width: field === "kernel_parents" || field === "kernel_survivors" ? 1.5 : 2,
        dash: field === "kernel_parents" || field === "kernel_survivors" ? "dot" : "solid",
      },
      hovertemplate: `${FIELD_LABELS[field]}<br>generation %{x}<br>%{y}<extra></extra>`,
    } as Data;
  });
}

export const BATCH_FIELDS: PointwiseField[] = [
  "betti_p",
  "betti_w",
  "betti_c",
  "rank",
  "kernel",
  "kernel_parents",
  "kernel_survivors",
  "cokernel",
];

/** Median and interquartile band across the runs of a batch, for the fields of a view. */
export function batchPointwiseTraces(
  summary: MorphismBatchSummary,
  view: Exclude<PointwiseView, "shares">,
  theme: ChartTheme,
): Data[] {
  return POINTWISE_VIEWS[view].fields.flatMap((field, index) => {
    const series = summary.series[field];
    if (!series) return [];
    const start = firstGeneration(field);
    return bandTraces(
      {
        generation: summary.generation.slice(start),
        q1: series.q1.slice(start),
        median: series.median.slice(start),
        q3: series.q3.slice(start),
        n_runs: summary.generation.slice(start).map(() => summary.n_runs),
      },
      seriesColor(theme, view === "kernel" ? index + 4 : index),
      FIELD_LABELS[field],
    );
  });
}

/** The scalar indicators of a summary, in display order. */
export const SUMMARY_INDICATORS: {
  key: keyof Pick<
    MorphismSummary,
    | "kernel_share"
    | "cokernel_share"
    | "kernel_parents_share"
    | "mean_kernel"
    | "mean_cokernel"
    | "mean_rank"
  >;
  label: string;
  description: string;
  percent: boolean;
}[] = [
  {
    key: "kernel_share",
    label: "Kernel share",
    description:
      "Part of the homology of the parents and survivors that the discarded offspring kill",
    percent: true,
  },
  {
    key: "cokernel_share",
    label: "Cokernel share",
    description:
      "Part of the homology of every candidate that only exists with the discarded offspring",
    percent: true,
  },
  {
    key: "kernel_parents_share",
    label: "Kernel from parents",
    description: "Part of the kernel made of features of the parents (the rest is new in Wₜ)",
    percent: true,
  },
  {
    key: "mean_rank",
    label: "Mean rank φₜ",
    description: "Classes shared by both views, per generation",
    percent: false,
  },
  {
    key: "mean_kernel",
    label: "Mean kernel",
    description: "Classes killed by the discarded offspring, per generation",
    percent: false,
  },
  {
    key: "mean_cokernel",
    label: "Mean cokernel",
    description: "Classes created only by the discarded offspring, per generation",
    percent: false,
  },
];

export function formatIndicator(value: number | null | undefined, percent: boolean): string {
  if (value === null || value === undefined) return "—";
  return percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(2);
}
