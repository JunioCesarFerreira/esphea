import { describe, expect, it } from "vitest";

import type { MorphismBars, MorphismBatchSummary, MorphismPointwise } from "../api/types";
import { chartTheme } from "./chartTheme";
import {
  batchPointwiseTraces,
  formatIndicator,
  pointwiseTraces,
  shareSeries,
} from "./morphismPlots";
import { zigzagBarcodeTraces } from "./zigzagPlots";

const theme = chartTheme("light");

const pointwise: MorphismPointwise = {
  epsilon: 0.2,
  dimension: 1,
  generation: [0, 1, 2],
  betti_p: [1, 1, 2],
  betti_w: [0, 2, 4],
  betti_c: [0, 1, 0],
  rank: [0, 1, 0],
  kernel: [0, 1, 4],
  kernel_parents: [0, 1, 2],
  kernel_survivors: [0, 0, 3],
  cokernel: [0, 0, 0],
};

describe("pointwise traces", () => {
  it("start the fields of Rₜ at generation 1 and the population at 0", () => {
    const [population, union] = pointwiseTraces(pointwise, "homology", theme) as {
      x: number[];
      y: number[];
    }[];
    expect(population?.x).toEqual([0, 1, 2]);
    expect(union?.x).toEqual([1, 2]);
    expect(union?.y).toEqual([2, 4]);
  });

  it("show the kernel and cokernel as shares, undefined where nothing is there", () => {
    expect(shareSeries([0, 1, 4], [0, 2, 4])).toEqual([null, 0.5, 1]);
    expect(shareSeries([0, 0, 0], [0, 1, 0])).toEqual([null, 0, null]);
    const traces = pointwiseTraces(pointwise, "shares", theme) as { y: (number | null)[] }[];
    expect(traces.map((t) => t.y)).toEqual([
      [0.5, 1],
      [0, null],
    ]);
  });
});

describe("batch traces", () => {
  it("draw a median and a band per field", () => {
    const quartiles = { q1: [0, 1, 2], median: [0, 2, 3], q3: [0, 3, 4] };
    const summary: MorphismBatchSummary = {
      generation: [0, 1, 2],
      n_runs: 5,
      series: { kernel: quartiles, cokernel: quartiles },
      runs: [],
    };
    const traces = batchPointwiseTraces(summary, "kernel", theme) as { x: number[] }[];
    expect(traces).toHaveLength(6); // two fields of the view are missing
    expect(traces[2]?.x).toEqual([1, 2]);
  });
});

describe("indicators", () => {
  it("format shares as percentages and leave missing values blank", () => {
    expect(formatIndicator(0.1234, true)).toBe("12.3%");
    expect(formatIndicator(2.5, false)).toBe("2.50");
    expect(formatIndicator(null, true)).toBe("—");
  });
});

describe("module barcodes", () => {
  it("are drawn like zigzag barcodes", () => {
    const bars: MorphismBars = {
      epsilon: 0.2,
      dimension: 1,
      module: "image",
      n_generations: 2,
      n_steps: 5,
      bar: [0, 1],
      birth: [0, 2],
      death: [1, 5],
      birth_cause: ["initial", "selection"],
      death_cause: ["variation", "end"],
    };
    const traces = zigzagBarcodeTraces(bars, theme, null) as { name: string }[];
    expect(traces.map((t) => t.name)).toContain("Born by initial population");
  });
});
