import {
  Card,
  Group,
  NumberInput,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Tooltip,
} from "@mantine/core";
import { useState } from "react";

import {
  useMorphismBars,
  useMorphismBatchSummary,
  useMorphismPointwise,
  useMorphismSummary,
} from "../../../../api/queries";
import type {
  Analysis,
  MorphismAnalysisConfig,
  MorphismModule,
  MorphismSummary,
} from "../../../../api/types";
import { PlotlyChart } from "../../../../components/PlotlyChart";
import { useChartTheme } from "../../../../hooks/useChartTheme";
import { formatInteger, formatNumber } from "../../../../lib/format";
import {
  batchPointwiseTraces,
  formatIndicator,
  MODULE_DESCRIPTIONS,
  MODULE_LABELS,
  pointwiseTraces,
  POINTWISE_VIEWS,
  type PointwiseView,
  SUMMARY_INDICATORS,
} from "../../../../lib/morphismPlots";
import { baseLayout } from "../../../../lib/plots";
import { homologyLabel } from "../../../../lib/topologyPlots";
import {
  MAX_BARS_WITH_MARKERS,
  zigzagBarcodeLayout,
  zigzagBarcodeTraces,
} from "../../../../lib/zigzagPlots";
import { Section } from "./Section";

const MODULES: MorphismModule[] = ["union", "image", "rips"];

const POINTWISE_DESCRIPTIONS: Record<PointwiseView, string> = {
  homology:
    "Features of the population after selection (Pₜ), of the parents with the survivors (Wₜ) and of every candidate (Cₜ), and how many of the features of Wₜ survive in Cₜ (the rank of φₜ).",
  kernel:
    "Kernel: features of Wₜ that the discarded offspring fill or join (a hole covered, two niches bridged), split into features of the parents and features the survivors carry on. Cokernel: features that only the discarded offspring create.",
  shares:
    "The kernel as a share of the features of Wₜ, and the cokernel as a share of the features of Cₜ.",
};

function Indicators({ summary }: { summary: MorphismSummary }) {
  return (
    <SimpleGrid cols={{ base: 2, sm: 3, lg: 6 }}>
      {SUMMARY_INDICATORS.map((indicator) => (
        <Tooltip key={indicator.key} label={indicator.description} multiline w={260}>
          <Card withBorder padding="sm">
            <Text size="xs" c="dimmed">
              {indicator.label}
            </Text>
            <Text size="lg" fw={600} className="tabular">
              {formatIndicator(summary[indicator.key], indicator.percent)}
            </Text>
          </Card>
        </Tooltip>
      ))}
    </SimpleGrid>
  );
}

function ModuleTable({ summary }: { summary: MorphismSummary }) {
  const generations = summary.long_lifetime / 2;
  return (
    <Table striped withTableBorder className="tabular">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Barcode</Table.Th>
          <Table.Th ta="right">Bars</Table.Th>
          <Table.Th ta="right">Long (≥ {formatNumber(generations)} generations)</Table.Th>
          <Table.Th ta="right">Mean lifetime (steps)</Table.Th>
          <Table.Th ta="right">Longest (steps)</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {MODULES.map((module) => {
          const row = summary.modules[module];
          if (!row) return null;
          return (
            <Table.Tr key={module}>
              <Table.Td>{MODULE_LABELS[module]}</Table.Td>
              <Table.Td ta="right">{formatInteger(row.n_bars)}</Table.Td>
              <Table.Td ta="right">{formatInteger(row.n_long)}</Table.Td>
              <Table.Td ta="right">{formatNumber(row.mean_lifetime ?? null, 3)}</Table.Td>
              <Table.Td ta="right">{formatInteger(row.max_lifetime)}</Table.Td>
            </Table.Tr>
          );
        })}
      </Table.Tbody>
    </Table>
  );
}

function RunTable({ runs }: { runs: { run_index: number; summary: MorphismSummary }[] }) {
  return (
    <Table striped withTableBorder className="tabular">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Run</Table.Th>
          {SUMMARY_INDICATORS.map((indicator) => (
            <Table.Th key={indicator.key} ta="right">
              {indicator.label}
            </Table.Th>
          ))}
          <Table.Th ta="right">Long bars · union / image</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {runs.map(({ run_index, summary }) => (
          <Table.Tr key={run_index}>
            <Table.Td>{run_index + 1}</Table.Td>
            {SUMMARY_INDICATORS.map((indicator) => (
              <Table.Td key={indicator.key} ta="right">
                {formatIndicator(summary[indicator.key], indicator.percent)}
              </Table.Td>
            ))}
            <Table.Td ta="right">
              {summary.modules.union?.n_long ?? 0} / {summary.modules.image?.n_long ?? 0}
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

export function MorphismResults({
  analysis,
  config,
}: {
  analysis: Analysis;
  config: MorphismAnalysisConfig;
}) {
  const theme = useChartTheme();
  const epsilons = config.epsilons;
  const maxDimension = config.max_dimension ?? 1;
  const [epsilonIndex, setEpsilonIndex] = useState(0);
  const [dimension, setDimension] = useState(maxDimension > 0 ? 1 : 0);
  const [scope, setScope] = useState<"run" | "batch">("run");
  const [view, setView] = useState<PointwiseView>("kernel");
  const [module, setModule] = useState<MorphismModule>("image");
  const [minLifetime, setMinLifetime] = useState(3);
  const [longGenerations, setLongGenerations] = useState(25);
  const longLifetime = 2 * longGenerations;

  const pointwise = useMorphismPointwise(analysis.id, epsilonIndex, dimension);
  const summary = useMorphismSummary(analysis.id, epsilonIndex, dimension, longLifetime);
  const bars = useMorphismBars(analysis.id, epsilonIndex, dimension, module, minLifetime);
  const batch = useMorphismBatchSummary(
    analysis.batch_id ?? null,
    epsilonIndex,
    dimension,
    longLifetime,
    scope === "batch",
  );

  const chartLayout = (title: string) =>
    baseLayout(theme, {
      hovermode: "x",
      xaxis: { ...baseLayout(theme).xaxis, title: { text: "Generation" } },
      yaxis: {
        ...baseLayout(theme).yaxis,
        title: { text: title },
        ...(view === "shares" ? { tickformat: ".0%", rangemode: "tozero" } : {}),
      },
    });

  const controls = (
    <Group gap="xs" wrap="wrap" align="flex-end">
      {epsilons.length > 1 && (
        <SegmentedControl
          size="xs"
          value={String(epsilonIndex)}
          onChange={(v) => setEpsilonIndex(Number(v))}
          data={epsilons.map((e, i) => ({ value: String(i), label: `ε ${formatNumber(e)}` }))}
        />
      )}
      {maxDimension > 0 && (
        <SegmentedControl
          size="xs"
          value={String(dimension)}
          onChange={(v) => setDimension(Number(v))}
          data={Array.from({ length: maxDimension + 1 }, (_, k) => ({
            value: String(k),
            label: homologyLabel(k),
          }))}
        />
      )}
      {analysis.batch_id && (
        <SegmentedControl
          size="xs"
          value={scope}
          onChange={(v) => setScope(v as "run" | "batch")}
          data={[
            { value: "run", label: "This run" },
            { value: "batch", label: "All runs" },
          ]}
        />
      )}
      <NumberInput
        size="xs"
        w={170}
        label="Long bar (generations)"
        min={1}
        value={longGenerations}
        onChange={(v) => typeof v === "number" && v >= 1 && setLongGenerations(v)}
      />
    </Group>
  );

  const viewControl = (allowShares: boolean) => (
    <SegmentedControl
      size="xs"
      value={view === "shares" && !allowShares ? "kernel" : view}
      onChange={(v) => setView(v as PointwiseView)}
      data={Object.entries(POINTWISE_VIEWS)
        .filter(([value]) => allowShares || value !== "shares")
        .map(([value, { label }]) => ({ value, label }))}
    />
  );

  const scale = `${homologyLabel(dimension)} · ε ${formatNumber(epsilons[epsilonIndex])}`;

  if (scope === "batch") {
    const batchView = view === "shares" ? "kernel" : view;
    return (
      <Stack gap="md">
        {controls}
        <Section
          title={`Across runs · ${scale}`}
          description={`Median and interquartile range over the ${batch.data?.n_runs ?? "…"} runs of the batch, per generation. ${POINTWISE_DESCRIPTIONS[batchView]}`}
          controls={viewControl(false)}
        >
          {batch.data && (
            <PlotlyChart
              ariaLabel="Morphism across runs"
              height={420}
              data={batchPointwiseTraces(batch.data, batchView, theme)}
              layout={chartLayout(POINTWISE_VIEWS[batchView].label)}
            />
          )}
        </Section>
        <Section
          title="Runs"
          description="The indicators of every run of the batch, to set against its algorithm and operators."
        >
          {batch.data && (
            <RunTable
              runs={batch.data.runs.map((run) => ({ run_index: run.run_index, summary: run }))}
            />
          )}
        </Section>
      </Stack>
    );
  }

  return (
    <Stack gap="md">
      {controls}
      {summary.data && (
        <Section
          title={`Summary · ${scale}`}
          description="Over generations 1 … T. The image keeps the features of the populations that the discarded offspring leave alone; where they kill a feature for one generation, its bar is split."
        >
          <Stack gap="sm">
            <Indicators summary={summary.data} />
            <ModuleTable summary={summary.data} />
          </Stack>
        </Section>
      )}
      <Section
        title={`Per generation · ${scale}`}
        description={POINTWISE_DESCRIPTIONS[view]}
        controls={viewControl(true)}
      >
        {pointwise.data && (
          <PlotlyChart
            ariaLabel="Morphism per generation"
            height={400}
            data={pointwiseTraces(pointwise.data, view, theme)}
            layout={chartLayout(view === "shares" ? "share" : `β${dimension}`)}
          />
        )}
      </Section>
      <Section
        title={`Barcode · ${MODULE_LABELS[module]} · ${scale}`}
        description={`${MODULE_DESCRIPTIONS[module]} Colour: what created the feature; end marker: what ended it (circle: offspring, cross: selection, arrow: still alive).`}
        controls={
          <Group gap="xs" align="flex-end">
            <SegmentedControl
              size="xs"
              aria-label="Barcode"
              value={module}
              onChange={(v) => setModule(v as MorphismModule)}
              data={MODULES.map((m) => ({ value: m, label: MODULE_LABELS[m] }))}
            />
            <NumberInput
              size="xs"
              w={150}
              label="Min. lifetime (steps)"
              min={1}
              value={minLifetime}
              onChange={(v) => typeof v === "number" && v >= 1 && setMinLifetime(v)}
            />
          </Group>
        }
      >
        {bars.data && (
          <>
            <Text size="xs" c="dimmed" mb={4}>
              {formatInteger(bars.data.bar.length)} bars shown
              {bars.data.bar.length > MAX_BARS_WITH_MARKERS &&
                " · end markers hidden: raise the minimum lifetime to see how bars end"}
            </Text>
            <PlotlyChart
              ariaLabel={`Barcode of ${MODULE_LABELS[module]}`}
              height={Math.min(900, Math.max(320, 120 + bars.data.bar.length * 3))}
              data={zigzagBarcodeTraces(bars.data, theme, null)}
              layout={zigzagBarcodeLayout(theme, bars.data.n_generations)}
            />
          </>
        )}
      </Section>
    </Stack>
  );
}
