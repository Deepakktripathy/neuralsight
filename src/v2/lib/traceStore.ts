import type { MetricPoint } from '../components/MetricsChart';
import { TRACE_INDEX } from '../generated/traceIndex';
import { Architecture, DataSource, Hyperparameters } from '../types';
import {
  buildCanonicalConfig,
  getDatasetEpochSpec,
  hashCanonicalConfig,
  RuntimeTrace,
  TICKS_PER_EPOCH,
  TraceIndexEntry,
  TraceLayerStat,
} from './traceConfig';

export interface TransformerProbeHead {
  q: number[][];
  k: number[][];
  v: number[][];
  attn: number[][];
}

export interface TransformerProbeData {
  runId: string;
  tokens: string[];
  d_k: number;
  epochs: { epoch: number; heads: TransformerProbeHead[] }[];
}

export interface DQNProbeStep {
  s: number[];
  q: number[];
  a: number;
  r: number;
  exploring: boolean;
  done: boolean;
  x?: number;
  y?: number;
  price?: number;
  ma?: number;
  cash?: number;
  shares?: number;
  portfolio?: number;
}

export interface DQNProbeEpisode {
  episode: number;
  eps: number;
  steps: DQNProbeStep[];
  valueGrid?: number[][];
  policyGrid?: number[][];
}

export interface DQNProbeData {
  runId: string;
  env: 'cartpole' | 'gridworld' | 'market';
  episodes: DQNProbeEpisode[];
}

export interface CNNProbeData {
  runId: string;
  probeInput: number[][];
  epochs: {
    epoch: number;
    logits: number[];
    probs: number[];
    targetClass: number;
    featureMaps: number[][][];
    layerMeanActs: number[];
  }[];
}

export interface MLPProbeData {
  runId: string;
  mode: 'classification' | 'regression';
  epochs: {
    epoch: number;
    sampleActivations: number[][];
    biases: number[][];
    boundaryGrid: number[][];
  }[];
}

export interface RNNProbeData {
  runId: string;
  tokens: string[];
  epochs: {
    epoch: number;
    hiddenStates: number[][];
    cellStates: number[][] | null;
    gradNormByStep: number[];
    prediction: string | number;
  }[];
}

export interface GANProbeData {
  runId: string;
  fixedSeeds: number[];
  epochs: {
    epoch: number;
    gLoss: number;
    dLoss: number;
    dRealAcc: number;
    dFakeAcc: number;
    dScores: number[];
    samples: (number[][] | number[][][])[];
  }[];
}

export type TraceProbeData =
  | TransformerProbeData
  | DQNProbeData
  | CNNProbeData
  | MLPProbeData
  | RNNProbeData
  | GANProbeData;

const traceCache = new Map<string, RuntimeTrace>();
const inflightCache = new Map<string, Promise<RuntimeTrace | null>>();
const probeCache = new Map<string, TraceProbeData>();
const probeInflightCache = new Map<string, Promise<TraceProbeData | null>>();

function resolvePublicAssetUrl(relPath: string): string {
  const base =
    (typeof import.meta !== 'undefined' &&
      (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL) ||
    '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  return `${normalizedBase}${relPath.replace(/^\/+/, '')}`;
}

export interface TraceLookupResult {
  hash: string;
  entry: TraceIndexEntry | null;
}

export function resolveTraceEntry(
  arch: Architecture,
  dataset: DataSource,
  hyperparams: Hyperparameters
): TraceLookupResult {
  const canonical = buildCanonicalConfig(arch, dataset, hyperparams);
  const hash = hashCanonicalConfig(canonical);
  return {
    hash,
    entry: TRACE_INDEX[hash] ?? null,
  };
}

export function getBaselineHyperparams(
  arch: Architecture,
  dataset: DataSource,
  current: Hyperparameters
): Hyperparameters {
  const spec = getDatasetEpochSpec(dataset, arch);
  return {
    ...current,
    learningRate: 0.01,
    batchSize: 32,
    optimizer: 'Adam',
    lossFunction: spec.defaultLoss,
    failureMode: 'None',
    layers: 4,
    mlpNeuronsPerLayer: 8,
    convLayers: 2,
    poolingType: 'Max',
    stride: 1,
    rnnCellType: 'LSTM',
    rnnUnrollSteps: 5,
    attentionHeads: 2,
    dqnExplorationSchedule: 'Standard',
    dqnDiscountFactor: 0.9,
  };
}

/**
 * Resolves a hyperparameter patch against recorded traces in TRACE_INDEX.
 * Keeps the exact combined config whenever a recorded trace exists (including
 * any future P8+ sweeps), and otherwise snaps only the conflicting knobs back
 * toward baseline while preserving the user's most recent change.
 */
export function snapHyperparamsToRecordedTrace(
  arch: Architecture,
  dataset: DataSource,
  current: Hyperparameters,
  patch: Partial<Hyperparameters>
): { next: Hyperparameters; snapped: boolean; entry: TraceIndexEntry | null } {
  const exact: Hyperparameters = { ...current, ...patch };
  if (arch === 'Custom Model' || dataset === 'Text Prompt') {
    return { next: exact, snapped: false, entry: null };
  }

  const exactHit = resolveTraceEntry(arch, dataset, exact);
  if (exactHit.entry) {
    return { next: exact, snapped: false, entry: exactHit.entry };
  }

  // Epochs do not affect canonical trace hashing — skip snapping on epoch-only edits.
  const patchKeys = Object.keys(patch).filter((k) => k !== 'epochs');
  if (patchKeys.length === 0) {
    return { next: exact, snapped: false, entry: null };
  }

  const baseline = getBaselineHyperparams(arch, dataset, current);
  const hasBatchPatch = 'batchSize' in patch;
  const candidates: Hyperparameters[] = [
    // 1. Preserve current loss/opt/lr/topology/failureMode, just move batchSize -> 32
    //    (skip when batchSize itself was just clicked so the new batch choice wins)
    ...(!hasBatchPatch ? [{ ...exact, batchSize: 32 }] : []),
    // 2. Preserve current loss + newly patched knob on baseline opt/lr/batch/topology
    { ...baseline, lossFunction: current.lossFunction, ...patch },
    // 3. Preserve newly patched knob on clean baseline
    { ...baseline, ...patch },
    // 4. Preserve newly patched knob with batchSize -> 32 & cleared failureMode
    { ...baseline, batchSize: 32, failureMode: 'None', ...patch },
    // 5. Preserve current config while clearing an active failureMode (e.g. changing opt/lr during a fault)
    { ...exact, failureMode: 'None' },
  ];

  for (const candidate of candidates) {
    const hit = resolveTraceEntry(arch, dataset, candidate);
    if (hit.entry) {
      return { next: candidate, snapped: true, entry: hit.entry };
    }
  }

  return { next: exact, snapped: false, entry: null };
}

export function getCachedTrace(runId: string): RuntimeTrace | null {
  return traceCache.get(runId) ?? null;
}

export async function loadTraceByEntry(entry: TraceIndexEntry): Promise<RuntimeTrace | null> {
  const cached = traceCache.get(entry.runId);
  if (cached) return cached;

  const existingPromise = inflightCache.get(entry.runId);
  if (existingPromise) return existingPromise;

  const promise = (async () => {
    try {
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const traceUrl = resolvePublicAssetUrl(entry.file);
          const res = await fetch(traceUrl);
          if (res.ok) {
            const data = (await res.json()) as RuntimeTrace;
            if (!data || !Array.isArray(data.metrics) || data.metrics.length === 0) {
              return null;
            }
            traceCache.set(entry.runId, data);
            return data;
          }
        } catch {
          // retry once on transient network/restart error
        }
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 300));
        }
      }
      return null;
    } finally {
      inflightCache.delete(entry.runId);
    }
  })();

  inflightCache.set(entry.runId, promise);
  return promise;
}

export function getCachedProbe<T extends TraceProbeData = TraceProbeData>(runId: string): T | null {
  return (probeCache.get(runId) as T) ?? null;
}

export async function loadProbeByEntry(entry: TraceIndexEntry): Promise<TraceProbeData | null> {
  const cached = probeCache.get(entry.runId);
  if (cached) return cached;

  const existing = probeInflightCache.get(entry.runId);
  if (existing) return existing;

  const promise = (async () => {
    try {
      const probeUrl = resolvePublicAssetUrl(`traces/probes/${entry.runId}.json`);
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const res = await fetch(probeUrl);
          if (res.ok) {
            const data = (await res.json()) as TraceProbeData;
            if (!data || typeof data.runId !== 'string') return null;
            probeCache.set(entry.runId, data);
            return data;
          }
        } catch {
          // retry once on transient error
        }
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 300));
        }
      }
      return null;
    } finally {
      probeInflightCache.delete(entry.runId);
    }
  })();

  probeInflightCache.set(entry.runId, promise);
  return promise;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function interpolateTracePoint(trace: RuntimeTrace, step: number): MetricPoint {
  const clampedStep = Math.max(0, Math.min(trace.epochsRecorded * TICKS_PER_EPOCH, step));
  const epochPos = clampedStep / TICKS_PER_EPOCH;
  const e0 = Math.min(trace.epochsRecorded, Math.floor(epochPos));
  const e1 = Math.min(trace.epochsRecorded, e0 + 1);
  const alpha = epochPos - e0;

  const m0 = trace.metrics[e0];
  const m1 = trace.metrics[e1];

  return {
    step: clampedStep,
    loss: lerp(m0[1], m1[1], alpha),
    valLoss: lerp(m0[2], m1[2], alpha),
    accuracy: lerp(m0[3], m1[3], alpha),
    valAccuracy: lerp(m0[4], m1[4], alpha),
  };
}

export function buildTraceSeriesUpToStep(
  trace: RuntimeTrace,
  currentStep: number,
  maxRenderPoints: number = 480
): MetricPoint[] {
  const maxAllowedStep = trace.epochsRecorded * TICKS_PER_EPOCH;
  const endStep = Math.max(0, Math.min(maxAllowedStep, Math.floor(currentStep)));

  if (endStep <= maxRenderPoints) {
    const pts: MetricPoint[] = [];
    for (let s = 0; s <= endStep; s++) {
      pts.push(interpolateTracePoint(trace, s));
    }
    return pts;
  }

  // Keep every exact epoch boundary + evenly sampled intermediate ticks so long
  // runs (up to 300 epochs / 4,800 ticks) retain the full curve without lagging SVG.
  const stride = Math.max(1, Math.ceil(endStep / maxRenderPoints));
  const stepSet = new Set<number>([0, endStep]);
  for (let s = 0; s <= endStep; s += TICKS_PER_EPOCH) {
    stepSet.add(s);
  }
  for (let s = 0; s <= endStep; s += stride) {
    stepSet.add(s);
  }
  const orderedSteps = Array.from(stepSet).sort((a, b) => a - b);
  return orderedSteps.map((s) => interpolateTracePoint(trace, s));
}

export function interpolateLayerStats(trace: RuntimeTrace, step: number): TraceLayerStat[] {
  if (!trace.weights || trace.weights.length === 0) return [];
  const clampedStep = Math.max(0, Math.min(trace.epochsRecorded * TICKS_PER_EPOCH, step));
  const epochPos = clampedStep / TICKS_PER_EPOCH;
  const e0 = Math.min(trace.weights.length - 1, Math.floor(epochPos));
  const e1 = Math.min(trace.weights.length - 1, e0 + 1);
  const alpha = epochPos - e0;

  const layers0 = trace.weights[e0] || [];
  const layers1 = trace.weights[e1] || layers0;

  return layers0.map((l0, idx) => {
    const l1 = layers1[idx] ?? l0;
    const gradNorm =
      clampedStep === 0
        ? l0.gradNorm
        : (() => {
            const g0 = l0.gradNorm ?? 0;
            const g1 = l1.gradNorm ?? g0;
            return lerp(g0, g1, alpha);
          })();
    return {
      name: l0.name,
      mean: lerp(l0.mean, l1.mean, alpha),
      std: lerp(l0.std, l1.std, alpha),
      norm: lerp(l0.norm, l1.norm, alpha),
      gradNorm,
    };
  });
}
