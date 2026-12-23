import { Architecture, DataSource, FailureMode, Hyperparameters, LossFunction, Optimizer } from '../types';

export const TRACE_SCHEMA_VERSION = 1;
export const TICKS_PER_EPOCH = 16;

export type MetricSet = 'classification' | 'regression' | 'lm' | 'gan' | 'rl';

export interface DatasetEpochSpec {
  min: number;
  max: number;
  step: number;
  defaultEpochs: number;
  metricSet: MetricSet;
  defaultLoss: LossFunction;
}

export const DATASET_EPOCH_CONFIG: Partial<Record<DataSource, DatasetEpochSpec>> = {
  'Iris Flowers (Classification)': {
    min: 10,
    max: 300,
    step: 10,
    defaultEpochs: 100,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'Customer Churn (Binary)': {
    min: 10,
    max: 200,
    step: 10,
    defaultEpochs: 100,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'Boston Housing (Regression)': {
    min: 10,
    max: 300,
    step: 10,
    defaultEpochs: 100,
    metricSet: 'regression',
    defaultLoss: 'MSE',
  },
  'MNIST (Handwriting)': {
    min: 1,
    max: 15,
    step: 1,
    defaultEpochs: 10,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'CIFAR-10 (Objects/Animals)': {
    min: 5,
    max: 60,
    step: 5,
    defaultEpochs: 30,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'Medical Scans (X-Rays)': {
    min: 5,
    max: 60,
    step: 5,
    defaultEpochs: 30,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'Language Translation (En -> Fr)': {
    min: 5,
    max: 100,
    step: 5,
    defaultEpochs: 40,
    metricSet: 'lm',
    defaultLoss: 'Cross-Entropy',
  },
  'IMDB Sentiment Reviews': {
    min: 5,
    max: 100,
    step: 5,
    defaultEpochs: 40,
    metricSet: 'classification',
    defaultLoss: 'Cross-Entropy',
  },
  'Stock Price History': {
    min: 5,
    max: 100,
    step: 5,
    defaultEpochs: 40,
    metricSet: 'regression',
    defaultLoss: 'MSE',
  },
  'Celebrity Faces (CelebA)': {
    min: 5,
    max: 50,
    step: 5,
    defaultEpochs: 50,
    metricSet: 'gan',
    defaultLoss: 'Cross-Entropy',
  },
  'Art Landscapes': {
    min: 5,
    max: 50,
    step: 5,
    defaultEpochs: 50,
    metricSet: 'gan',
    defaultLoss: 'Cross-Entropy',
  },
  'Gridworld Maze': {
    min: 10,
    max: 150,
    step: 10,
    defaultEpochs: 150,
    metricSet: 'rl',
    defaultLoss: 'MSE',
  },
  'CartPole': {
    min: 10,
    max: 150,
    step: 10,
    defaultEpochs: 150,
    metricSet: 'rl',
    defaultLoss: 'MSE',
  },
  'Market Trading': {
    min: 10,
    max: 150,
    step: 10,
    defaultEpochs: 150,
    metricSet: 'rl',
    defaultLoss: 'MSE',
  },
};

const GAN_EPOCH_SPEC: DatasetEpochSpec = {
  min: 5,
  max: 50,
  step: 5,
  defaultEpochs: 50,
  metricSet: 'gan',
  defaultLoss: 'Cross-Entropy',
};

export const DEFAULT_EPOCH_SPEC: DatasetEpochSpec = {
  min: 10,
  max: 500,
  step: 10,
  defaultEpochs: 100,
  metricSet: 'classification',
  defaultLoss: 'Cross-Entropy',
};

export const SUPPORTED_BATCH_BUCKETS = [32, 64, 128] as const;

export function getDatasetEpochSpec(
  dataSource: DataSource,
  architecture?: Architecture
): DatasetEpochSpec {
  if (architecture === 'GAN') {
    return GAN_EPOCH_SPEC;
  }
  return DATASET_EPOCH_CONFIG[dataSource] ?? DEFAULT_EPOCH_SPEC;
}

export function clampEpochsForDataset(
  dataSource: DataSource,
  epochs: number,
  architecture?: Architecture
): number {
  const spec = getDatasetEpochSpec(dataSource, architecture);
  if (!Number.isFinite(epochs)) return spec.defaultEpochs;
  const clamped = Math.max(spec.min, Math.min(spec.max, Math.round(epochs)));
  const snapped = Math.round((clamped - spec.min) / spec.step) * spec.step + spec.min;
  return Math.max(spec.min, Math.min(spec.max, snapped));
}

export interface CanonicalTraceConfig {
  arch: Architecture;
  dataset: DataSource;
  loss: LossFunction;
  optimizer: Optimizer;
  lr: number;
  batch: number;
  topology: Record<string, string | number>;
  failureMode?: FailureMode;
}

export function buildCanonicalTopology(
  arch: Architecture,
  hyperparams: Hyperparameters
): Record<string, string | number> {
  switch (arch) {
    case 'CNN':
      return {
        convLayers: hyperparams.convLayers ?? 2,
        poolingType: hyperparams.poolingType ?? 'Max',
        stride: hyperparams.stride ?? 1,
      };
    case 'Standard NN':
      return {
        layers: hyperparams.layers ?? 4,
        mlpNeuronsPerLayer: hyperparams.mlpNeuronsPerLayer ?? 8,
      };
    case 'RNN':
      return {
        rnnCellType: hyperparams.rnnCellType ?? 'LSTM',
        rnnUnrollSteps: hyperparams.rnnUnrollSteps ?? 5,
      };
    case 'Transformer':
      return {
        attentionHeads: hyperparams.attentionHeads ?? 2,
      };
    case 'DQN':
      return {
        dqnExplorationSchedule: hyperparams.dqnExplorationSchedule ?? 'Standard',
        dqnDiscountFactor: hyperparams.dqnDiscountFactor ?? 0.9,
      };
    default:
      return {};
  }
}

export function buildCanonicalConfig(
  arch: Architecture,
  dataset: DataSource,
  hyperparams: Hyperparameters
): CanonicalTraceConfig {
  const cfg: CanonicalTraceConfig = {
    arch,
    dataset,
    loss: hyperparams.lossFunction || getDatasetEpochSpec(dataset, arch).defaultLoss,
    optimizer: hyperparams.optimizer || 'Adam',
    lr: Number(hyperparams.learningRate),
    batch: Number(hyperparams.batchSize || 32),
    topology: buildCanonicalTopology(arch, hyperparams),
  };
  if (hyperparams.failureMode && hyperparams.failureMode !== 'None') {
    cfg.failureMode = hyperparams.failureMode;
  }
  return cfg;
}

function sortObjectDeep(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortObjectDeep);
  }
  if (value !== null && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(obj).sort()) {
      const val = obj[key];
      if (val !== undefined) {
        sorted[key] = sortObjectDeep(val);
      }
    }
    return sorted;
  }
  return value;
}

export function serializeCanonicalConfig(
  config: CanonicalTraceConfig,
  version: number = TRACE_SCHEMA_VERSION
): string {
  const base: Record<string, unknown> = {
    v: version,
    arch: config.arch,
    dataset: config.dataset,
    loss: config.loss,
    optimizer: config.optimizer,
    lr: config.lr,
    batch: config.batch,
    topology: config.topology,
  };
  if (config.failureMode && config.failureMode !== 'None') {
    base.failureMode = config.failureMode;
  }
  const payload = sortObjectDeep(base);
  return JSON.stringify(payload);
}

// Pure-TS synchronous SHA-256 (FIPS 180-4) so canonical hashing works identically
// across Node and browser runtimes with zero async delay.
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256Hex(input: string): string {
  const bytes = new TextEncoder().encode(input);
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;

  const view = new DataView(padded.buffer);
  const hi = Math.floor(bitLen / 0x100000000);
  const lo = bitLen >>> 0;
  view.setUint32(paddedLen - 8, hi, false);
  view.setUint32(paddedLen - 4, lo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  const rotr = (x: number, n: number) => (x >>> n) | (x << (32 - n));

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((n) => n.toString(16).padStart(8, '0'))
    .join('');
}

export function hashCanonicalConfig(
  config: CanonicalTraceConfig,
  version: number = TRACE_SCHEMA_VERSION
): string {
  return `sha256:${sha256Hex(serializeCanonicalConfig(config, version))}`;
}

export interface TraceIndexEntry {
  runId: string;
  arch: Architecture;
  dataset: DataSource;
  metricSet: MetricSet;
  epochsRecorded: number;
  status: 'ok' | 'diverged' | 'early_stopped';
  file: string;
}

export interface TraceLayerStat {
  name: string;
  mean: number;
  std: number;
  norm: number;
  gradNorm?: number;
}

export interface RuntimeTrace {
  runId: string;
  metricSet: MetricSet;
  epochsRecorded: number;
  status: 'ok' | 'diverged' | 'early_stopped';
  /** Compact tuple per epoch 0..N: [epoch, trainLoss, valLoss, trainScore, valScore] */
  metrics: [number, number, number, number, number][];
  /** Per-epoch layer weight stats indexed by epoch 0..N */
  weights: TraceLayerStat[][];
}
