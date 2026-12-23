import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import {
  DATASET_EPOCH_CONFIG,
  getDatasetEpochSpec,
  hashCanonicalConfig,
  MetricSet,
  RuntimeTrace,
  serializeCanonicalConfig,
  SUPPORTED_BATCH_BUCKETS,
  TraceIndexEntry,
  TraceLayerStat,
} from '../src/v2/lib/traceConfig';
import { Architecture, DataSource, FailureMode, LossFunction, Optimizer } from '../src/v2/types';

const ALLOWED_ARCHES = new Set<Architecture>(['CNN', 'Standard NN', 'RNN', 'Transformer', 'GAN', 'DQN']);
const ALLOWED_LOSSES = new Set<LossFunction>(['Cross-Entropy', 'MSE', 'Huber']);
const ALLOWED_OPTIMIZERS = new Set<Optimizer>(['Adam', 'SGD', 'RMSprop']);
const ALLOWED_LRS = new Set<number>([0.1, 0.01, 0.001, 0.0001]);
const ALLOWED_BATCHES = new Set<number>(SUPPORTED_BATCH_BUCKETS);
const ALLOWED_STATUSES = new Set(['ok', 'diverged', 'early_stopped']);
const ALLOWED_FAILURE_MODES = new Set<FailureMode>([
  'None',
  'Exploding Gradients',
  'Vanishing Gradients',
  'Overfitting',
  'Attention Collapse',
  'Mode Collapse',
  'Discriminator Overpowering',
  'Poor Exploration',
]);

const EXPECTED_HEADERS: Record<MetricSet, string[]> = {
  classification: ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc'],
  regression: ['epoch', 'train_loss', 'val_loss', 'train_r2', 'val_r2', 'train_mae', 'val_mae'],
  lm: ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'perplexity'],
  gan: ['epoch', 'g_loss', 'd_loss', 'd_real_acc', 'd_fake_acc'],
  rl: ['epoch', 'mean_reward', 'epsilon', 'td_loss', 'episode_length'],
};

const TOPOLOGY_KEYS: Record<Architecture, string[]> = {
  CNN: ['convLayers', 'poolingType', 'stride'],
  'Standard NN': ['layers', 'mlpNeuronsPerLayer'],
  RNN: ['rnnCellType', 'rnnUnrollSteps'],
  Transformer: ['attentionHeads'],
  DQN: ['dqnExplorationSchedule', 'dqnDiscountFactor'],
  GAN: [],
  'Custom Model': [],
};

interface RawManifestRun {
  run_id: string;
  file: string;
  weights_file: string;
  checkpoints_dir: string | null;
  metric_set: MetricSet;
  epochs_recorded: number;
  seed: number;
  status: 'ok' | 'diverged' | 'early_stopped';
  config: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
    optimizer: Optimizer;
    lr: number;
    batch: number;
    topology: Record<string, string | number>;
    failure_mode?: FailureMode;
  };
  provenance?: {
    dataset_hash?: string;
    dataset_proxy?: string | null;
    host?: string;
  };
}

interface RawManifest {
  contract: string;
  generated_at: string;
  runs: RawManifestRun[];
}

interface RawWeightsFile {
  run_id: string;
  bins: number;
  epochs: {
    epoch: number;
    layers: {
      name: string;
      mean: number;
      std: number;
      norm: number;
      grad_norm?: number;
      hist: number[];
      hist_min: number;
      hist_max: number;
    }[];
  }[];
}

function parseCsvRows(csvText: string): string[][] {
  return csvText
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.length > 0)
    .map((line) => line.split(',').map((c) => c.trim()));
}

function validateFiniteNumber(raw: string, label: string, errors: string[]): number {
  if (raw === '' || raw.toLowerCase() === 'nan' || raw === '-' || raw.toLowerCase() === 'null') {
    errors.push(`${label}: invalid numeric cell "${raw}"`);
    return NaN;
  }
  const n = Number(raw);
  if (!Number.isFinite(n)) {
    errors.push(`${label}: non-finite number "${raw}"`);
  }
  return n;
}

function round5(n: number): number {
  return Math.round(n * 100000) / 100000;
}

function main() {
  const inputPaths =
    process.argv.slice(2).length > 0
      ? process.argv.slice(2)
      : ['/tmp/neuralsight-traces.zip'];
  const tempExtractDirBase = '/tmp/neuralsight-ingest-work';

  for (const inputPath of inputPaths) {
    if (!fs.existsSync(inputPath)) {
      console.error(`Input not found: ${inputPath}`);
      process.exit(1);
    }
  }

  const generatedRunsDir = path.resolve(process.cwd(), 'public/traces');
  fs.rmSync(generatedRunsDir, { recursive: true, force: true });
  fs.mkdirSync(generatedRunsDir, { recursive: true });

  const indexMap: Record<string, TraceIndexEntry> = {};
  const accepted: string[] = [];
  const rejected: { runId: string; reasons: string[] }[] = [];
  const warnings: string[] = [];

  let totalRawBytes = 0;
  let totalGzBytes = 0;

  for (let inputIdx = 0; inputIdx < inputPaths.length; inputIdx++) {
    const inputPath = inputPaths[inputIdx];
    let rootDir = inputPath;
    if (inputPath.endsWith('.zip')) {
      const tempExtractDir = `${tempExtractDirBase}-${inputIdx}`;
      fs.rmSync(tempExtractDir, { recursive: true, force: true });
      fs.mkdirSync(tempExtractDir, { recursive: true });
      execFileSync('unzip', ['-q', '-o', inputPath, '-d', tempExtractDir]);
      const candidate = path.join(tempExtractDir, 'neuralsight-traces');
      rootDir = fs.existsSync(candidate) ? candidate : tempExtractDir;
    }

    const manifestPath = path.join(rootDir, 'manifest.json');
    if (!fs.existsSync(manifestPath)) {
      console.error(`manifest.json not found under ${rootDir}`);
      process.exit(1);
    }

    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as RawManifest;
    if (manifest.contract !== 'neuralsight-trace/1') {
      console.error(`Unsupported contract version: ${manifest.contract}`);
      process.exit(1);
    }

    for (const run of manifest.runs) {
    const errors: string[] = [];
    const cfg = run.config;

    if (!ALLOWED_ARCHES.has(cfg.arch)) errors.push(`invalid arch: ${cfg.arch}`);
    if (!(cfg.dataset in DATASET_EPOCH_CONFIG)) errors.push(`invalid dataset: ${cfg.dataset}`);
    if (!ALLOWED_LOSSES.has(cfg.loss)) errors.push(`invalid loss: ${cfg.loss}`);
    if (!ALLOWED_OPTIMIZERS.has(cfg.optimizer)) errors.push(`invalid optimizer: ${cfg.optimizer}`);
    if (typeof cfg.lr !== 'number' || !ALLOWED_LRS.has(cfg.lr)) errors.push(`invalid lr: ${cfg.lr}`);
    if (typeof cfg.batch !== 'number' || !ALLOWED_BATCHES.has(cfg.batch)) {
      errors.push(`invalid batch: ${cfg.batch}`);
    }
    if (!ALLOWED_STATUSES.has(run.status)) errors.push(`invalid status: ${run.status}`);
    if (cfg.failure_mode !== undefined && !ALLOWED_FAILURE_MODES.has(cfg.failure_mode)) {
      errors.push(`invalid failure_mode: ${cfg.failure_mode}`);
    }

    const expectedTopoKeys = [...(TOPOLOGY_KEYS[cfg.arch] || [])].sort();
    const actualTopoKeys = Object.keys(cfg.topology || {}).sort();
    if (JSON.stringify(expectedTopoKeys) !== JSON.stringify(actualTopoKeys)) {
      errors.push(`topology keys mismatch: got ${actualTopoKeys.join(',')}, expected ${expectedTopoKeys.join(',')}`);
    }

    const canonicalCfg = {
      arch: cfg.arch,
      dataset: cfg.dataset,
      loss: cfg.loss,
      optimizer: cfg.optimizer,
      lr: cfg.lr,
      batch: cfg.batch,
      topology: cfg.topology,
      ...(cfg.failure_mode && cfg.failure_mode !== 'None' ? { failureMode: cfg.failure_mode } : {}),
    };

    // Canonicalize & cross-check Node crypto SHA-256 against pure-TS SHA-256
    const canonicalStr = serializeCanonicalConfig(canonicalCfg);
    const nodeHash = `sha256:${createHash('sha256').update(canonicalStr).digest('hex')}`;
    const tsHash = hashCanonicalConfig(canonicalCfg);
    if (nodeHash !== tsHash) {
      errors.push(`hash engine mismatch: node=${nodeHash} ts=${tsHash}`);
    }
    if (indexMap[tsHash]) {
      errors.push(`duplicate config hash: ${tsHash} already mapped to ${indexMap[tsHash].runId}`);
    }

    const csvPath = path.join(rootDir, run.file);
    const weightsPath = path.join(rootDir, run.weights_file);
    if (!fs.existsSync(csvPath)) errors.push(`missing csv: ${run.file}`);
    if (!fs.existsSync(weightsPath)) errors.push(`missing weights: ${run.weights_file}`);

    if (errors.length > 0) {
      rejected.push({ runId: run.run_id, reasons: errors });
      continue;
    }

    const csvRows = parseCsvRows(fs.readFileSync(csvPath, 'utf-8'));
    const expectedHeader = EXPECTED_HEADERS[run.metric_set];
    if (!expectedHeader || JSON.stringify(csvRows[0]) !== JSON.stringify(expectedHeader)) {
      errors.push(`CSV header mismatch: got ${csvRows[0]?.join(',')}`);
    }

    const dataRows = csvRows.slice(1);
    if (dataRows.length !== run.epochs_recorded + 1) {
      errors.push(`CSV row count ${dataRows.length} != epochs_recorded+1 (${run.epochs_recorded + 1})`);
    }

    const datasetSpec = getDatasetEpochSpec(cfg.dataset, cfg.arch);
    if (run.status === 'ok' && datasetSpec && run.epochs_recorded !== datasetSpec.max) {
      errors.push(`ok run epochs_recorded=${run.epochs_recorded} != dataset max ${datasetSpec.max}`);
    }

    const metrics: [number, number, number, number, number][] = [];
    for (let i = 0; i < dataRows.length; i++) {
      const row = dataRows[i];
      const epochNum = Number(row[0]);
      if (!Number.isInteger(epochNum) || epochNum !== i) {
        errors.push(`non-contiguous epoch at row ${i}: ${row[0]}`);
        break;
      }
      const rawCol1 = validateFiniteNumber(
        row[1],
        `ep ${i} ${run.metric_set === 'rl' ? 'mean_reward' : 'train_loss'}`,
        errors
      );
      const rawCol2 = validateFiniteNumber(
        row[2],
        `ep ${i} ${run.metric_set === 'rl' ? 'epsilon' : 'val_loss'}`,
        errors
      );
      const rawCol3 = validateFiniteNumber(
        row[3],
        `ep ${i} ${run.metric_set === 'gan' ? 'd_real_acc' : run.metric_set === 'rl' ? 'td_loss' : 'train_score'}`,
        errors
      );
      const rawCol4 = validateFiniteNumber(
        row[4],
        `ep ${i} ${run.metric_set === 'gan' ? 'd_fake_acc' : run.metric_set === 'rl' ? 'episode_length' : 'val_score'}`,
        errors
      );

      if (run.metric_set === 'classification' || run.metric_set === 'lm' || run.metric_set === 'gan') {
        if (rawCol3 < 0 || rawCol3 > 1 || rawCol4 < 0 || rawCol4 > 1) {
          errors.push(`ep ${i}: ${run.metric_set} score out of [0,1] (${rawCol3}, ${rawCol4})`);
        }
      }
      if (run.metric_set === 'rl') {
        if (rawCol2 < 0 || rawCol2 > 1) {
          errors.push(`ep ${i}: rl epsilon out of [0,1] (${rawCol2})`);
        }
        if (rawCol3 < 0) {
          errors.push(`ep ${i}: rl td_loss must be >= 0 (${rawCol3})`);
        }
        if (rawCol4 <= 0) {
          errors.push(`ep ${i}: rl episode_length must be > 0 (${rawCol4})`);
        }
      }
      if (run.metric_set === 'lm' && row.length >= 6) {
        const ppl = validateFiniteNumber(row[5], `ep ${i} perplexity`, errors);
        if (Number.isFinite(ppl) && ppl <= 0) {
          errors.push(`ep ${i}: perplexity must be > 0 (${ppl})`);
        }
      }
      if (run.metric_set === 'regression' && row.length >= 7) {
        validateFiniteNumber(row[5], `ep ${i} train_mae`, errors);
        validateFiniteNumber(row[6], `ep ${i} val_mae`, errors);
      }

      // RuntimeTrace stores [epoch, loss, valLoss, accuracy, valAccuracy].
      // - GAN CSV: [epoch, g_loss, d_loss, d_real_acc, d_fake_acc] -> [ep, g_loss, d_loss, d_fake_acc, d_real_acc]
      // - RL CSV:  [epoch, mean_reward, epsilon, td_loss, episode_length] -> [ep, td_loss, episode_length, mean_reward, epsilon]
      const trainLoss = run.metric_set === 'rl' ? rawCol3 : rawCol1;
      const valLoss = run.metric_set === 'rl' ? rawCol4 : rawCol2;
      const trainScore = run.metric_set === 'gan' ? rawCol4 : run.metric_set === 'rl' ? rawCol1 : rawCol3;
      const valScore = run.metric_set === 'gan' ? rawCol3 : run.metric_set === 'rl' ? rawCol2 : rawCol4;

      metrics.push([epochNum, round5(trainLoss), round5(valLoss), round5(trainScore), round5(valScore)]);
    }

    // Behavioral check: warn if final train loss worsened relative to epoch 0 (except intentional failure modes)
    if (
      (!cfg.failure_mode || cfg.failure_mode === 'None') &&
      metrics.length > 5 &&
      metrics[metrics.length - 1][1] > metrics[0][1] * 1.15
    ) {
      warnings.push(`${run.run_id}: final train_loss (${metrics[metrics.length - 1][1]}) > initial (${metrics[0][1]})`);
    }

    const rawWeights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as RawWeightsFile;
    if (rawWeights.bins !== 7) {
      errors.push(`weights bins=${rawWeights.bins}, expected 7`);
    }
    if (rawWeights.epochs.length !== dataRows.length) {
      errors.push(`weights epochs=${rawWeights.epochs.length} != CSV rows ${dataRows.length}`);
    }

    const weights: TraceLayerStat[][] = [];
    for (let i = 0; i < rawWeights.epochs.length; i++) {
      const ep = rawWeights.epochs[i];
      if (ep.epoch !== i) {
        errors.push(`weights epoch ${ep.epoch} != ${i}`);
        break;
      }
      const layerStats: TraceLayerStat[] = [];
      for (const lay of ep.layers) {
        if (i === 0 && lay.grad_norm !== undefined) {
          errors.push(`epoch 0 layer ${lay.name} unexpectedly includes grad_norm`);
        }
        if (!Array.isArray(lay.hist) || lay.hist.length !== 7) {
          errors.push(`epoch ${i} layer ${lay.name} hist length != 7`);
        }
        if (
          !Number.isFinite(lay.mean) ||
          !Number.isFinite(lay.std) ||
          !Number.isFinite(lay.norm) ||
          (lay.grad_norm !== undefined && !Number.isFinite(lay.grad_norm))
        ) {
          errors.push(`epoch ${i} layer ${lay.name} has non-finite weight stat`);
        }
        const stat: TraceLayerStat = {
          name: lay.name,
          mean: round5(lay.mean),
          std: round5(lay.std),
          norm: round5(lay.norm),
        };
        if (lay.grad_norm !== undefined) {
          stat.gradNorm = round5(lay.grad_norm);
        }
        layerStats.push(stat);
      }
      weights.push(layerStats);
    }

    if (errors.length > 0) {
      rejected.push({ runId: run.run_id, reasons: errors });
      continue;
    }

    const runtimeTrace: RuntimeTrace = {
      runId: run.run_id,
      metricSet: run.metric_set,
      epochsRecorded: run.epochs_recorded,
      status: run.status,
      metrics,
      weights,
    };

    const outFileName = `${run.run_id}.json`;
    const outJson = JSON.stringify(runtimeTrace);
    const outGz = gzipSync(Buffer.from(outJson));
    totalRawBytes += Buffer.byteLength(outJson);
    totalGzBytes += outGz.length;

    fs.writeFileSync(path.join(generatedRunsDir, outFileName), outJson);

    indexMap[tsHash] = {
      runId: run.run_id,
      arch: cfg.arch,
      dataset: cfg.dataset,
      metricSet: run.metric_set,
      epochsRecorded: run.epochs_recorded,
      status: run.status,
      file: `/traces/${outFileName}`,
    };
    accepted.push(run.run_id);
    }
  }

  // Emit static TypeScript index
  const generatedDir = path.resolve(process.cwd(), 'src/v2/generated');
  fs.mkdirSync(generatedDir, { recursive: true });
  const tsIndexContent = `// Auto-generated by scripts/ingest-traces.ts — do not edit manually.\nimport type { TraceIndexEntry } from '../lib/traceConfig';\n\nexport const TRACE_INDEX: Record<string, TraceIndexEntry> = ${JSON.stringify(indexMap, null, 2)};\n`;
  fs.writeFileSync(path.join(generatedDir, 'traceIndex.ts'), tsIndexContent);

  // Coverage gap summary for P0+P0b (+ P1 loss variants)
  const p0Datasets: {
    arch: Architecture;
    dataset: DataSource;
    defaultLoss: LossFunction;
    allLosses: LossFunction[];
  }[] = [
    {
      arch: 'CNN',
      dataset: 'MNIST (Handwriting)',
      defaultLoss: 'Cross-Entropy',
      allLosses: ['Cross-Entropy', 'MSE', 'Huber'],
    },
    {
      arch: 'CNN',
      dataset: 'CIFAR-10 (Objects/Animals)',
      defaultLoss: 'Cross-Entropy',
      allLosses: ['Cross-Entropy', 'MSE', 'Huber'],
    },
    {
      arch: 'CNN',
      dataset: 'Medical Scans (X-Rays)',
      defaultLoss: 'Cross-Entropy',
      allLosses: ['Cross-Entropy', 'MSE', 'Huber'],
    },
    {
      arch: 'Standard NN',
      dataset: 'Iris Flowers (Classification)',
      defaultLoss: 'Cross-Entropy',
      allLosses: ['Cross-Entropy', 'MSE', 'Huber'],
    },
    {
      arch: 'Standard NN',
      dataset: 'Boston Housing (Regression)',
      defaultLoss: 'MSE',
      allLosses: ['MSE', 'Huber'],
    },
    {
      arch: 'Standard NN',
      dataset: 'Customer Churn (Binary)',
      defaultLoss: 'Cross-Entropy',
      allLosses: ['Cross-Entropy', 'MSE', 'Huber'],
    },
  ];

  const missingP0: string[] = [];
  const missingP1: string[] = [];
  for (const pair of p0Datasets) {
    const topo =
      pair.arch === 'CNN'
        ? { convLayers: 2, poolingType: 'Max', stride: 1 }
        : { layers: 4, mlpNeuronsPerLayer: 8 };
    for (const loss of pair.allLosses) {
      for (const lr of [0.1, 0.01, 0.001, 0.0001]) {
        for (const opt of ['Adam', 'SGD', 'RMSprop'] as Optimizer[]) {
          const h = hashCanonicalConfig({
            arch: pair.arch,
            dataset: pair.dataset,
            loss,
            optimizer: opt,
            lr,
            batch: 32,
            topology: topo,
          });
          if (!indexMap[h]) {
            const label = `${pair.arch} | ${pair.dataset} | ${loss} | ${opt} | lr=${lr} | b=32`;
            if (loss === pair.defaultLoss) {
              missingP0.push(label);
            } else {
              missingP1.push(label);
            }
          }
        }
      }
    }
    for (const b of SUPPORTED_BATCH_BUCKETS.filter((x) => x !== 32)) {
      const h = hashCanonicalConfig({
        arch: pair.arch,
        dataset: pair.dataset,
        loss: pair.defaultLoss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: b,
        topology: topo,
      });
      if (!indexMap[h]) missingP0.push(`${pair.arch} | ${pair.dataset} | Adam | lr=0.01 | b=${b}`);
    }
  }

  // Coverage gap summary for P2 (RNN baseline matrix)
  const p2Datasets: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
  }[] = [
    {
      arch: 'RNN',
      dataset: 'Language Translation (En -> Fr)',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'RNN',
      dataset: 'IMDB Sentiment Reviews',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'RNN',
      dataset: 'Stock Price History',
      loss: 'MSE',
    },
  ];

  const missingP2: string[] = [];
  const p2Topo = { rnnCellType: 'LSTM', rnnUnrollSteps: 5 };
  for (const pair of p2Datasets) {
    for (const lr of [0.1, 0.01, 0.001, 0.0001]) {
      for (const opt of ['Adam', 'SGD', 'RMSprop'] as Optimizer[]) {
        const h = hashCanonicalConfig({
          arch: pair.arch,
          dataset: pair.dataset,
          loss: pair.loss,
          optimizer: opt,
          lr,
          batch: 32,
          topology: p2Topo,
        });
        if (!indexMap[h]) {
          missingP2.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | ${opt} | lr=${lr} | b=32`);
        }
      }
    }
    for (const b of SUPPORTED_BATCH_BUCKETS.filter((x) => x !== 32)) {
      const h = hashCanonicalConfig({
        arch: pair.arch,
        dataset: pair.dataset,
        loss: pair.loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: b,
        topology: p2Topo,
      });
      if (!indexMap[h]) {
        missingP2.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | Adam | lr=0.01 | b=${b}`);
      }
    }
  }

  // Coverage gap summary for P3 (Transformer baseline matrix)
  const p3Datasets: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
  }[] = [
    {
      arch: 'Transformer',
      dataset: 'Language Translation (En -> Fr)',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'Transformer',
      dataset: 'IMDB Sentiment Reviews',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'Transformer',
      dataset: 'Stock Price History',
      loss: 'MSE',
    },
  ];

  const missingP3: string[] = [];
  const p3Topo = { attentionHeads: 2 };
  for (const pair of p3Datasets) {
    for (const lr of [0.1, 0.01, 0.001, 0.0001]) {
      for (const opt of ['Adam', 'SGD', 'RMSprop'] as Optimizer[]) {
        const h = hashCanonicalConfig({
          arch: pair.arch,
          dataset: pair.dataset,
          loss: pair.loss,
          optimizer: opt,
          lr,
          batch: 32,
          topology: p3Topo,
        });
        if (!indexMap[h]) {
          missingP3.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | ${opt} | lr=${lr} | b=32`);
        }
      }
    }
    for (const b of SUPPORTED_BATCH_BUCKETS.filter((x) => x !== 32)) {
      const h = hashCanonicalConfig({
        arch: pair.arch,
        dataset: pair.dataset,
        loss: pair.loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: b,
        topology: p3Topo,
      });
      if (!indexMap[h]) {
        missingP3.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | Adam | lr=0.01 | b=${b}`);
      }
    }
  }

  // Coverage gap summary for P4 (GAN baseline matrix)
  const p4Datasets: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
  }[] = [
    {
      arch: 'GAN',
      dataset: 'Celebrity Faces (CelebA)',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'GAN',
      dataset: 'MNIST (Handwriting)',
      loss: 'Cross-Entropy',
    },
    {
      arch: 'GAN',
      dataset: 'Art Landscapes',
      loss: 'Cross-Entropy',
    },
  ];

  const missingP4: string[] = [];
  const p4Topo = {};
  for (const pair of p4Datasets) {
    for (const lr of [0.1, 0.01, 0.001, 0.0001]) {
      for (const opt of ['Adam', 'SGD', 'RMSprop'] as Optimizer[]) {
        const h = hashCanonicalConfig({
          arch: pair.arch,
          dataset: pair.dataset,
          loss: pair.loss,
          optimizer: opt,
          lr,
          batch: 32,
          topology: p4Topo,
        });
        if (!indexMap[h]) {
          missingP4.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | ${opt} | lr=${lr} | b=32`);
        }
      }
    }
    for (const b of SUPPORTED_BATCH_BUCKETS.filter((x) => x !== 32)) {
      const h = hashCanonicalConfig({
        arch: pair.arch,
        dataset: pair.dataset,
        loss: pair.loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: b,
        topology: p4Topo,
      });
      if (!indexMap[h]) {
        missingP4.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | Adam | lr=0.01 | b=${b}`);
      }
    }
  }

  // Coverage gap summary for P5 (DQN baseline matrix)
  const p5Datasets: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
  }[] = [
    {
      arch: 'DQN',
      dataset: 'Gridworld Maze',
      loss: 'MSE',
    },
    {
      arch: 'DQN',
      dataset: 'CartPole',
      loss: 'MSE',
    },
    {
      arch: 'DQN',
      dataset: 'Market Trading',
      loss: 'MSE',
    },
  ];

  const missingP5: string[] = [];
  const p5Topo = { dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 };
  for (const pair of p5Datasets) {
    for (const lr of [0.1, 0.01, 0.001, 0.0001]) {
      for (const opt of ['Adam', 'SGD', 'RMSprop'] as Optimizer[]) {
        const h = hashCanonicalConfig({
          arch: pair.arch,
          dataset: pair.dataset,
          loss: pair.loss,
          optimizer: opt,
          lr,
          batch: 32,
          topology: p5Topo,
        });
        if (!indexMap[h]) {
          missingP5.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | ${opt} | lr=${lr} | b=32`);
        }
      }
    }
    for (const b of SUPPORTED_BATCH_BUCKETS.filter((x) => x !== 32)) {
      const h = hashCanonicalConfig({
        arch: pair.arch,
        dataset: pair.dataset,
        loss: pair.loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: b,
        topology: p5Topo,
      });
      if (!indexMap[h]) {
        missingP5.push(`${pair.arch} | ${pair.dataset} | ${pair.loss} | Adam | lr=0.01 | b=${b}`);
      }
    }
  }

  // Coverage gap summary for P6 (non-baseline topologies + remaining valid losses)
  const missingP6: string[] = [];

  // 6A. Standard NN non-baseline topologies (24)
  for (const [dataset, loss] of [
    ['Iris Flowers (Classification)', 'Cross-Entropy'],
    ['Boston Housing (Regression)', 'MSE'],
    ['Customer Churn (Binary)', 'Cross-Entropy'],
  ] as [DataSource, LossFunction][]) {
    for (const layers of [3, 4, 5]) {
      for (const mlpNeuronsPerLayer of [4, 8, 16]) {
        if (layers === 4 && mlpNeuronsPerLayer === 8) continue;
        const h = hashCanonicalConfig({
          arch: 'Standard NN',
          dataset,
          loss,
          optimizer: 'Adam',
          lr: 0.01,
          batch: 32,
          topology: { layers, mlpNeuronsPerLayer },
        });
        if (!indexMap[h]) {
          missingP6.push(`Standard NN | ${dataset} | L=${layers} N=${mlpNeuronsPerLayer}`);
        }
      }
    }
  }

  // 6B. CNN non-baseline topologies (51)
  for (const dataset of [
    'MNIST (Handwriting)',
    'CIFAR-10 (Objects/Animals)',
    'Medical Scans (X-Rays)',
  ] as DataSource[]) {
    for (const convLayers of [1, 2, 3]) {
      for (const poolingType of ['Max', 'Average']) {
        for (const stride of [1, 2, 3]) {
          if (convLayers === 2 && poolingType === 'Max' && stride === 1) continue;
          const h = hashCanonicalConfig({
            arch: 'CNN',
            dataset,
            loss: 'Cross-Entropy',
            optimizer: 'Adam',
            lr: 0.01,
            batch: 32,
            topology: { convLayers, poolingType, stride },
          });
          if (!indexMap[h]) {
            missingP6.push(`CNN | ${dataset} | C=${convLayers} ${poolingType} S=${stride}`);
          }
        }
      }
    }
  }

  // 6C. RNN non-baseline topologies (24) + remaining losses (5)
  for (const [dataset, defaultLoss] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as [DataSource, LossFunction][]) {
    for (const rnnCellType of ['Vanilla RNN', 'LSTM', 'GRU']) {
      for (const rnnUnrollSteps of [3, 5, 8]) {
        if (rnnCellType === 'LSTM' && rnnUnrollSteps === 5) continue;
        const h = hashCanonicalConfig({
          arch: 'RNN',
          dataset,
          loss: defaultLoss,
          optimizer: 'Adam',
          lr: 0.01,
          batch: 32,
          topology: { rnnCellType, rnnUnrollSteps },
        });
        if (!indexMap[h]) {
          missingP6.push(`RNN | ${dataset} | ${rnnCellType} T=${rnnUnrollSteps}`);
        }
      }
    }
    const extraLosses: LossFunction[] =
      dataset === 'Stock Price History' ? ['Huber'] : ['MSE', 'Huber'];
    for (const loss of extraLosses) {
      const h = hashCanonicalConfig({
        arch: 'RNN',
        dataset,
        loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: 32,
        topology: { rnnCellType: 'LSTM', rnnUnrollSteps: 5 },
      });
      if (!indexMap[h]) {
        missingP6.push(`RNN | ${dataset} | ${loss}`);
      }
    }
  }

  // 6D. Transformer non-baseline topologies (6) + remaining losses (5)
  for (const [dataset, defaultLoss] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as [DataSource, LossFunction][]) {
    for (const attentionHeads of [1, 4]) {
      const h = hashCanonicalConfig({
        arch: 'Transformer',
        dataset,
        loss: defaultLoss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: 32,
        topology: { attentionHeads },
      });
      if (!indexMap[h]) {
        missingP6.push(`Transformer | ${dataset} | ${attentionHeads}H`);
      }
    }
    const extraLosses: LossFunction[] =
      dataset === 'Stock Price History' ? ['Huber'] : ['MSE', 'Huber'];
    for (const loss of extraLosses) {
      const h = hashCanonicalConfig({
        arch: 'Transformer',
        dataset,
        loss,
        optimizer: 'Adam',
        lr: 0.01,
        batch: 32,
        topology: { attentionHeads: 2 },
      });
      if (!indexMap[h]) {
        missingP6.push(`Transformer | ${dataset} | ${loss}`);
      }
    }
  }

  // 6E. GAN remaining losses (12)
  for (const dataset of [
    'Celebrity Faces (CelebA)',
    'MNIST (Handwriting)',
    'Art Landscapes',
  ] as DataSource[]) {
    for (const loss of ['MSE', 'Huber'] as LossFunction[]) {
      for (const lr of [0.01, 0.001]) {
        const h = hashCanonicalConfig({
          arch: 'GAN',
          dataset,
          loss,
          optimizer: 'Adam',
          lr,
          batch: 32,
          topology: {},
        });
        if (!indexMap[h]) {
          missingP6.push(`GAN | ${dataset} | ${loss} | lr=${lr}`);
        }
      }
    }
  }

  // 6F. DQN non-baseline topologies (24) + Huber loss (3)
  for (const dataset of ['Gridworld Maze', 'CartPole', 'Market Trading'] as DataSource[]) {
    for (const dqnExplorationSchedule of ['Fast (Greedy)', 'Standard', 'High Exploration']) {
      for (const dqnDiscountFactor of [0.5, 0.9, 0.99]) {
        if (dqnExplorationSchedule === 'Standard' && dqnDiscountFactor === 0.9) continue;
        const h = hashCanonicalConfig({
          arch: 'DQN',
          dataset,
          loss: 'MSE',
          optimizer: 'Adam',
          lr: 0.01,
          batch: 32,
          topology: { dqnExplorationSchedule, dqnDiscountFactor },
        });
        if (!indexMap[h]) {
          missingP6.push(`DQN | ${dataset} | ${dqnExplorationSchedule} g=${dqnDiscountFactor}`);
        }
      }
    }
    const hHuber = hashCanonicalConfig({
      arch: 'DQN',
      dataset,
      loss: 'Huber',
      optimizer: 'Adam',
      lr: 0.01,
      batch: 32,
      topology: { dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 },
    });
    if (!indexMap[hHuber]) {
      missingP6.push(`DQN | ${dataset} | Huber`);
    }
  }

  // Coverage gap summary for P7 (33 failure-mode sandbox presets)
  const missingP7: string[] = [];
  const p7Checks: {
    arch: Architecture;
    dataset: DataSource;
    loss: LossFunction;
    lr: number;
    topology: Record<string, string | number>;
    failureMode: FailureMode;
  }[] = [];

  for (const [dataset, loss] of [
    ['Iris Flowers (Classification)', 'Cross-Entropy'],
    ['Boston Housing (Regression)', 'MSE'],
    ['Customer Churn (Binary)', 'Cross-Entropy'],
  ] as [DataSource, LossFunction][]) {
    p7Checks.push(
      { arch: 'Standard NN', dataset, loss, lr: 0.01, topology: { layers: 4, mlpNeuronsPerLayer: 8 }, failureMode: 'Overfitting' },
      { arch: 'Standard NN', dataset, loss, lr: 0.01, topology: { layers: 5, mlpNeuronsPerLayer: 8 }, failureMode: 'Vanishing Gradients' },
      { arch: 'Standard NN', dataset, loss, lr: 0.1, topology: { layers: 4, mlpNeuronsPerLayer: 8 }, failureMode: 'Exploding Gradients' },
    );
  }
  for (const dataset of ['MNIST (Handwriting)', 'CIFAR-10 (Objects/Animals)', 'Medical Scans (X-Rays)'] as DataSource[]) {
    p7Checks.push(
      { arch: 'CNN', dataset, loss: 'Cross-Entropy', lr: 0.01, topology: { convLayers: 2, poolingType: 'Max', stride: 1 }, failureMode: 'Overfitting' },
      { arch: 'CNN', dataset, loss: 'Cross-Entropy', lr: 0.01, topology: { convLayers: 3, poolingType: 'Max', stride: 1 }, failureMode: 'Vanishing Gradients' },
      { arch: 'CNN', dataset, loss: 'Cross-Entropy', lr: 0.1, topology: { convLayers: 2, poolingType: 'Max', stride: 1 }, failureMode: 'Exploding Gradients' },
    );
  }
  for (const [dataset, loss] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as [DataSource, LossFunction][]) {
    p7Checks.push(
      { arch: 'RNN', dataset, loss, lr: 0.01, topology: { rnnCellType: 'Vanilla RNN', rnnUnrollSteps: 5 }, failureMode: 'Vanishing Gradients' },
      { arch: 'Transformer', dataset, loss, lr: 0.01, topology: { attentionHeads: 2 }, failureMode: 'Attention Collapse' },
    );
  }
  for (const dataset of ['Celebrity Faces (CelebA)', 'MNIST (Handwriting)', 'Art Landscapes'] as DataSource[]) {
    p7Checks.push(
      { arch: 'GAN', dataset, loss: 'Cross-Entropy', lr: 0.01, topology: {}, failureMode: 'Mode Collapse' },
      { arch: 'GAN', dataset, loss: 'Cross-Entropy', lr: 0.01, topology: {}, failureMode: 'Discriminator Overpowering' },
    );
  }
  for (const dataset of ['Gridworld Maze', 'CartPole', 'Market Trading'] as DataSource[]) {
    p7Checks.push(
      { arch: 'DQN', dataset, loss: 'MSE', lr: 0.01, topology: { dqnExplorationSchedule: 'Fast (Greedy)', dqnDiscountFactor: 0.9 }, failureMode: 'Poor Exploration' },
    );
  }

  for (const item of p7Checks) {
    const h = hashCanonicalConfig({
      arch: item.arch,
      dataset: item.dataset,
      loss: item.loss,
      optimizer: 'Adam',
      lr: item.lr,
      batch: 32,
      topology: item.topology,
      failureMode: item.failureMode,
    });
    if (!indexMap[h]) {
      missingP7.push(`${item.arch} | ${item.dataset} | ${item.failureMode}`);
    }
  }

  console.log(`Accepted: ${accepted.length}`);
  console.log(`Rejected: ${rejected.length}`);
  if (rejected.length > 0) console.log('Rejection details:', rejected);
  console.log(`Behavioral warnings: ${warnings.length}`);
  if (warnings.length > 0) console.log(warnings.slice(0, 10).join('\n'));
  console.log(`Missing P0/P0b configs: ${missingP0.length}`);
  if (missingP0.length > 0) console.log(missingP0);
  console.log(`Missing P1 loss-variant configs: ${missingP1.length}`);
  if (missingP1.length > 0 && inputPaths.length > 1) console.log(missingP1);
  console.log(`Missing P2 RNN baseline configs: ${missingP2.length}`);
  if (missingP2.length > 0 && inputPaths.length > 2) console.log(missingP2);
  console.log(`Missing P3 Transformer baseline configs: ${missingP3.length}`);
  if (missingP3.length > 0 && inputPaths.length > 3) console.log(missingP3);
  console.log(`Missing P4 GAN baseline configs: ${missingP4.length}`);
  if (missingP4.length > 0 && inputPaths.length > 4) console.log(missingP4);
  console.log(`Missing P5 DQN baseline configs: ${missingP5.length}`);
  if (missingP5.length > 0 && inputPaths.length > 5) console.log(missingP5);
  console.log(`Missing P6 topology/loss configs: ${missingP6.length}`);
  if (missingP6.length > 0 && inputPaths.length > 6) console.log(missingP6);
  console.log(`Missing P7 failure-mode configs: ${missingP7.length}`);
  if (missingP7.length > 0 && inputPaths.length > 7) console.log(missingP7);
  console.log(
    `Emitted runtime assets: ${(totalRawBytes / 1024 / 1024).toFixed(2)} MB raw, ${(totalGzBytes / 1024).toFixed(1)} KB gzipped`
  );

  if (
    rejected.length > 0 ||
    missingP0.length > 0 ||
    (inputPaths.length > 1 && missingP1.length > 0) ||
    (inputPaths.length > 2 && missingP2.length > 0) ||
    (inputPaths.length > 3 && missingP3.length > 0) ||
    (inputPaths.length > 4 && missingP4.length > 0) ||
    (inputPaths.length > 5 && missingP5.length > 0) ||
    (inputPaths.length > 6 && missingP6.length > 0) ||
    (inputPaths.length > 7 && missingP7.length > 0)
  ) {
    process.exit(1);
  }
}

main();
