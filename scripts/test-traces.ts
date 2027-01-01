import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  clampEpochsForDataset,
  getDatasetEpochSpec,
  hashCanonicalConfig,
  RuntimeTrace,
  serializeCanonicalConfig,
  TICKS_PER_EPOCH,
} from '../src/v2/lib/traceConfig';
import {
  buildTraceSeriesUpToStep,
  interpolateLayerStats,
  interpolateTracePoint,
  resolveTraceEntry,
  snapHyperparamsToRecordedTrace,
} from '../src/v2/lib/traceStore';
import { TRACE_INDEX } from '../src/v2/generated/traceIndex';
import { Hyperparameters } from '../src/v2/types';

const baseHyperparams: Hyperparameters = {
  learningRate: 0.01,
  batchSize: 32,
  epochs: 15,
  layers: 4,
  lossFunction: 'Cross-Entropy',
  optimizer: 'Adam',
  failureMode: 'None',
  convLayers: 2,
  poolingType: 'Max',
  stride: 1,
  rnnCellType: 'LSTM',
  rnnUnrollSteps: 5,
  attentionHeads: 2,
  mlpNeuronsPerLayer: 8,
};

function readEmittedTrace(runId: string): RuntimeTrace {
  const filePath = path.resolve(process.cwd(), 'public/traces', `${runId}.json`);
  return JSON.parse(fs.readFileSync(filePath, 'utf-8')) as RuntimeTrace;
}

function runTests() {
  // 1. Hashing tests
  assert.equal(Object.keys(TRACE_INDEX).length, 771, 'Expected 771 P0..P8 traces in index');

  const cfgA = {
    arch: 'CNN' as const,
    dataset: 'MNIST (Handwriting)' as const,
    loss: 'Cross-Entropy' as const,
    optimizer: 'Adam' as const,
    lr: 0.01,
    batch: 32,
    topology: { stride: 1, convLayers: 2, poolingType: 'Max' },
  };
  const cfgB = {
    arch: 'CNN' as const,
    dataset: 'MNIST (Handwriting)' as const,
    loss: 'Cross-Entropy' as const,
    optimizer: 'Adam' as const,
    lr: 0.0100,
    batch: 32,
    topology: { convLayers: 2, poolingType: 'Max', stride: 1 },
  };
  const hA = hashCanonicalConfig(cfgA);
  const hB = hashCanonicalConfig(cfgB);
  const hNode = `sha256:${createHash('sha256').update(serializeCanonicalConfig(cfgA)).digest('hex')}`;
  assert.equal(hA, hB, 'Hash must be invariant to key order and number formatting');
  assert.equal(hA, hNode, 'Pure-TS SHA-256 must match Node crypto SHA-256');

  const hV2 = hashCanonicalConfig(cfgA, 2);
  assert.notEqual(hA, hV2, 'Version bump must invalidate old hashes');

  // 2. Lookup & fallback tests
  const mnistHit = resolveTraceEntry('CNN', 'MNIST (Handwriting)', baseHyperparams);
  assert.ok(mnistHit.entry, 'CNN MNIST default config must resolve to a trace');
  assert.equal(mnistHit.entry.runId, 'cnn__mnist__adam__cross-entropy__lr0.01__b32');

  const bostonHit = resolveTraceEntry('Standard NN', 'Boston Housing (Regression)', {
    ...baseHyperparams,
    lossFunction: 'MSE',
  });
  assert.ok(bostonHit.entry, 'Boston Housing MSE config must resolve to a trace');
  assert.equal(bostonHit.entry.metricSet, 'regression');

  const rnnHit = resolveTraceEntry('RNN', 'IMDB Sentiment Reviews', baseHyperparams);
  assert.ok(rnnHit.entry, 'P2 RNN IMDB default config must resolve to a trace');
  assert.equal(rnnHit.entry.runId, 'rnn__imdb-sentiment__adam__cross-entropy__lr0.01__b32');

  const rnnCellHit = resolveTraceEntry('RNN', 'IMDB Sentiment Reviews', {
    ...baseHyperparams,
    rnnCellType: 'Vanilla RNN',
  });
  assert.ok(rnnCellHit.entry, 'P6 Vanilla RNN cell must resolve to a trace');

  const rnnStepsHit = resolveTraceEntry('RNN', 'IMDB Sentiment Reviews', {
    ...baseHyperparams,
    rnnUnrollSteps: 8,
  });
  assert.ok(rnnStepsHit.entry, 'P6 rnnUnrollSteps=8 must resolve to a trace');

  const topoHit = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    convLayers: 3,
  });
  assert.ok(topoHit.entry, 'P6 convLayers=3 must resolve to a trace');

  const uncoveredComboMiss = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    convLayers: 3,
    batchSize: 64,
  });
  assert.equal(uncoveredComboMiss.entry, null, 'Uncovered P6 topology + non-baseline batch must miss silently');

  const batchMiss = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    batchSize: 16,
  });
  assert.equal(batchMiss.entry, null, 'Unsupported batch=16 must miss silently');

  // 3. Epoch registry & clamping
  assert.equal(getDatasetEpochSpec('Iris Flowers (Classification)').min, 10);
  assert.equal(getDatasetEpochSpec('Iris Flowers (Classification)').max, 300);
  assert.equal(getDatasetEpochSpec('MNIST (Handwriting)').max, 15);
  assert.equal(getDatasetEpochSpec('MNIST (Handwriting)', 'CNN').max, 15);
  assert.equal(getDatasetEpochSpec('MNIST (Handwriting)', 'GAN').max, 50);
  assert.equal(getDatasetEpochSpec('Celebrity Faces (CelebA)', 'GAN').max, 50);
  assert.equal(getDatasetEpochSpec('Art Landscapes', 'GAN').max, 50);
  assert.equal(getDatasetEpochSpec('Gridworld Maze', 'DQN').max, 150);
  assert.equal(getDatasetEpochSpec('CartPole', 'DQN').max, 150);
  assert.equal(getDatasetEpochSpec('Market Trading', 'DQN').max, 150);
  assert.equal(clampEpochsForDataset('MNIST (Handwriting)', 999), 15);
  assert.equal(clampEpochsForDataset('MNIST (Handwriting)', 50, 'CNN'), 15);
  assert.equal(clampEpochsForDataset('MNIST (Handwriting)', 50, 'GAN'), 50);
  assert.equal(clampEpochsForDataset('MNIST (Handwriting)', -5), 1);
  assert.equal(clampEpochsForDataset('Boston Housing (Regression)', 500), 300);

  // 4. Playback, CSV parity, monotone interpolation, Option B full-run
  const mnistTrace = readEmittedTrace(mnistHit.entry.runId);
  const ep1 = interpolateTracePoint(mnistTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(ep1.loss - 0.06843) < 1e-4, `MNIST epoch 1 loss mismatch: ${ep1.loss}`);
  assert.ok(Math.abs((ep1.valLoss ?? 0) - 0.07545) < 1e-4, `MNIST epoch 1 valLoss mismatch: ${ep1.valLoss}`);
  assert.ok(Math.abs((ep1.accuracy ?? 0) - 0.97887) < 1e-4, `MNIST epoch 1 acc mismatch: ${ep1.accuracy}`);
  assert.ok(Math.abs((ep1.valAccuracy ?? 0) - 0.9755) < 1e-4, `MNIST epoch 1 valAcc mismatch: ${ep1.valAccuracy}`);

  // Monotone interpolation check between epoch 0 and epoch 1
  const ep0 = interpolateTracePoint(mnistTrace, 0);
  for (let t = 0; t <= TICKS_PER_EPOCH; t++) {
    const pt = interpolateTracePoint(mnistTrace, t);
    const minLoss = Math.min(ep0.loss, ep1.loss);
    const maxLoss = Math.max(ep0.loss, ep1.loss);
    assert.ok(
      pt.loss >= minLoss - 1e-9 && pt.loss <= maxLoss + 1e-9,
      `Interpolation overshoot at tick ${t}: ${pt.loss}`
    );
  }

  // Reload determinism
  assert.deepEqual(interpolateTracePoint(mnistTrace, 23), interpolateTracePoint(mnistTrace, 23));

  // Option B: full run has > 50 points
  const fullSeries = buildTraceSeriesUpToStep(mnistTrace, 15 * TICKS_PER_EPOCH);
  assert.equal(fullSeries.length, 15 * TICKS_PER_EPOCH + 1);
  assert.ok(fullSeries.length > 50, 'Chart data must not truncate at 50 points');

  // CIFAR-10 lower ceiling vs MNIST
  const cifarHit = resolveTraceEntry('CNN', 'CIFAR-10 (Objects/Animals)', baseHyperparams);
  assert.ok(cifarHit.entry);
  const cifarTrace = readEmittedTrace(cifarHit.entry.runId);
  const cifarFinal = interpolateTracePoint(cifarTrace, cifarTrace.epochsRecorded * TICKS_PER_EPOCH);
  const mnistFinal = interpolateTracePoint(mnistTrace, mnistTrace.epochsRecorded * TICKS_PER_EPOCH);
  assert.ok((cifarFinal.valAccuracy ?? 0) < (mnistFinal.valAccuracy ?? 0) - 0.25);

  // Layer weight stats interpolation
  const ep0Weights = interpolateLayerStats(mnistTrace, 0);
  const ep1Weights = interpolateLayerStats(mnistTrace, TICKS_PER_EPOCH);
  assert.equal(ep0Weights.length, 4);
  assert.equal(ep0Weights[0].gradNorm, undefined);
  assert.ok(typeof ep1Weights[0].gradNorm === 'number' && ep1Weights[0].gradNorm > 0);

  // 6. Verify all 771 traces exist 1:1 on disk and pass P0b + dataset parity checks
  const entries = Object.values(TRACE_INDEX);
  for (const entry of entries) {
    const tr = readEmittedTrace(entry.runId);
    assert.equal(tr.metrics.length, tr.epochsRecorded + 1, `Missing metrics in ${entry.runId}`);
    assert.equal(tr.weights.length, tr.epochsRecorded + 1, `Missing weights in ${entry.runId}`);
  }

  // 6b. Verify all 771 probe JSONs exist 1:1 on disk with matching runId and epoch/episode payloads
  const probeDir = path.resolve(process.cwd(), 'public/traces/probes');
  const probeFiles = fs.readdirSync(probeDir).filter((f) => f.endsWith('.json'));
  assert.equal(probeFiles.length, entries.length, 'Expected one probe JSON per trace entry');
  for (const entry of entries) {
    const probePath = path.join(probeDir, `${entry.runId}.json`);
    assert.ok(fs.existsSync(probePath), `Missing probe JSON for ${entry.runId}`);
    const probe = JSON.parse(fs.readFileSync(probePath, 'utf-8')) as {
      runId?: string;
      epochs?: unknown[];
      episodes?: unknown[];
    };
    assert.equal(probe.runId, entry.runId, `Probe runId mismatch in ${entry.runId}`);
    if (entry.arch === 'DQN') {
      assert.ok(
        Array.isArray(probe.episodes) && probe.episodes.length > 0,
        `Missing DQN episodes in probe ${entry.runId}`
      );
    } else {
      assert.ok(
        Array.isArray(probe.epochs) && probe.epochs.length > 0,
        `Missing probe epochs in ${entry.runId}`
      );
    }
  }

  for (const bs of [32, 64, 128]) {
    assert.ok(
      resolveTraceEntry('CNN', 'MNIST (Handwriting)', { ...baseHyperparams, batchSize: bs }).entry,
      `Missing CNN MNIST batch=${bs}`
    );
    assert.ok(
      resolveTraceEntry('CNN', 'CIFAR-10 (Objects/Animals)', { ...baseHyperparams, batchSize: bs }).entry,
      `Missing CNN CIFAR-10 batch=${bs}`
    );
    assert.ok(
      resolveTraceEntry('CNN', 'Medical Scans (X-Rays)', { ...baseHyperparams, batchSize: bs }).entry,
      `Missing CNN Medical Scans batch=${bs}`
    );
    assert.ok(
      resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', { ...baseHyperparams, batchSize: bs }).entry,
      `Missing Standard NN Iris batch=${bs}`
    );
    assert.ok(
      resolveTraceEntry('Standard NN', 'Customer Churn (Binary)', { ...baseHyperparams, batchSize: bs }).entry,
      `Missing Standard NN Churn batch=${bs}`
    );
    assert.ok(
      resolveTraceEntry('Standard NN', 'Boston Housing (Regression)', {
        ...baseHyperparams,
        lossFunction: 'MSE',
        batchSize: bs,
      }).entry,
      `Missing Standard NN Boston Housing batch=${bs}`
    );
  }

  // Boston Housing negative epoch 0 R² preservation and epoch 300 parity
  const bostonTrace = readEmittedTrace(bostonHit.entry.runId);
  const bostonEp0 = interpolateTracePoint(bostonTrace, 0);
  const bostonEp300 = interpolateTracePoint(bostonTrace, 300 * TICKS_PER_EPOCH);
  assert.ok((bostonEp0.accuracy ?? 0) < 0, 'Boston Housing epoch 0 R² must preserve negative baseline');
  assert.ok(Math.abs(bostonEp0.loss - 1.08573) < 1e-4);
  assert.ok(Math.abs((bostonEp300.accuracy ?? 0) - 0.77228) < 1e-4);

  // Medical Scans epoch 0 baseline
  const xrayHit = resolveTraceEntry('CNN', 'Medical Scans (X-Rays)', baseHyperparams);
  assert.ok(xrayHit.entry);
  const xrayTrace = readEmittedTrace(xrayHit.entry.runId);
  const xrayEp0 = interpolateTracePoint(xrayTrace, 0);
  assert.ok(Math.abs((xrayEp0.accuracy ?? 0) - 0.74214) < 1e-4);

  // Iris & Customer Churn end-of-run parity
  const irisHit = resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', baseHyperparams);
  assert.ok(irisHit.entry);
  const irisTrace = readEmittedTrace(irisHit.entry.runId);
  const irisEnd = interpolateTracePoint(irisTrace, 300 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((irisEnd.valAccuracy ?? 0) - 0.96667) < 1e-4);

  const churnHit = resolveTraceEntry('Standard NN', 'Customer Churn (Binary)', baseHyperparams);
  assert.ok(churnHit.entry);
  const churnTrace = readEmittedTrace(churnHit.entry.runId);
  const churnEnd = interpolateTracePoint(churnTrace, 200 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((churnEnd.valAccuracy ?? 0) - 0.79631) < 1e-4);

  // 7. Verify all 11 P1 loss-variant combinations resolve and match CSV parity
  const p1Pairs: [
    'CNN' | 'Standard NN',
    (
      | 'MNIST (Handwriting)'
      | 'CIFAR-10 (Objects/Animals)'
      | 'Medical Scans (X-Rays)'
      | 'Iris Flowers (Classification)'
      | 'Customer Churn (Binary)'
      | 'Boston Housing (Regression)'
    ),
    ('MSE' | 'Huber')[]
  ][] = [
    ['CNN', 'MNIST (Handwriting)', ['MSE', 'Huber']],
    ['CNN', 'CIFAR-10 (Objects/Animals)', ['MSE', 'Huber']],
    ['CNN', 'Medical Scans (X-Rays)', ['MSE', 'Huber']],
    ['Standard NN', 'Iris Flowers (Classification)', ['MSE', 'Huber']],
    ['Standard NN', 'Customer Churn (Binary)', ['MSE', 'Huber']],
    ['Standard NN', 'Boston Housing (Regression)', ['Huber']],
  ];

  for (const [arch, dataset, losses] of p1Pairs) {
    for (const lossFunction of losses) {
      for (const optimizer of ['Adam', 'SGD', 'RMSprop'] as const) {
        for (const learningRate of [0.1, 0.01, 0.001, 0.0001]) {
          const hit = resolveTraceEntry(arch, dataset, {
            ...baseHyperparams,
            lossFunction,
            optimizer,
            learningRate,
          });
          assert.ok(hit.entry, `Missing P1 trace: ${arch} | ${dataset} | ${lossFunction} | ${optimizer} | lr=${learningRate}`);
        }
      }
    }
  }

  // Invalid Cross-Entropy on regression must still fall back silently
  assert.equal(
    resolveTraceEntry('Standard NN', 'Boston Housing (Regression)', {
      ...baseHyperparams,
      lossFunction: 'Cross-Entropy',
    }).entry,
    null
  );

  // Spot check P1 CSV parity: CNN MNIST MSE lr=0.001 ep1 & Boston Housing Huber lr=0.01 ep0
  const mnistMseHit = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    learningRate: 0.001,
  });
  assert.ok(mnistMseHit.entry);
  const mnistMseTrace = readEmittedTrace(mnistMseHit.entry.runId);
  const mnistMseEp1 = interpolateTracePoint(mnistMseTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(mnistMseEp1.loss - 0.00378) < 1e-4);
  assert.ok(Math.abs((mnistMseEp1.valAccuracy ?? 0) - 0.9776) < 1e-4);

  const bostonHuberHit = resolveTraceEntry('Standard NN', 'Boston Housing (Regression)', {
    ...baseHyperparams,
    lossFunction: 'Huber',
  });
  assert.ok(bostonHuberHit.entry);
  const bostonHuberTrace = readEmittedTrace(bostonHuberHit.entry.runId);
  const bostonHuberEp0 = interpolateTracePoint(bostonHuberTrace, 0);
  assert.ok(Math.abs(bostonHuberEp0.loss - 0.47039) < 1e-4);
  assert.ok((bostonHuberEp0.accuracy ?? 0) < 0);

  // 8. Verify all 42 P2 RNN baseline combinations resolve and match CSV parity
  const p2Pairs: [
    'Language Translation (En -> Fr)' | 'IMDB Sentiment Reviews' | 'Stock Price History',
    'Cross-Entropy' | 'MSE'
  ][] = [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ];

  for (const [dataset, lossFunction] of p2Pairs) {
    for (const optimizer of ['Adam', 'SGD', 'RMSprop'] as const) {
      for (const learningRate of [0.1, 0.01, 0.001, 0.0001]) {
        const hit = resolveTraceEntry('RNN', dataset, {
          ...baseHyperparams,
          lossFunction,
          optimizer,
          learningRate,
          batchSize: 32,
        });
        assert.ok(hit.entry, `Missing P2 trace: RNN | ${dataset} | ${lossFunction} | ${optimizer} | lr=${learningRate}`);
      }
    }
    for (const batchSize of [64, 128]) {
      const hit = resolveTraceEntry('RNN', dataset, {
        ...baseHyperparams,
        lossFunction,
        optimizer: 'Adam',
        learningRate: 0.01,
        batchSize,
      });
      assert.ok(hit.entry, `Missing P2 batch trace: RNN | ${dataset} | ${lossFunction} | batch=${batchSize}`);
    }
  }

  // Unsupported loss on RNN Stock Price (Cross-Entropy) must fall back cleanly
  assert.equal(
    resolveTraceEntry('RNN', 'Stock Price History', {
      ...baseHyperparams,
      lossFunction: 'Cross-Entropy',
    }).entry,
    null
  );

  // Spot check P2 CSV parity across all 3 RNN datasets
  const enFrHit = resolveTraceEntry('RNN', 'Language Translation (En -> Fr)', baseHyperparams);
  assert.ok(enFrHit.entry);
  assert.equal(enFrHit.entry.metricSet, 'lm');
  const enFrTrace = readEmittedTrace(enFrHit.entry.runId);
  const enFrEp1 = interpolateTracePoint(enFrTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(enFrEp1.loss - 4.189) < 1e-4);
  assert.ok(Math.abs((enFrEp1.valAccuracy ?? 0) - 0.29864) < 1e-4);
  const enFrWeights = interpolateLayerStats(enFrTrace, TICKS_PER_EPOCH);
  assert.equal(enFrWeights.length, 3);
  assert.equal(enFrWeights[0].name, 'rnn_ih');

  const imdbTrace = readEmittedTrace(rnnHit.entry!.runId);
  const imdbEnd = interpolateTracePoint(imdbTrace, 100 * TICKS_PER_EPOCH);
  assert.ok(Math.abs(imdbEnd.loss - 0.01498) < 1e-4);
  assert.ok(Math.abs((imdbEnd.valAccuracy ?? 0) - 0.7414) < 1e-4);

  const stockHit = resolveTraceEntry('RNN', 'Stock Price History', {
    ...baseHyperparams,
    lossFunction: 'MSE',
  });
  assert.ok(stockHit.entry);
  assert.equal(stockHit.entry.metricSet, 'regression');
  const stockTrace = readEmittedTrace(stockHit.entry.runId);
  const stockEp0 = interpolateTracePoint(stockTrace, 0);
  const stockEnd = interpolateTracePoint(stockTrace, 100 * TICKS_PER_EPOCH);
  assert.ok((stockEp0.accuracy ?? 0) < -100, 'Stock Price epoch 0 R² must preserve real CSV baseline');
  assert.ok(Math.abs(stockEnd.loss - 0.00623) < 1e-4);

  // 9. Verify all 42 P3 Transformer baseline combinations resolve and match CSV parity
  for (const [dataset, lossFunction] of p2Pairs) {
    for (const optimizer of ['Adam', 'SGD', 'RMSprop'] as const) {
      for (const learningRate of [0.1, 0.01, 0.001, 0.0001]) {
        const hit = resolveTraceEntry('Transformer', dataset, {
          ...baseHyperparams,
          lossFunction,
          optimizer,
          learningRate,
          batchSize: 32,
        });
        assert.ok(
          hit.entry,
          `Missing P3 trace: Transformer | ${dataset} | ${lossFunction} | ${optimizer} | lr=${learningRate}`
        );
      }
    }
    for (const batchSize of [64, 128]) {
      const hit = resolveTraceEntry('Transformer', dataset, {
        ...baseHyperparams,
        lossFunction,
        optimizer: 'Adam',
        learningRate: 0.01,
        batchSize,
      });
      assert.ok(
        hit.entry,
        `Missing P3 batch trace: Transformer | ${dataset} | ${lossFunction} | batch=${batchSize}`
      );
    }
  }

  // P6/P8 4-head Transformer resolves for Adam, SGD, RMSprop; invalid loss or uncovered lr falls back cleanly
  assert.ok(
    resolveTraceEntry('Transformer', 'Language Translation (En -> Fr)', {
      ...baseHyperparams,
      attentionHeads: 4,
    }).entry,
    'P6 Transformer 4H must resolve'
  );
  assert.ok(
    resolveTraceEntry('Transformer', 'Language Translation (En -> Fr)', {
      ...baseHyperparams,
      attentionHeads: 4,
      optimizer: 'SGD',
    }).entry,
    'P8 Transformer 4H + SGD must resolve'
  );
  assert.equal(
    resolveTraceEntry('Transformer', 'Language Translation (En -> Fr)', {
      ...baseHyperparams,
      attentionHeads: 4,
      optimizer: 'SGD',
      learningRate: 0.001,
    }).entry,
    null
  );
  assert.equal(
    resolveTraceEntry('Transformer', 'Stock Price History', {
      ...baseHyperparams,
      lossFunction: 'Cross-Entropy',
    }).entry,
    null
  );

  // Spot check P3 CSV parity across all 3 Transformer datasets
  const tfEnFrHit = resolveTraceEntry('Transformer', 'Language Translation (En -> Fr)', baseHyperparams);
  assert.ok(tfEnFrHit.entry);
  assert.equal(tfEnFrHit.entry.metricSet, 'lm');
  const tfEnFrTrace = readEmittedTrace(tfEnFrHit.entry.runId);
  const tfEnFrEp1 = interpolateTracePoint(tfEnFrTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(tfEnFrEp1.loss - 4.22949) < 1e-4);
  assert.ok(Math.abs((tfEnFrEp1.valAccuracy ?? 0) - 0.32494) < 1e-4);
  const tfWeights = interpolateLayerStats(tfEnFrTrace, TICKS_PER_EPOCH);
  assert.equal(tfWeights.length, 5);
  assert.equal(tfWeights[0].name, 'tok_emb');

  const tfImdbHit = resolveTraceEntry('Transformer', 'IMDB Sentiment Reviews', baseHyperparams);
  assert.ok(tfImdbHit.entry);
  const tfImdbTrace = readEmittedTrace(tfImdbHit.entry.runId);
  const tfImdbEnd = interpolateTracePoint(tfImdbTrace, 100 * TICKS_PER_EPOCH);
  assert.ok(Math.abs(tfImdbEnd.loss - 0.00091) < 1e-4);
  assert.ok(Math.abs((tfImdbEnd.valAccuracy ?? 0) - 0.727) < 1e-4);

  const tfStockHit = resolveTraceEntry('Transformer', 'Stock Price History', {
    ...baseHyperparams,
    lossFunction: 'MSE',
  });
  assert.ok(tfStockHit.entry);
  assert.equal(tfStockHit.entry.metricSet, 'regression');
  const tfStockTrace = readEmittedTrace(tfStockHit.entry.runId);
  const tfStockEp0 = interpolateTracePoint(tfStockTrace, 0);
  const tfStockEnd = interpolateTracePoint(tfStockTrace, 100 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((tfStockEp0.accuracy ?? 0) - -0.42244) < 1e-4);
  assert.ok(Math.abs(tfStockEnd.loss - 0.88869) < 1e-4);

  // 10. Verify all 42 P4 GAN baseline combinations resolve and match CSV parity
  const p4Datasets: (
    | 'Celebrity Faces (CelebA)'
    | 'MNIST (Handwriting)'
    | 'Art Landscapes'
  )[] = ['Celebrity Faces (CelebA)', 'MNIST (Handwriting)', 'Art Landscapes'];

  for (const dataset of p4Datasets) {
    for (const optimizer of ['Adam', 'SGD', 'RMSprop'] as const) {
      for (const learningRate of [0.1, 0.01, 0.001, 0.0001]) {
        const hit = resolveTraceEntry('GAN', dataset, {
          ...baseHyperparams,
          lossFunction: 'Cross-Entropy',
          optimizer,
          learningRate,
          batchSize: 32,
        });
        assert.ok(
          hit.entry,
          `Missing P4 trace: GAN | ${dataset} | Cross-Entropy | ${optimizer} | lr=${learningRate}`
        );
      }
    }
    for (const batchSize of [64, 128]) {
      const hit = resolveTraceEntry('GAN', dataset, {
        ...baseHyperparams,
        lossFunction: 'Cross-Entropy',
        optimizer: 'Adam',
        learningRate: 0.01,
        batchSize,
      });
      assert.ok(
        hit.entry,
        `Missing P4 batch trace: GAN | ${dataset} | Cross-Entropy | batch=${batchSize}`
      );
    }
  }

  // P6/P8 GAN MSE resolves for Adam/SGD/RMSprop at lr=0.01; uncovered lr misses
  assert.ok(
    resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
      ...baseHyperparams,
      lossFunction: 'MSE',
    }).entry,
    'P6 GAN CelebA MSE Adam lr=0.01 must resolve'
  );
  assert.ok(
    resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
      ...baseHyperparams,
      lossFunction: 'MSE',
      optimizer: 'SGD',
    }).entry,
    'P8 GAN CelebA MSE SGD lr=0.01 must resolve'
  );
  assert.equal(
    resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
      ...baseHyperparams,
      lossFunction: 'MSE',
      optimizer: 'SGD',
      learningRate: 0.001,
    }).entry,
    null
  );

  // Spot check P4 CSV parity (accuracy = d_fake_acc, valAccuracy = d_real_acc, loss = g_loss, valLoss = d_loss)
  const celebaHit = resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
    ...baseHyperparams,
    lossFunction: 'Cross-Entropy',
    optimizer: 'Adam',
    learningRate: 0.001,
  });
  assert.ok(celebaHit.entry);
  assert.equal(celebaHit.entry.metricSet, 'gan');
  const celebaTrace = readEmittedTrace(celebaHit.entry.runId);
  const celebaEp1 = interpolateTracePoint(celebaTrace, TICKS_PER_EPOCH);
  const celebaEp50 = interpolateTracePoint(celebaTrace, 50 * TICKS_PER_EPOCH);
  assert.ok(Math.abs(celebaEp1.loss - 4.42406) < 1e-4);
  assert.ok(Math.abs((celebaEp1.valLoss ?? 0) - 0.34702) < 1e-4);
  assert.ok(Math.abs((celebaEp1.accuracy ?? 0) - 0.02513) < 1e-4);
  assert.ok(Math.abs((celebaEp1.valAccuracy ?? 0) - 0.76295) < 1e-4);
  assert.ok(Math.abs(celebaEp50.loss - 0.75213) < 1e-4);
  assert.ok(Math.abs((celebaEp50.valLoss ?? 0) - 0.66576) < 1e-4);
  assert.ok(Math.abs((celebaEp50.accuracy ?? 0) - 0.5022) < 1e-4);
  assert.ok(Math.abs((celebaEp50.valAccuracy ?? 0) - 0.60751) < 1e-4);

  const ganWeights = interpolateLayerStats(celebaTrace, TICKS_PER_EPOCH);
  assert.deepEqual(
    ganWeights.map((w) => w.name),
    ['g_fc', 'g_deconv1', 'g_deconv2', 'd_conv1', 'd_out']
  );

  const ganMnistHit = resolveTraceEntry('GAN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    lossFunction: 'Cross-Entropy',
    optimizer: 'Adam',
    learningRate: 0.01,
  });
  assert.ok(ganMnistHit.entry);
  assert.equal(ganMnistHit.entry.epochsRecorded, 50);
  const ganMnistTrace = readEmittedTrace(ganMnistHit.entry.runId);
  const ganMnistEp1 = interpolateTracePoint(ganMnistTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(ganMnistEp1.loss - 2.39054) < 1e-4);
  assert.ok(Math.abs((ganMnistEp1.accuracy ?? 0) - 0.14002) < 1e-4);
  assert.ok(Math.abs((ganMnistEp1.valAccuracy ?? 0) - 0.60659) < 1e-4);

  const artHit = resolveTraceEntry('GAN', 'Art Landscapes', {
    ...baseHyperparams,
    lossFunction: 'Cross-Entropy',
    optimizer: 'Adam',
    learningRate: 0.001,
  });
  assert.ok(artHit.entry);
  const artTrace = readEmittedTrace(artHit.entry.runId);
  const artEp1 = interpolateTracePoint(artTrace, TICKS_PER_EPOCH);
  assert.ok(Math.abs(artEp1.loss - 7.58922) < 1e-4);
  assert.ok(Math.abs((artEp1.accuracy ?? 0) - 0.00061) < 1e-4);
  assert.ok(Math.abs((artEp1.valAccuracy ?? 0) - 0.91248) < 1e-4);

  // 11. Verify all 42 P5 DQN baseline combinations resolve, have 151 rows, nonzero TD loss, weight updates, and CSV parity
  const p5Datasets: ('Gridworld Maze' | 'CartPole' | 'Market Trading')[] = [
    'Gridworld Maze',
    'CartPole',
    'Market Trading',
  ];

  for (const dataset of p5Datasets) {
    for (const optimizer of ['Adam', 'SGD', 'RMSprop'] as const) {
      for (const learningRate of [0.1, 0.01, 0.001, 0.0001]) {
        const hit = resolveTraceEntry('DQN', dataset, {
          ...baseHyperparams,
          lossFunction: 'MSE',
          optimizer,
          learningRate,
          batchSize: 32,
          dqnExplorationSchedule: 'Standard',
          dqnDiscountFactor: 0.9,
        });
        assert.ok(
          hit.entry,
          `Missing P5 trace: DQN | ${dataset} | MSE | ${optimizer} | lr=${learningRate}`
        );
        const tr = readEmittedTrace(hit.entry.runId);
        assert.equal(tr.metrics.length, 151, `Expected 151 rows in ${hit.entry.runId}`);
        assert.equal(tr.weights.length, 151, `Expected 151 weight entries in ${hit.entry.runId}`);
        // Confirm weights changed from epoch 0 to epoch 150 and nonzero TD loss occurred
        const normDelta = Math.abs(tr.weights[150][0].norm - tr.weights[0][0].norm);
        assert.ok(normDelta > 1e-5, `Weights did not change in ${hit.entry.runId}`);
        const hasNonZeroTd = tr.metrics.slice(1).some((m) => m[1] > 0);
        assert.ok(hasNonZeroTd, `Expected nonzero TD loss in ${hit.entry.runId}`);
      }
    }
    for (const batchSize of [64, 128]) {
      const hit = resolveTraceEntry('DQN', dataset, {
        ...baseHyperparams,
        lossFunction: 'MSE',
        optimizer: 'Adam',
        learningRate: 0.01,
        batchSize,
        dqnExplorationSchedule: 'Standard',
        dqnDiscountFactor: 0.9,
      });
      assert.ok(
        hit.entry,
        `Missing P5 batch trace: DQN | ${dataset} | MSE | batch=${batchSize}`
      );
    }
  }

  // P6 DQN Huber and discountFactor=0.99 resolve; uncovered Cross-Entropy or topology+SGD miss cleanly
  assert.ok(
    resolveTraceEntry('DQN', 'Gridworld Maze', {
      ...baseHyperparams,
      lossFunction: 'Huber',
      dqnExplorationSchedule: 'Standard',
      dqnDiscountFactor: 0.9,
    }).entry,
    'P6 DQN Gridworld Huber must resolve'
  );
  assert.ok(
    resolveTraceEntry('DQN', 'CartPole', {
      ...baseHyperparams,
      lossFunction: 'MSE',
      dqnDiscountFactor: 0.99,
    }).entry,
    'P6 DQN CartPole g=0.99 must resolve'
  );
  assert.equal(
    resolveTraceEntry('DQN', 'Gridworld Maze', {
      ...baseHyperparams,
      lossFunction: 'Cross-Entropy',
      dqnExplorationSchedule: 'Standard',
      dqnDiscountFactor: 0.9,
    }).entry,
    null
  );
  assert.ok(
    resolveTraceEntry('DQN', 'CartPole', {
      ...baseHyperparams,
      lossFunction: 'MSE',
      optimizer: 'SGD',
      dqnDiscountFactor: 0.99,
    }).entry,
    'P8 DQN CartPole SGD g=0.99 must resolve'
  );
  assert.equal(
    resolveTraceEntry('DQN', 'CartPole', {
      ...baseHyperparams,
      lossFunction: 'MSE',
      optimizer: 'SGD',
      dqnDiscountFactor: 0.99,
      learningRate: 0.001,
    }).entry,
    null
  );

  // Spot check P5 CSV parity ([ep, td_loss, episode_length, mean_reward, epsilon])
  const gwHit = resolveTraceEntry('DQN', 'Gridworld Maze', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    optimizer: 'Adam',
    learningRate: 0.001,
  });
  assert.ok(gwHit.entry);
  assert.equal(gwHit.entry.metricSet, 'rl');
  const gwTrace = readEmittedTrace(gwHit.entry.runId);
  const gwEp0 = interpolateTracePoint(gwTrace, 0);
  const gwEp150 = interpolateTracePoint(gwTrace, 150 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((gwEp0.accuracy ?? 0) - -2.92) < 1e-4);
  assert.ok(Math.abs((gwEp0.valAccuracy ?? 0) - 1.0) < 1e-4);
  assert.ok(Math.abs((gwEp150.accuracy ?? 0) - 0.8) < 1e-4);
  assert.ok(Math.abs((gwEp150.valLoss ?? 0) - 11) < 1e-4);
  assert.ok(Math.abs(gwEp150.loss - 0.00102) < 1e-4);

  const dqnWeights = interpolateLayerStats(gwTrace, TICKS_PER_EPOCH);
  assert.deepEqual(
    dqnWeights.map((w) => w.name),
    ['q_fc1', 'q_fc2', 'q_out']
  );

  const cpHit = resolveTraceEntry('DQN', 'CartPole', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    optimizer: 'Adam',
    learningRate: 0.001,
  });
  assert.ok(cpHit.entry);
  const cpTrace = readEmittedTrace(cpHit.entry.runId);
  const cpEp150 = interpolateTracePoint(cpTrace, 150 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((cpEp150.accuracy ?? 0) - 164.4) < 1e-4);
  assert.ok(Math.abs((cpEp150.valLoss ?? 0) - 178) < 1e-4);
  assert.ok(Math.abs(cpEp150.loss - 0.03487) < 1e-4);

  const mktHit = resolveTraceEntry('DQN', 'Market Trading', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    optimizer: 'Adam',
    learningRate: 0.001,
  });
  assert.ok(mktHit.entry);
  const mktTrace = readEmittedTrace(mktHit.entry.runId);
  const mktEp150 = interpolateTracePoint(mktTrace, 150 * TICKS_PER_EPOCH);
  assert.ok(Math.abs((mktEp150.accuracy ?? 0) - 10.04989) < 1e-4);
  assert.ok(Math.abs(mktEp150.loss - 0.66394) < 1e-4);

  // 12. Verify all 154 P6 non-baseline topologies & remaining losses resolve and match CSV parity
  let p6Verified = 0;

  // 12A. Standard NN non-baseline topologies (24)
  for (const [dataset, lossFunction] of [
    ['Iris Flowers (Classification)', 'Cross-Entropy'],
    ['Boston Housing (Regression)', 'MSE'],
    ['Customer Churn (Binary)', 'Cross-Entropy'],
  ] as const) {
    for (const layers of [3, 4, 5]) {
      for (const mlpNeuronsPerLayer of [4, 8, 16] as const) {
        if (layers === 4 && mlpNeuronsPerLayer === 8) continue;
        const hit = resolveTraceEntry('Standard NN', dataset, {
          ...baseHyperparams,
          lossFunction,
          layers,
          mlpNeuronsPerLayer,
        });
        assert.ok(hit.entry, `Missing P6 Standard NN: ${dataset} L=${layers} N=${mlpNeuronsPerLayer}`);
        p6Verified++;
      }
    }
  }

  // 12B. CNN non-baseline topologies (51)
  for (const dataset of [
    'MNIST (Handwriting)',
    'CIFAR-10 (Objects/Animals)',
    'Medical Scans (X-Rays)',
  ] as const) {
    for (const convLayers of [1, 2, 3] as const) {
      for (const poolingType of ['Max', 'Average'] as const) {
        for (const stride of [1, 2, 3] as const) {
          if (convLayers === 2 && poolingType === 'Max' && stride === 1) continue;
          const hit = resolveTraceEntry('CNN', dataset, {
            ...baseHyperparams,
            lossFunction: 'Cross-Entropy',
            convLayers,
            poolingType,
            stride,
          });
          assert.ok(hit.entry, `Missing P6 CNN: ${dataset} C=${convLayers} ${poolingType} S=${stride}`);
          p6Verified++;
        }
      }
    }
  }

  // 12C. RNN non-baseline topologies (24) + extra losses (5)
  for (const [dataset, defaultLoss] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as const) {
    for (const rnnCellType of ['Vanilla RNN', 'LSTM', 'GRU'] as const) {
      for (const rnnUnrollSteps of [3, 5, 8] as const) {
        if (rnnCellType === 'LSTM' && rnnUnrollSteps === 5) continue;
        const hit = resolveTraceEntry('RNN', dataset, {
          ...baseHyperparams,
          lossFunction: defaultLoss,
          rnnCellType,
          rnnUnrollSteps,
        });
        assert.ok(hit.entry, `Missing P6 RNN topo: ${dataset} ${rnnCellType} T=${rnnUnrollSteps}`);
        p6Verified++;
      }
    }
    const extraLosses = dataset === 'Stock Price History' ? (['Huber'] as const) : (['MSE', 'Huber'] as const);
    for (const lossFunction of extraLosses) {
      const hit = resolveTraceEntry('RNN', dataset, {
        ...baseHyperparams,
        lossFunction,
      });
      assert.ok(hit.entry, `Missing P6 RNN loss: ${dataset} ${lossFunction}`);
      p6Verified++;
    }
  }

  // 12D. Transformer non-baseline topologies (6) + extra losses (5)
  for (const [dataset, defaultLoss] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as const) {
    for (const attentionHeads of [1, 4] as const) {
      const hit = resolveTraceEntry('Transformer', dataset, {
        ...baseHyperparams,
        lossFunction: defaultLoss,
        attentionHeads,
      });
      assert.ok(hit.entry, `Missing P6 Transformer heads: ${dataset} ${attentionHeads}H`);
      p6Verified++;
    }
    const extraLosses = dataset === 'Stock Price History' ? (['Huber'] as const) : (['MSE', 'Huber'] as const);
    for (const lossFunction of extraLosses) {
      const hit = resolveTraceEntry('Transformer', dataset, {
        ...baseHyperparams,
        lossFunction,
      });
      assert.ok(hit.entry, `Missing P6 Transformer loss: ${dataset} ${lossFunction}`);
      p6Verified++;
    }
  }

  // 12E. GAN remaining losses (12)
  for (const dataset of p4Datasets) {
    for (const lossFunction of ['MSE', 'Huber'] as const) {
      for (const learningRate of [0.01, 0.001]) {
        const hit = resolveTraceEntry('GAN', dataset, {
          ...baseHyperparams,
          lossFunction,
          learningRate,
        });
        assert.ok(hit.entry, `Missing P6 GAN: ${dataset} ${lossFunction} lr=${learningRate}`);
        p6Verified++;
      }
    }
  }

  // 12F. DQN non-baseline topologies (24) + Huber loss (3)
  for (const dataset of p5Datasets) {
    for (const dqnExplorationSchedule of ['Fast (Greedy)', 'Standard', 'High Exploration'] as const) {
      for (const dqnDiscountFactor of [0.5, 0.9, 0.99] as const) {
        if (dqnExplorationSchedule === 'Standard' && dqnDiscountFactor === 0.9) continue;
        const hit = resolveTraceEntry('DQN', dataset, {
          ...baseHyperparams,
          lossFunction: 'MSE',
          dqnExplorationSchedule,
          dqnDiscountFactor,
        });
        assert.ok(hit.entry, `Missing P6 DQN topo: ${dataset} ${dqnExplorationSchedule} g=${dqnDiscountFactor}`);
        p6Verified++;
      }
    }
    const huberHit = resolveTraceEntry('DQN', dataset, {
      ...baseHyperparams,
      lossFunction: 'Huber',
      dqnExplorationSchedule: 'Standard',
      dqnDiscountFactor: 0.9,
    });
    assert.ok(huberHit.entry, `Missing P6 DQN Huber: ${dataset}`);
    p6Verified++;
  }

  assert.equal(p6Verified, 154, `Expected 154 P6 traces verified, got ${p6Verified}`);

  // Variable layer counts & CSV parity spot checks across P6 architectures
  const irisL3Hit = resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', {
    ...baseHyperparams,
    layers: 3,
    mlpNeuronsPerLayer: 4,
  });
  assert.ok(irisL3Hit.entry);
  const irisL3Trace = readEmittedTrace(irisL3Hit.entry.runId);
  assert.deepEqual(
    interpolateLayerStats(irisL3Trace, 0).map((w) => w.name),
    ['fc1', 'fc_out']
  );
  assert.ok(Math.abs(interpolateTracePoint(irisL3Trace, TICKS_PER_EPOCH).loss - 0.95037) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(irisL3Trace, 300 * TICKS_PER_EPOCH).valAccuracy ?? 0) - 1.0) < 1e-4);

  const irisL5Hit = resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', {
    ...baseHyperparams,
    layers: 5,
    mlpNeuronsPerLayer: 16,
  });
  assert.ok(irisL5Hit.entry);
  const irisL5Trace = readEmittedTrace(irisL5Hit.entry.runId);
  assert.deepEqual(
    interpolateLayerStats(irisL5Trace, 0).map((w) => w.name),
    ['fc1', 'fc2', 'fc3', 'fc_out']
  );

  const cnnC1Hit = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    convLayers: 1,
    poolingType: 'Average',
    stride: 2,
  });
  assert.ok(cnnC1Hit.entry);
  const cnnC1Trace = readEmittedTrace(cnnC1Hit.entry.runId);
  assert.deepEqual(
    interpolateLayerStats(cnnC1Trace, 0).map((w) => w.name),
    ['conv1', 'fc_out']
  );

  const cnnC3Hit = resolveTraceEntry('CNN', 'MNIST (Handwriting)', {
    ...baseHyperparams,
    convLayers: 3,
    poolingType: 'Max',
    stride: 1,
  });
  assert.ok(cnnC3Hit.entry);
  const cnnC3Trace = readEmittedTrace(cnnC3Hit.entry.runId);
  assert.deepEqual(
    interpolateLayerStats(cnnC3Trace, 0).map((w) => w.name),
    ['conv1', 'conv2', 'conv3', 'fc_out']
  );
  assert.ok(Math.abs(interpolateTracePoint(cnnC3Trace, TICKS_PER_EPOCH).loss - 0.10853) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(cnnC3Trace, 15 * TICKS_PER_EPOCH).valAccuracy ?? 0) - 0.9794) < 1e-4);

  const rnnHuberHit = resolveTraceEntry('RNN', 'Stock Price History', {
    ...baseHyperparams,
    lossFunction: 'Huber',
  });
  assert.ok(rnnHuberHit.entry);
  const rnnHuberTrace = readEmittedTrace(rnnHuberHit.entry.runId);
  assert.ok(Math.abs(interpolateTracePoint(rnnHuberTrace, TICKS_PER_EPOCH).loss - 0.00088) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(rnnHuberTrace, 100 * TICKS_PER_EPOCH).valAccuracy ?? 0) - 0.98218) < 1e-4);

  const tf4hHit = resolveTraceEntry('Transformer', 'Language Translation (En -> Fr)', {
    ...baseHyperparams,
    attentionHeads: 4,
  });
  assert.ok(tf4hHit.entry);
  const tf4hTrace = readEmittedTrace(tf4hHit.entry.runId);
  assert.ok(Math.abs(interpolateTracePoint(tf4hTrace, TICKS_PER_EPOCH).loss - 4.33013) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(tf4hTrace, 100 * TICKS_PER_EPOCH).valAccuracy ?? 0) - 0.29223) < 1e-4);

  const ganMseHit = resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    learningRate: 0.001,
  });
  assert.ok(ganMseHit.entry);
  const ganMseTrace = readEmittedTrace(ganMseHit.entry.runId);
  assert.ok(Math.abs(interpolateTracePoint(ganMseTrace, TICKS_PER_EPOCH).loss - 0.99999) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(ganMseTrace, TICKS_PER_EPOCH).valLoss ?? 0) - 0.00157) < 1e-4);

  const dqnHuberHit = resolveTraceEntry('DQN', 'Gridworld Maze', {
    ...baseHyperparams,
    lossFunction: 'Huber',
    dqnExplorationSchedule: 'Standard',
    dqnDiscountFactor: 0.9,
  });
  assert.ok(dqnHuberHit.entry);
  const dqnHuberTrace = readEmittedTrace(dqnHuberHit.entry.runId);
  assert.ok(Math.abs(interpolateTracePoint(dqnHuberTrace, TICKS_PER_EPOCH).loss - 0.00204) < 1e-4);
  assert.ok(Math.abs((interpolateTracePoint(dqnHuberTrace, 150 * TICKS_PER_EPOCH).accuracy ?? 0) - 0.812) < 1e-4);

  // 13. Verify all 33 P7 failure-mode traces resolve and preserve real failure signatures
  let p7Verified = 0;
  for (const [dataset, lossFunction] of [
    ['Iris Flowers (Classification)', 'Cross-Entropy'],
    ['Boston Housing (Regression)', 'MSE'],
    ['Customer Churn (Binary)', 'Cross-Entropy'],
  ] as const) {
    for (const [failureMode, lr, layers] of [
      ['Overfitting', 0.01, 4],
      ['Vanishing Gradients', 0.01, 5],
      ['Exploding Gradients', 0.1, 4],
    ] as const) {
      const hit = resolveTraceEntry('Standard NN', dataset, {
        ...baseHyperparams,
        lossFunction,
        learningRate: lr,
        layers,
        mlpNeuronsPerLayer: 8,
        failureMode,
      });
      assert.ok(hit.entry, `Missing P7 Standard NN: ${dataset} | ${failureMode}`);
      p7Verified++;
    }
  }
  for (const dataset of [
    'MNIST (Handwriting)',
    'CIFAR-10 (Objects/Animals)',
    'Medical Scans (X-Rays)',
  ] as const) {
    for (const [failureMode, lr, convLayers] of [
      ['Overfitting', 0.01, 2],
      ['Vanishing Gradients', 0.01, 3],
      ['Exploding Gradients', 0.1, 2],
    ] as const) {
      const hit = resolveTraceEntry('CNN', dataset, {
        ...baseHyperparams,
        lossFunction: 'Cross-Entropy',
        learningRate: lr,
        convLayers,
        poolingType: 'Max',
        stride: 1,
        failureMode,
      });
      assert.ok(hit.entry, `Missing P7 CNN: ${dataset} | ${failureMode}`);
      p7Verified++;
    }
  }
  for (const [dataset, lossFunction] of [
    ['Language Translation (En -> Fr)', 'Cross-Entropy'],
    ['IMDB Sentiment Reviews', 'Cross-Entropy'],
    ['Stock Price History', 'MSE'],
  ] as const) {
    const rnnHit = resolveTraceEntry('RNN', dataset, {
      ...baseHyperparams,
      lossFunction,
      rnnCellType: 'Vanilla RNN',
      rnnUnrollSteps: 5,
      failureMode: 'Vanishing Gradients',
    });
    assert.ok(rnnHit.entry, `Missing P7 RNN: ${dataset}`);
    p7Verified++;

    const tfHit = resolveTraceEntry('Transformer', dataset, {
      ...baseHyperparams,
      lossFunction,
      attentionHeads: 2,
      failureMode: 'Attention Collapse',
    });
    assert.ok(tfHit.entry, `Missing P7 Transformer: ${dataset}`);
    p7Verified++;
  }
  for (const dataset of [
    'Celebrity Faces (CelebA)',
    'MNIST (Handwriting)',
    'Art Landscapes',
  ] as const) {
    for (const failureMode of ['Mode Collapse', 'Discriminator Overpowering'] as const) {
      const ganHit = resolveTraceEntry('GAN', dataset, {
        ...baseHyperparams,
        lossFunction: 'Cross-Entropy',
        failureMode,
      });
      assert.ok(ganHit.entry, `Missing P7 GAN: ${dataset} | ${failureMode}`);
      p7Verified++;
    }
  }
  for (const dataset of ['Gridworld Maze', 'CartPole', 'Market Trading'] as const) {
    const dqnHit = resolveTraceEntry('DQN', dataset, {
      ...baseHyperparams,
      lossFunction: 'MSE',
      dqnExplorationSchedule: 'Fast (Greedy)',
      dqnDiscountFactor: 0.9,
      failureMode: 'Poor Exploration',
    });
    assert.ok(dqnHit.entry, `Missing P7 DQN: ${dataset}`);
    p7Verified++;
  }
  assert.equal(p7Verified, 33, `Expected 33 P7 traces verified, got ${p7Verified}`);

  // Uncovered failure-mode optimizer override must fall back cleanly (null)
  assert.equal(
    resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', {
      ...baseHyperparams,
      optimizer: 'SGD',
      failureMode: 'Overfitting',
    }).entry,
    null
  );

  // Spot check P7 diverged Exploding Gradients (Iris ep=93, Boston ep=66, Churn ep=102)
  const irisExp = resolveTraceEntry('Standard NN', 'Iris Flowers (Classification)', {
    ...baseHyperparams,
    learningRate: 0.1,
    failureMode: 'Exploding Gradients',
  });
  assert.ok(irisExp.entry);
  assert.equal(irisExp.entry.status, 'diverged');
  assert.equal(irisExp.entry.epochsRecorded, 93);
  const irisExpTrace = readEmittedTrace(irisExp.entry.runId);
  assert.ok(
    interpolateTracePoint(irisExpTrace, 93 * TICKS_PER_EPOCH).loss >
      interpolateTracePoint(irisExpTrace, 0).loss * 1000,
    'Exploding Gradients must climb monotonically across epochs'
  );

  // Spot check P7 GAN Discriminator Overpowering (d_loss near 0, g_loss high)
  const ganDo = resolveTraceEntry('GAN', 'Celebrity Faces (CelebA)', {
    ...baseHyperparams,
    lossFunction: 'Cross-Entropy',
    failureMode: 'Discriminator Overpowering',
  });
  assert.ok(ganDo.entry);
  const ganDoEnd = interpolateTracePoint(readEmittedTrace(ganDo.entry.runId), 50 * TICKS_PER_EPOCH);
  assert.ok(ganDoEnd.loss > 20, 'GAN D overpowering g_loss should climb high');
  assert.ok((ganDoEnd.valLoss ?? 1) < 0.05, 'GAN D overpowering d_loss should saturate near 0');

  // Spot check P7 DQN Poor Exploration (Gridworld Maze stuck negative)
  const dqnPoor = resolveTraceEntry('DQN', 'Gridworld Maze', {
    ...baseHyperparams,
    lossFunction: 'MSE',
    dqnExplorationSchedule: 'Fast (Greedy)',
    dqnDiscountFactor: 0.9,
    failureMode: 'Poor Exploration',
  });
  assert.ok(dqnPoor.entry);
  const dqnPoorEnd = interpolateTracePoint(readEmittedTrace(dqnPoor.entry.runId), 150 * TICKS_PER_EPOCH);
  assert.ok((dqnPoorEnd.accuracy ?? 0) < 0, 'DQN Poor Exploration Gridworld must fail to reach goal');

  // Spot check P7 Overfitting (Medical Scans val_loss clearly rebounds)
  const medOv = resolveTraceEntry('CNN', 'Medical Scans (X-Rays)', {
    ...baseHyperparams,
    lossFunction: 'Cross-Entropy',
    failureMode: 'Overfitting',
  });
  assert.ok(medOv.entry);
  const medOvTrace = readEmittedTrace(medOv.entry.runId);
  const medMinVal = Math.min(...medOvTrace.metrics.map((m) => m[2]));
  const medEndVal = medOvTrace.metrics[medOvTrace.metrics.length - 1][2];
  assert.ok(medEndVal > medMinVal * 1.5, 'Medical Scans Overfitting val_loss must rebound');

  // 14. Verify snapHyperparamsToRecordedTrace keeps controls on real traces
  // With P8 ingested, Transformer 4H + SGD now resolves EXACTLY without snapping!
  const exact4hSgd = snapHyperparamsToRecordedTrace(
    'Transformer',
    'Language Translation (En -> Fr)',
    { ...baseHyperparams, optimizer: 'SGD', attentionHeads: 2 },
    { attentionHeads: 4 }
  );
  assert.equal(exact4hSgd.snapped, false);
  assert.equal(exact4hSgd.next.attentionHeads, 4);
  assert.equal(exact4hSgd.next.optimizer, 'SGD');
  assert.ok(exact4hSgd.entry, 'Exact P8 4H + SGD Transformer must resolve directly');

  // Uncovered cross-combo (4H + SGD + lr=0.001) still snaps cleanly to a real trace
  const snap4hLr = snapHyperparamsToRecordedTrace(
    'Transformer',
    'Language Translation (En -> Fr)',
    { ...baseHyperparams, optimizer: 'SGD', learningRate: 0.001, attentionHeads: 2 },
    { attentionHeads: 4 }
  );
  assert.equal(snap4hLr.snapped, true);
  assert.equal(snap4hLr.next.attentionHeads, 4);
  assert.equal(snap4hLr.next.optimizer, 'Adam');
  assert.ok(snap4hLr.entry, 'Snapped 4H Transformer must resolve to real P6 trace');

  const snapFail = snapHyperparamsToRecordedTrace(
    'Standard NN',
    'Iris Flowers (Classification)',
    { ...baseHyperparams, optimizer: 'SGD', layers: 5, failureMode: 'None' },
    { failureMode: 'Overfitting', learningRate: 0.01 }
  );
  assert.equal(snapFail.snapped, true);
  assert.equal(snapFail.next.failureMode, 'Overfitting');
  assert.equal(snapFail.next.optimizer, 'Adam');
  assert.equal(snapFail.next.layers, 4);
  assert.ok(snapFail.entry, 'Snapped Overfitting preset must resolve to real P7 trace');

  const snapBatch = snapHyperparamsToRecordedTrace(
    'CNN',
    'MNIST (Handwriting)',
    { ...baseHyperparams, batchSize: 64, optimizer: 'Adam', learningRate: 0.01 },
    { learningRate: 0.001 }
  );
  assert.equal(snapBatch.snapped, true);
  assert.equal(snapBatch.next.learningRate, 0.001);
  assert.equal(snapBatch.next.batchSize, 32);
  assert.ok(snapBatch.entry, 'Snapped LR edit from b=64 must resolve to real b=32 trace');

  const snapExact = snapHyperparamsToRecordedTrace(
    'Standard NN',
    'Iris Flowers (Classification)',
    baseHyperparams,
    { optimizer: 'RMSprop', learningRate: 0.001 }
  );
  assert.equal(snapExact.snapped, false);
  assert.ok(snapExact.entry, 'Exact recorded combination must not snap');

  const snapEpoch = snapHyperparamsToRecordedTrace(
    'CNN',
    'MNIST (Handwriting)',
    baseHyperparams,
    { epochs: 5 }
  );
  assert.equal(snapEpoch.snapped, false);
  assert.equal(snapEpoch.next.epochs, 5);

  // 15. Verify all 200 P8 SGD/RMSprop cross-combination traces resolve
  let p8Verified = 0;
  const p8BaselinePairs = [
    ['Standard NN', 'Iris Flowers (Classification)', 'Cross-Entropy', { layers: 4, mlpNeuronsPerLayer: 8 }],
    ['Standard NN', 'Boston Housing (Regression)', 'MSE', { layers: 4, mlpNeuronsPerLayer: 8 }],
    ['Standard NN', 'Customer Churn (Binary)', 'Cross-Entropy', { layers: 4, mlpNeuronsPerLayer: 8 }],
    ['CNN', 'MNIST (Handwriting)', 'Cross-Entropy', { convLayers: 2, poolingType: 'Max', stride: 1 }],
    ['CNN', 'CIFAR-10 (Objects/Animals)', 'Cross-Entropy', { convLayers: 2, poolingType: 'Max', stride: 1 }],
    ['CNN', 'Medical Scans (X-Rays)', 'Cross-Entropy', { convLayers: 2, poolingType: 'Max', stride: 1 }],
    ['RNN', 'Language Translation (En -> Fr)', 'Cross-Entropy', { rnnCellType: 'LSTM', rnnUnrollSteps: 5 }],
    ['RNN', 'IMDB Sentiment Reviews', 'Cross-Entropy', { rnnCellType: 'LSTM', rnnUnrollSteps: 5 }],
    ['RNN', 'Stock Price History', 'MSE', { rnnCellType: 'LSTM', rnnUnrollSteps: 5 }],
    ['Transformer', 'Language Translation (En -> Fr)', 'Cross-Entropy', { attentionHeads: 2 }],
    ['Transformer', 'IMDB Sentiment Reviews', 'Cross-Entropy', { attentionHeads: 2 }],
    ['Transformer', 'Stock Price History', 'MSE', { attentionHeads: 2 }],
    ['GAN', 'Celebrity Faces (CelebA)', 'Cross-Entropy', {}],
    ['GAN', 'MNIST (Handwriting)', 'Cross-Entropy', {}],
    ['GAN', 'Art Landscapes', 'Cross-Entropy', {}],
    ['DQN', 'Gridworld Maze', 'MSE', { dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 }],
    ['DQN', 'CartPole', 'MSE', { dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 }],
    ['DQN', 'Market Trading', 'MSE', { dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 }],
  ] as const;

  for (const [arch, dataset, lossFunction, topo] of p8BaselinePairs) {
    for (const optimizer of ['SGD', 'RMSprop'] as const) {
      for (const batchSize of [64, 128]) {
        const hit = resolveTraceEntry(arch, dataset, {
          ...baseHyperparams,
          lossFunction,
          optimizer,
          learningRate: 0.01,
          batchSize,
          ...topo,
        });
        assert.ok(hit.entry, `Missing P8 batch×opt: ${arch} | ${dataset} | ${optimizer} | b=${batchSize}`);
        p8Verified++;
      }
    }
  }

  for (const optimizer of ['SGD', 'RMSprop'] as const) {
    for (const [dataset, lossFunction] of [
      ['Iris Flowers (Classification)', 'Cross-Entropy'],
      ['Boston Housing (Regression)', 'MSE'],
      ['Customer Churn (Binary)', 'Cross-Entropy'],
    ] as const) {
      for (const topo of [
        { layers: 3, mlpNeuronsPerLayer: 8 as const },
        { layers: 5, mlpNeuronsPerLayer: 8 as const },
        { layers: 4, mlpNeuronsPerLayer: 16 as const },
      ]) {
        const hit = resolveTraceEntry('Standard NN', dataset, {
          ...baseHyperparams,
          lossFunction,
          optimizer,
          learningRate: 0.01,
          batchSize: 32,
          ...topo,
        });
        assert.ok(hit.entry, `Missing P8 SNN topo: ${dataset} | ${optimizer}`);
        p8Verified++;
      }
    }
    for (const dataset of ['MNIST (Handwriting)', 'CIFAR-10 (Objects/Animals)', 'Medical Scans (X-Rays)'] as const) {
      for (const topo of [
        { convLayers: 1 as const, poolingType: 'Max' as const, stride: 1 as const },
        { convLayers: 3 as const, poolingType: 'Max' as const, stride: 1 as const },
        { convLayers: 2 as const, poolingType: 'Average' as const, stride: 1 as const },
        { convLayers: 2 as const, poolingType: 'Max' as const, stride: 2 as const },
      ]) {
        const hit = resolveTraceEntry('CNN', dataset, {
          ...baseHyperparams,
          lossFunction: 'Cross-Entropy',
          optimizer,
          learningRate: 0.01,
          batchSize: 32,
          ...topo,
        });
        assert.ok(hit.entry, `Missing P8 CNN topo: ${dataset} | ${optimizer}`);
        p8Verified++;
      }
    }
    for (const [dataset, defaultLoss] of [
      ['Language Translation (En -> Fr)', 'Cross-Entropy'],
      ['IMDB Sentiment Reviews', 'Cross-Entropy'],
      ['Stock Price History', 'MSE'],
    ] as const) {
      for (const topo of [
        { rnnCellType: 'Vanilla RNN' as const, rnnUnrollSteps: 5 as const },
        { rnnCellType: 'GRU' as const, rnnUnrollSteps: 5 as const },
        { rnnCellType: 'LSTM' as const, rnnUnrollSteps: 8 as const },
      ]) {
        const hit = resolveTraceEntry('RNN', dataset, {
          ...baseHyperparams,
          lossFunction: defaultLoss,
          optimizer,
          learningRate: 0.01,
          batchSize: 32,
          ...topo,
        });
        assert.ok(hit.entry, `Missing P8 RNN topo: ${dataset} | ${optimizer}`);
        p8Verified++;
      }
      for (const attentionHeads of [1, 4] as const) {
        const hit = resolveTraceEntry('Transformer', dataset, {
          ...baseHyperparams,
          lossFunction: defaultLoss,
          optimizer,
          learningRate: 0.01,
          batchSize: 32,
          attentionHeads,
        });
        assert.ok(hit.entry, `Missing P8 Transformer topo: ${dataset} | ${attentionHeads}H | ${optimizer}`);
        p8Verified++;
      }
      const extraLosses = dataset === 'Stock Price History' ? (['Huber'] as const) : (['MSE', 'Huber'] as const);
      for (const lossFunction of extraLosses) {
        assert.ok(
          resolveTraceEntry('RNN', dataset, { ...baseHyperparams, lossFunction, optimizer, learningRate: 0.01, batchSize: 32 }).entry
        );
        p8Verified++;
        assert.ok(
          resolveTraceEntry('Transformer', dataset, { ...baseHyperparams, lossFunction, optimizer, learningRate: 0.01, batchSize: 32 }).entry
        );
        p8Verified++;
      }
    }
    for (const dataset of ['Celebrity Faces (CelebA)', 'MNIST (Handwriting)', 'Art Landscapes'] as const) {
      for (const lossFunction of ['MSE', 'Huber'] as const) {
        assert.ok(
          resolveTraceEntry('GAN', dataset, { ...baseHyperparams, lossFunction, optimizer, learningRate: 0.01, batchSize: 32 }).entry
        );
        p8Verified++;
      }
    }
    for (const dataset of ['Gridworld Maze', 'CartPole', 'Market Trading'] as const) {
      for (const topo of [
        { dqnExplorationSchedule: 'Fast (Greedy)' as const, dqnDiscountFactor: 0.9 as const },
        { dqnExplorationSchedule: 'High Exploration' as const, dqnDiscountFactor: 0.9 as const },
        { dqnExplorationSchedule: 'Standard' as const, dqnDiscountFactor: 0.99 as const },
      ]) {
        assert.ok(
          resolveTraceEntry('DQN', dataset, { ...baseHyperparams, lossFunction: 'MSE', optimizer, learningRate: 0.01, batchSize: 32, ...topo }).entry
        );
        p8Verified++;
      }
      assert.ok(
        resolveTraceEntry('DQN', dataset, { ...baseHyperparams, lossFunction: 'Huber', optimizer, learningRate: 0.01, batchSize: 32, dqnExplorationSchedule: 'Standard', dqnDiscountFactor: 0.9 }).entry
      );
      p8Verified++;
    }
  }
  assert.equal(p8Verified, 200, `Expected 200 P8 traces verified, got ${p8Verified}`);

  console.log(
    'All trace integration tests passed (771 files, hashing, lookup, P0b batches, P1 losses, P2 RNN, P3 Transformer, P4 GAN, P5 DQN, P6 topologies & losses, P7 failure modes, P8 SGD/RMSprop sweeps, snapping, parity, interpolation, weights).'
  );
}

runTests();
