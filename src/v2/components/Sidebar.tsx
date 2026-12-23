import React, { useState, useRef, useEffect } from 'react';
import {
  Architecture,
  Mode,
  UseCase,
  LossFunction,
  Optimizer,
  Hyperparameters,
  DataSource,
} from '../types';
import {
  Activity,
  Database,
  BrainCircuit,
  UploadCloud,
  FileJson,
  X,
  Sliders,
  Eye,
  Gauge,
  ChevronDown,
  PanelLeftClose,
  Play,
} from 'lucide-react';
import { cn } from '../lib/utils';
import { ARCHITECTURE_METADATA } from '../lib/architectureConfig';
import { getDatasetEpochSpec, SUPPORTED_BATCH_BUCKETS } from '../lib/traceConfig';
import { snapHyperparamsToRecordedTrace } from '../lib/traceStore';

interface SidebarProps {
  className?: string;
  architecture: Architecture;
  setArchitecture: (a: Architecture) => void;
  mode: Mode;
  setMode?: (m: Mode) => void;
  useCase: UseCase;
  setUseCase: (u: UseCase) => void;
  dataSource: DataSource;
  setDataSource: (d: DataSource) => void;
  hyperparams: Hyperparameters;
  setHyperparams: (h: Hyperparameters) => void;
  resetSimulation: () => void;
  onRunScenario?: (patch: Partial<Hyperparameters>, autoPlay?: boolean) => void;
  onPreviewDataSource: (d: DataSource, file: File | null) => void;
  onClose?: () => void;
  customModelFile: File | null;
  setCustomModelFile: (f: File | null) => void;
  onOpenArchHub?: () => void;
  onOpenConfigPage?: () => void;
  maxRecordedEpochs?: number;
}

const SNAP_FIELD_LABELS: Partial<Record<keyof Hyperparameters, string>> = {
  learningRate: 'LR',
  batchSize: 'batch',
  optimizer: 'optimizer',
  lossFunction: 'loss',
  failureMode: 'fault',
  layers: 'layers',
  mlpNeuronsPerLayer: 'neurons',
  convLayers: 'conv layers',
  poolingType: 'pooling',
  stride: 'stride',
  rnnCellType: 'cell type',
  rnnUnrollSteps: 'unroll steps',
  attentionHeads: 'heads',
  dqnExplorationSchedule: 'exploration',
  dqnDiscountFactor: 'discount',
};

interface ScenarioPreset {
  label: string;
  description: string;
  patch: Partial<Hyperparameters>;
}

const SCENARIO_PRESETS_BY_ARCH: Partial<Record<Architecture, ScenarioPreset[]>> = {
  GAN: [
    {
      label: 'Mode collapse',
      description: 'Generator locks onto one repeated sample',
      patch: { failureMode: 'Mode Collapse', learningRate: 0.01 },
    },
    {
      label: 'D overpowers G',
      description: 'Discriminator hits ~100% and starves G',
      patch: { failureMode: 'Discriminator Overpowering', learningRate: 0.01 },
    },
  ],
  Transformer: [
    {
      label: 'Attention collapse',
      description: 'Weights flatten into uniform 1/N blur',
      patch: { failureMode: 'Attention Collapse', attentionHeads: 2 },
    },
    {
      label: '4-Head comparison',
      description: 'Inspect specialized syntactic & semantic heads',
      patch: { failureMode: 'None', attentionHeads: 4 },
    },
  ],
  RNN: [
    {
      label: 'Vanishing gradients (5 steps)',
      description: 'Vanilla RNN forgets early context tokens',
      patch: { failureMode: 'Vanishing Gradients', rnnCellType: 'Vanilla RNN', rnnUnrollSteps: 5 },
    },
    {
      label: 'LSTM 8-step stability',
      description: 'Cell gates preserve long-range memory',
      patch: { failureMode: 'None', rnnCellType: 'LSTM', rnnUnrollSteps: 8 },
    },
  ],
  DQN: [
    {
      label: 'Poor exploration',
      description: 'Greedy agent loops on suboptimal path',
      patch: { failureMode: 'Poor Exploration', dqnExplorationSchedule: 'Fast (Greedy)' },
    },
    {
      label: 'High exploration',
      description: 'Balanced state-space discovery',
      patch: { failureMode: 'None', dqnExplorationSchedule: 'High Exploration' },
    },
  ],
  CNN: [
    {
      label: 'Overfitting curve',
      description: 'Validation loss rises as train loss drops',
      patch: { failureMode: 'Overfitting', learningRate: 0.01 },
    },
    {
      label: 'Vanishing gradients',
      description: 'Deep 3-conv stack stalls early filter updates',
      patch: { failureMode: 'Vanishing Gradients', convLayers: 3, layers: 5 },
    },
    {
      label: 'Exploding LR (0.1)',
      description: 'Aggressive step size destabilizes loss',
      patch: { failureMode: 'Exploding Gradients', learningRate: 0.1 },
    },
  ],
  'Standard NN': [
    {
      label: 'Overfitting curve',
      description: 'Memorizes training split while val diverges',
      patch: { failureMode: 'Overfitting', learningRate: 0.01 },
    },
    {
      label: 'Vanishing gradients',
      description: 'Early hidden layers freeze near zero gradient',
      patch: { failureMode: 'Vanishing Gradients', layers: 5 },
    },
    {
      label: 'Exploding LR (0.1)',
      description: 'Large learning rate overflows weights to NaN',
      patch: { failureMode: 'Exploding Gradients', learningRate: 0.1 },
    },
  ],
};

export const Sidebar: React.FC<SidebarProps> = ({
  className,
  architecture,
  useCase,
  dataSource,
  hyperparams,
  setHyperparams,
  resetSimulation,
  onRunScenario,
  onPreviewDataSource,
  onClose,
  customModelFile,
  setCustomModelFile,
  onOpenArchHub,
  onOpenConfigPage,
  maxRecordedEpochs,
}) => {
  const modelInputRef = useRef<HTMLInputElement>(null);
  const [modelDragActive, setModelDragActive] = useState(false);
  const [openSection, setOpenSection] = useState<'data' | 'hyperparams' | 'topology' | 'failure' | null>('hyperparams');
  const [snapNotice, setSnapNotice] = useState<string | null>(null);

  useEffect(() => {
    setSnapNotice(null);
  }, [architecture, dataSource]);

  const meta = ARCHITECTURE_METADATA[architecture];
  const scenarioPresets = SCENARIO_PRESETS_BY_ARCH[architecture] || [];
  const epochSpec = getDatasetEpochSpec(dataSource, architecture);
  const isCrossEntropyValid =
    epochSpec.metricSet !== 'regression' && architecture !== 'DQN';

  const applyPatch = (patch: Partial<Hyperparameters>) => {
    const { next, snapped } = snapHyperparamsToRecordedTrace(architecture, dataSource, hyperparams, patch);
    if (snapped) {
      const adjusted = (Object.keys(next) as (keyof Hyperparameters)[])
        .filter((k) => k !== 'epochs' && !(k in patch) && next[k] !== hyperparams[k])
        .map((k) => SNAP_FIELD_LABELS[k] ?? k);
      setSnapNotice(
        adjusted.length > 0
          ? `Adjusted ${adjusted.join(', ')} to match recorded run`
          : 'Adjusted settings to match recorded run'
      );
    } else {
      setSnapNotice(null);
    }
    setHyperparams(next);
  };

  const handleModelDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setModelDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setCustomModelFile(e.dataTransfer.files[0]);
    }
  };

  const handleModelFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setCustomModelFile(e.target.files[0]);
    }
  };

  const toggleSection = (sec: 'data' | 'hyperparams' | 'topology' | 'failure') => {
    setOpenSection((prev) => (prev === sec ? null : sec));
  };

  return (
    <aside
      className={cn(
        "w-64 bg-slate-900/95 backdrop-blur-xl text-slate-200 p-3.5 flex flex-col h-full overflow-y-auto border-r border-slate-800/80 shadow-[8px_0_30px_-10px_rgba(2,6,23,0.8)] shrink-0 select-none",
        className
      )}
    >
      {/* Top Brand Header */}
      <div className="flex items-center justify-between mb-4 px-1">
        <button
          onClick={onOpenArchHub}
          className="flex items-center gap-2.5 text-left group cursor-pointer"
          title="Return to Architecture Hub"
        >
          <div className="w-7 h-7 rounded-lg bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center shadow-sm group-hover:bg-indigo-500/25 transition-colors">
            <BrainCircuit className="w-4 h-4 text-indigo-400" />
          </div>
          <span className="text-base font-bold tracking-tight text-white group-hover:text-indigo-300 transition-colors">
            NeuralSight
          </span>
        </button>
        {onClose && (
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            title="Collapse sidebar"
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Unified Stage Stepper: [01. Arch] [02. Config] [03. Studio] */}
      <div className="mb-3.5 p-1 rounded-xl bg-slate-950/80 border border-slate-800/80 grid grid-cols-3 gap-1 text-[11px] font-medium">
        <button
          onClick={onOpenArchHub}
          className="px-1 py-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/80 transition-all flex flex-col items-center justify-center gap-0.5 cursor-pointer text-center group"
          title="Stage 1: Architecture"
        >
          <span className="text-[11px] font-mono text-slate-400 group-hover:text-indigo-400 leading-none">01</span>
          <span className="font-semibold truncate">Arch</span>
        </button>
        <button
          onClick={onOpenConfigPage}
          className="px-1 py-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/80 transition-all flex flex-col items-center justify-center gap-0.5 cursor-pointer text-center group"
          title="Stage 2: Configure"
        >
          <span className="text-[11px] font-mono text-slate-400 group-hover:text-indigo-400 leading-none">02</span>
          <span className="font-semibold truncate">Config</span>
        </button>
        <div
          className="px-1 py-1.5 rounded-lg bg-indigo-600 text-white font-semibold flex flex-col items-center justify-center gap-0.5 text-center shadow-sm ring-1 ring-indigo-400/40 select-none cursor-default"
          title="Stage 3: Studio (Active)"
        >
          <span className="text-[11px] font-mono text-indigo-200 leading-none">03</span>
          <span className="font-semibold truncate">Studio</span>
        </div>
      </div>

      {/* Custom Model File Inspector */}
      {architecture === 'Custom Model' && (
        <div className="space-y-2 pt-1">
          <label className="block text-xs font-semibold text-slate-300">
            Serialized Graph (.onnx / .json)
          </label>
          {!customModelFile ? (
            <div
              className={cn(
                "border border-dashed rounded-2xl p-5 flex flex-col items-center justify-center text-center cursor-pointer transition-all",
                modelDragActive
                  ? "border-indigo-400 bg-indigo-500/10"
                  : "border-slate-700 hover:border-indigo-500/50 hover:bg-slate-800/60"
              )}
              onDragOver={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setModelDragActive(true);
              }}
              onDragEnter={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setModelDragActive(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setModelDragActive(false);
              }}
              onDrop={handleModelDrop}
              onClick={() => modelInputRef.current?.click()}
            >
              <UploadCloud className="w-6 h-6 text-indigo-400 mb-2" />
              <p className="text-xs font-medium text-slate-200">
                Drop ONNX or JSON file
              </p>
              <p className="text-[11px] text-slate-400 mt-1">
                Click to browse local file
              </p>
              <input
                type="file"
                ref={modelInputRef}
                className="hidden"
                accept=".onnx,.json"
                onChange={handleModelFileInput}
              />
            </div>
          ) : (
            <div className="flex items-center justify-between bg-indigo-500/10 border border-indigo-500/30 rounded-xl p-2.5">
              <div className="flex items-center gap-2 min-w-0">
                <FileJson className="w-4 h-4 text-indigo-400 shrink-0" />
                <div className="flex flex-col min-w-0">
                  <span className="text-xs font-medium text-slate-200 truncate">
                    {customModelFile.name}
                  </span>
                  <span className="text-[11px] text-slate-400 font-mono">
                    {(customModelFile.size / 1024).toFixed(1)} KB
                  </span>
                </div>
              </div>
              <button
                onClick={() => {
                  setCustomModelFile(null);
                  resetSimulation();
                }}
                className="p-1.5 text-slate-400 hover:text-rose-400 hover:bg-slate-800 rounded-lg transition-colors shrink-0 cursor-pointer"
                aria-label="Remove uploaded model file"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>
      )}

      {/* Collapsible Live Tuning Sections for Non-Custom Models */}
      {architecture !== 'Custom Model' && (
        <div className="space-y-2.5 flex-1">
          {snapNotice && (
            <div
              role="status"
              className="flex items-start justify-between gap-2 px-2.5 py-2 rounded-lg bg-amber-950/35 border border-amber-500/30 text-[11px] leading-snug text-amber-200/90"
            >
              <span>{snapNotice}</span>
              <button
                type="button"
                onClick={() => setSnapNotice(null)}
                className="text-amber-300/70 hover:text-amber-200 shrink-0 cursor-pointer"
                aria-label="Dismiss notice"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
          {/* 1. Active Setup Summary (Read-Only link back to Stage 2) */}
          <div className="rounded-xl bg-slate-950/60 border border-slate-800/80 overflow-hidden">
            <button
              onClick={() => toggleSection('data')}
              className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-800/40 transition-colors cursor-pointer"
            >
              <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                <Database className="w-3.5 h-3.5 text-indigo-400" />
                <span>Active Setup</span>
              </span>
              <ChevronDown
                className={cn(
                  "w-3.5 h-3.5 text-slate-400 transition-transform duration-200",
                  openSection === 'data' && "rotate-180"
                )}
              />
            </button>

            {openSection === 'data' && (
              <div className="px-3.5 pb-3.5 pt-2 space-y-2.5 border-t border-slate-800/60 text-xs">
                <div>
                  <span className="block text-[11px] text-slate-400">Task Objective</span>
                  <span className="font-medium text-slate-200 block truncate">{useCase}</span>
                </div>

                <div>
                  <span className="block text-[11px] text-slate-400">
                    {meta.dataSourceCategoryLabel}
                  </span>
                  <span className="font-medium text-slate-200 block truncate">{dataSource}</span>
                </div>

                <div className="flex items-center gap-2 pt-1">
                  <button
                    onClick={() => onPreviewDataSource(dataSource, customModelFile)}
                    className="flex-1 py-1.5 px-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-[11px] font-medium text-indigo-300 flex items-center justify-center gap-1 cursor-pointer transition-colors"
                  >
                    <Eye className="w-3 h-3" />
                    <span>Preview</span>
                  </button>
                  {onOpenConfigPage && (
                    <button
                      onClick={onOpenConfigPage}
                      className="flex-1 py-1.5 px-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-[11px] font-medium text-slate-300 hover:text-white cursor-pointer transition-colors"
                    >
                      Edit setup
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* 2. Hyperparameters */}
          <div className="rounded-xl bg-slate-950/60 border border-slate-800/80 overflow-hidden">
            <button
              onClick={() => toggleSection('hyperparams')}
              className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-800/40 transition-colors cursor-pointer"
            >
              <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                <Gauge className="w-3.5 h-3.5 text-indigo-400" />
                <span>Hyperparameters</span>
              </span>
              <ChevronDown
                className={cn(
                  "w-3.5 h-3.5 text-slate-400 transition-transform duration-200",
                  openSection === 'hyperparams' && "rotate-180"
                )}
              />
            </button>

            {openSection === 'hyperparams' && (
              <div className="px-3.5 pb-3.5 pt-2 space-y-3.5 border-t border-slate-800/60">
                {/* Learning Rate */}
                <div className="space-y-1.5">
                  <label className="text-[11px] font-medium text-slate-300 block">
                    Learning Rate
                  </label>
                  <select
                    value={hyperparams.learningRate}
                    onChange={(e) =>
                      applyPatch({ learningRate: parseFloat(e.target.value) })
                    }
                    className="w-full bg-slate-900 border border-slate-700/80 rounded-xl px-2.5 py-1.5 text-xs focus:outline-none focus:border-indigo-500 font-mono"
                  >
                    <option value="0.1">0.1 (Aggressive)</option>
                    <option value="0.01">0.01 (Standard)</option>
                    <option value="0.001">0.001 (Fine-tune)</option>
                    <option value="0.0001">0.0001 (Slow)</option>
                  </select>
                </div>

                {/* Optimizer */}
                <div className="space-y-1.5">
                  <label className="text-[11px] font-medium text-slate-300 block">
                    Optimizer
                  </label>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(['Adam', 'SGD', 'RMSprop'] as Optimizer[]).map((opt) => (
                      <button
                        key={opt}
                        onClick={() => applyPatch({ optimizer: opt })}
                        className={cn(
                          "py-1.5 rounded-lg text-[11px] font-medium border transition-colors cursor-pointer",
                          hyperparams.optimizer === opt
                            ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                            : "bg-slate-900 border-slate-800 text-slate-400 hover:border-slate-600"
                        )}
                      >
                        {opt}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Loss Function */}
                <div className="space-y-1.5">
                  <label className="text-[11px] font-medium text-slate-300 block">
                    Loss Function
                  </label>
                  <select
                    value={hyperparams.lossFunction}
                    onChange={(e) =>
                      applyPatch({ lossFunction: e.target.value as LossFunction })
                    }
                    className="w-full bg-slate-900 border border-slate-700/80 rounded-xl px-2.5 py-1.5 text-xs focus:outline-none focus:border-indigo-500"
                  >
                    {isCrossEntropyValid && (
                      <option value="Cross-Entropy">Cross-Entropy</option>
                    )}
                    <option value="MSE">Mean Squared Error</option>
                    <option value="Huber">Huber Loss</option>
                  </select>
                </div>

                {/* Epochs / Episodes */}
                {(() => {
                  const isTraceTruncated =
                    maxRecordedEpochs !== undefined && maxRecordedEpochs < epochSpec.max;
                  const effectiveMax = isTraceTruncated ? maxRecordedEpochs : epochSpec.max;
                  const effectiveMin = Math.min(epochSpec.min, effectiveMax);
                  const currentEpochs = Math.min(
                    effectiveMax,
                    Math.max(effectiveMin, hyperparams.epochs || epochSpec.defaultEpochs)
                  );
                  return (
                    <div className="space-y-1.5">
                      <div className="flex justify-between items-center">
                        <label className="text-[11px] font-medium text-slate-300 flex items-center">
                          {architecture === 'DQN' ? 'Episodes' : 'Epochs'}
                        </label>
                        <span className="text-[11px] text-indigo-400 font-mono">
                          {currentEpochs}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={effectiveMin}
                        max={effectiveMax}
                        step={Math.min(epochSpec.step, Math.max(1, effectiveMax - effectiveMin))}
                        aria-label={architecture === 'DQN' ? 'Episodes' : 'Epochs'}
                        value={currentEpochs}
                        onChange={(e) =>
                          setHyperparams({
                            ...hyperparams,
                            epochs: parseInt(e.target.value, 10),
                          })
                        }
                        className="w-full accent-indigo-500 h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer"
                      />
                      {isTraceTruncated && (
                        <p className="text-[11px] text-amber-300/80 leading-snug">
                          Recorded run ends at {architecture === 'DQN' ? 'episode' : 'epoch'}{' '}
                          {maxRecordedEpochs}
                        </p>
                      )}
                    </div>
                  );
                })()}

                {/* Batch Size */}
                <div className="space-y-1.5">
                  <div className="flex justify-between items-center">
                    <label className="text-[11px] font-medium text-slate-300 flex items-center">
                      Batch Size
                    </label>
                    <span className="text-[11px] text-indigo-400 font-mono">
                      {hyperparams.batchSize || 32}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {SUPPORTED_BATCH_BUCKETS.map((bs) => (
                      <button
                        key={bs}
                        onClick={() => applyPatch({ batchSize: bs })}
                        className={cn(
                          "py-1.5 rounded-lg text-[11px] font-mono border transition-colors cursor-pointer",
                          (hyperparams.batchSize || 32) === bs
                            ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                            : "bg-slate-900 border-slate-800 text-slate-400 hover:border-slate-600"
                        )}
                      >
                        {bs}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* 3. Model Topology (for non-GAN) */}
          {architecture !== 'GAN' && (
            <div className="rounded-xl bg-slate-950/60 border border-slate-800/80 overflow-hidden">
              <button
                onClick={() => toggleSection('topology')}
                className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-800/40 transition-colors cursor-pointer"
              >
                <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                  <Sliders className="w-3.5 h-3.5 text-indigo-400" />
                  <span>Model Topology</span>
                </span>
                <ChevronDown
                  className={cn(
                    "w-3.5 h-3.5 text-slate-400 transition-transform duration-200",
                    openSection === 'topology' && "rotate-180"
                  )}
                />
              </button>

              {openSection === 'topology' && (
                <div className="px-3.5 pb-3.5 pt-2 space-y-3 border-t border-slate-800/60">
                  {architecture === 'Transformer' && (
                    <div className="space-y-1.5">
                      <div className="flex justify-between items-center">
                        <label className="text-[11px] font-medium text-slate-300">
                          Attention Heads
                        </label>
                        <span className="text-[11px] text-indigo-400 font-mono">
                          {hyperparams.attentionHeads || 2} Heads
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5">
                        {([1, 2, 4] as const).map((h) => (
                          <button
                            key={h}
                            onClick={() => applyPatch({ attentionHeads: h })}
                            className={cn(
                              "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                              (hyperparams.attentionHeads || 2) === h
                                ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                : "bg-slate-900 border-slate-800 text-slate-400"
                            )}
                          >
                            {h}H
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {architecture === 'CNN' && (
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Conv Depth
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            {hyperparams.convLayers || 2} Layers
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([1, 2, 3] as const).map((l) => (
                            <button
                              key={l}
                              onClick={() =>
                                applyPatch({
                                  convLayers: l,
                                  layers: l + 2,
                                })
                              }
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.convLayers || 2) === l
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {l} Conv
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <label className="text-[11px] font-medium text-slate-300">
                          Pooling Operation
                        </label>
                        <div className="grid grid-cols-2 gap-1.5">
                          {(['Max', 'Average'] as const).map((p) => (
                            <button
                              key={p}
                              onClick={() => applyPatch({ poolingType: p })}
                              className={cn(
                                "py-1.5 text-[11px] font-medium rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.poolingType || 'Max') === p
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {p}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Stride (S)
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            S={hyperparams.stride || 1}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([1, 2, 3] as const).map((s) => (
                            <button
                              key={s}
                              onClick={() => applyPatch({ stride: s })}
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.stride || 1) === s
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {s} px
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {architecture === 'RNN' && (
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <label className="text-[11px] font-medium text-slate-300">
                          Cell Architecture
                        </label>
                        <div className="grid grid-cols-3 gap-1.5">
                          {(['Vanilla RNN', 'LSTM', 'GRU'] as const).map((cell) => (
                            <button
                              key={cell}
                              onClick={() => applyPatch({ rnnCellType: cell })}
                              className={cn(
                                "py-1.5 text-[11px] font-medium rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.rnnCellType || 'LSTM') === cell
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {cell === 'Vanilla RNN' ? 'RNN' : cell}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Unrolled Steps
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            {hyperparams.rnnUnrollSteps || 5} Steps
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([3, 5, 8] as const).map((s) => (
                            <button
                              key={s}
                              onClick={() => applyPatch({ rnnUnrollSteps: s })}
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.rnnUnrollSteps || 5) === s
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {s} Steps
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {architecture === 'DQN' && (
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <label className="text-[11px] font-medium text-slate-300">
                          Exploration Schedule (ε)
                        </label>
                        <div className="grid grid-cols-3 gap-1.5">
                          {(['Fast (Greedy)', 'Standard', 'High Exploration'] as const).map(
                            (sched) => (
                              <button
                                key={sched}
                                onClick={() =>
                                  applyPatch({ dqnExplorationSchedule: sched })
                                }
                                className={cn(
                                  "py-1.5 text-[11px] font-medium rounded-lg border transition-colors text-center truncate px-1 cursor-pointer",
                                  (hyperparams.dqnExplorationSchedule || 'Standard') ===
                                    sched
                                    ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                    : "bg-slate-900 border-slate-800 text-slate-400"
                                )}
                              >
                                {sched.split(' ')[0]}
                              </button>
                            )
                          )}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Discount Factor (γ)
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            {hyperparams.dqnDiscountFactor ?? 0.9}
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([0.5, 0.9, 0.99] as const).map((gamma) => (
                            <button
                              key={gamma}
                              onClick={() =>
                                applyPatch({ dqnDiscountFactor: gamma })
                              }
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.dqnDiscountFactor ?? 0.9) === gamma
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {gamma.toFixed(2)}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {architecture === 'Standard NN' && (
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Hidden Layers
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            {Math.max(1, (hyperparams.layers || 4) - 2)} Layers
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([1, 2, 3] as const).map((l) => (
                            <button
                              key={l}
                              onClick={() => applyPatch({ layers: l + 2 })}
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                Math.max(1, (hyperparams.layers || 4) - 2) === l
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {l}L
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <label className="text-[11px] font-medium text-slate-300">
                            Neurons / Layer
                          </label>
                          <span className="text-[11px] text-indigo-400 font-mono">
                            {hyperparams.mlpNeuronsPerLayer || 8} Nodes
                          </span>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                          {([4, 8, 16] as const).map((n) => (
                            <button
                              key={n}
                              onClick={() => applyPatch({ mlpNeuronsPerLayer: n })}
                              className={cn(
                                "py-1.5 text-[11px] font-mono rounded-lg border transition-colors text-center cursor-pointer",
                                (hyperparams.mlpNeuronsPerLayer || 8) === n
                                  ? "bg-indigo-500/20 border-indigo-500 text-indigo-300 font-semibold"
                                  : "bg-slate-900 border-slate-800 text-slate-400"
                              )}
                            >
                              {n}N
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* 4. Inject Failure Mode (Preset Demo Toggles) */}
          <div className="rounded-xl bg-slate-950/60 border border-slate-800/80 overflow-hidden">
            <button
              onClick={() => toggleSection('failure')}
              className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-800/40 transition-colors cursor-pointer"
            >
              <span className="text-xs font-semibold text-rose-300 flex items-center gap-2 min-w-0">
                <Activity className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                <span className="truncate">Inject Failure Mode</span>
                {hyperparams.failureMode && hyperparams.failureMode !== 'None' && (
                  <span
                    className="w-1.5 h-1.5 rounded-full bg-rose-400 shrink-0"
                    title={`Active: ${hyperparams.failureMode}`}
                  />
                )}
              </span>
              <ChevronDown
                className={cn(
                  "w-3.5 h-3.5 text-slate-400 transition-transform duration-200 shrink-0",
                  openSection === 'failure' && "rotate-180"
                )}
              />
            </button>

            {openSection === 'failure' && (
              <div className="px-3.5 pb-3.5 pt-2 space-y-2 border-t border-slate-800/60">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-[11px] text-slate-400 leading-snug">
                    Toggle a demo preset to inject a defect and auto-play.
                  </p>
                  {hyperparams.failureMode && hyperparams.failureMode !== 'None' && (
                    <button
                      onClick={() => {
                        applyPatch({ failureMode: 'None' });
                        resetSimulation();
                      }}
                      className="text-[11px] font-medium text-rose-300 hover:text-rose-200 underline underline-offset-2 shrink-0 cursor-pointer"
                    >
                      Clear
                    </button>
                  )}
                </div>

                {scenarioPresets.length > 0 && onRunScenario && (
                  <div className="space-y-1.5">
                    {scenarioPresets.map((preset) => {
                      const targetFailure = preset.patch.failureMode || 'None';
                      const currentFailure = hyperparams.failureMode || 'None';
                      const isFailurePreset = targetFailure !== 'None';
                      const isActive = isFailurePreset
                        ? currentFailure === targetFailure
                        : currentFailure === 'None' &&
                          Object.entries(preset.patch).every(
                            ([k, v]) => (hyperparams as Record<string, unknown>)[k] === v
                          );

                      return (
                        <button
                          key={preset.label}
                          onClick={() => {
                            if (isActive && isFailurePreset) {
                              applyPatch({ failureMode: 'None' });
                              resetSimulation();
                            } else {
                              onRunScenario(preset.patch, true);
                            }
                          }}
                          aria-pressed={isActive}
                          title={
                            isActive && isFailurePreset
                              ? 'Click to clear failure mode'
                              : preset.description
                          }
                          className={cn(
                            "w-full px-2.5 py-2 rounded-xl border text-left flex items-center justify-between gap-2 transition-all cursor-pointer",
                            isActive && isFailurePreset
                              ? "bg-rose-500/15 border-rose-500/50 text-rose-100 shadow-sm"
                              : isActive
                              ? "bg-indigo-500/20 border-indigo-500/50 text-indigo-100 shadow-sm"
                              : "bg-slate-900/90 hover:bg-indigo-500/10 border-slate-800 hover:border-indigo-500/40 text-slate-200"
                          )}
                        >
                          <div className="min-w-0">
                            <div
                              className={cn(
                                "text-[11px] font-semibold truncate",
                                isActive && isFailurePreset
                                  ? "text-rose-200"
                                  : isActive
                                  ? "text-indigo-200"
                                  : "text-slate-200"
                              )}
                            >
                              {preset.label}
                            </div>
                            <div className="text-[11px] text-slate-400 truncate">
                              {preset.description}
                            </div>
                          </div>
                          {isActive && isFailurePreset ? (
                            <X className="w-3.5 h-3.5 text-rose-300 shrink-0" />
                          ) : (
                            <Play
                              className={cn(
                                "w-3 h-3 shrink-0 fill-current",
                                isActive ? "text-indigo-300" : "text-indigo-400"
                              )}
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </aside>
  );
};
