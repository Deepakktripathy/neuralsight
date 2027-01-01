import React, { useMemo, useState, useEffect } from 'react';
import { motion } from 'motion/react';
import { Hyperparameters, Mode, UseCase, DataSource } from '../../types';
import { LayerTooltip } from '../LayerTooltip';
import { getArchitectureTooltip } from '../../utils/tooltips';
import { CNNUnifiedConvolution } from './CNNUnifiedConvolution';
import { CNN_SAMPLES_BY_DATASET, CNNSampleImage } from './cnnSamples';
import type { TraceLayerStat } from '../../lib/traceConfig';
import { TICKS_PER_EPOCH } from '../../lib/traceConfig';
import type { CNNProbeData } from '../../lib/traceStore';

interface CNNVisualizerProps {
  hyperparams: Hyperparameters;
  step: number;
  mode: Mode;
  useCase: UseCase;
  dataSource?: DataSource;
  isPlaying?: boolean;
  layerStats?: TraceLayerStat[];
  latestMetrics?: { accuracy?: number; valAccuracy?: number };
  probeData?: CNNProbeData | null;
  onAskTutor?: (prompt: string) => void;
}

export const CNNVisualizer: React.FC<CNNVisualizerProps> = ({
  hyperparams,
  step,
  mode,
  dataSource,
  isPlaying = false,
  layerStats,
  latestMetrics,
  probeData,
  onAskTutor,
}) => {
  const datasetKey = useMemo(() => {
    if (dataSource?.includes('CIFAR')) return 'cifar';
    if (dataSource?.includes('Medical')) return 'xray';
    return 'mnist';
  }, [dataSource]);

  const defaultSamples = CNN_SAMPLES_BY_DATASET[datasetKey] || CNN_SAMPLES_BY_DATASET.mnist;
  const [selectedSample, setSelectedSample] = useState<CNNSampleImage>(defaultSamples[0]);
  const [hoveredCellIdx, setHoveredCellIdx] = useState<number | null>(null);

  // Update selected sample when dataset changes
  useEffect(() => {
    const list = CNN_SAMPLES_BY_DATASET[datasetKey] || CNN_SAMPLES_BY_DATASET.mnist;
    setSelectedSample(list[0]);
  }, [datasetKey]);

  // Generate class labels according to dataset
  const classLabels = useMemo(() => {
    if (datasetKey === 'cifar') return ['Airplane', 'Automobile', 'Ship'];
    if (datasetKey === 'xray') return ['Normal', 'Pneumonia', 'Cardiomegaly'];
    return ['Digit 0', 'Digit 3', 'Digit 7'];
  }, [datasetKey]);

  // Generate CNN structure based on hyperparams
  const convLayersCount = hyperparams.convLayers || 2;
  const poolingType = hyperparams.poolingType || 'Max';
  
  const layers = useMemo(() => {
    const l = [];
    // Input layer (simulating a 2D image)
    l.push({ id: 'input', type: '2d', size: 5, label: 'Input Tensor' });
    
    // Hidden layers: alternating Conv and Pooling according to convLayersCount
    for (let i = 1; i <= convLayersCount; i++) {
      l.push({ id: `conv-${i}`, type: 'conv', size: Math.max(3, 5 - i), label: `Conv Layer ${i}` });
      if (i < convLayersCount || convLayersCount === 1) {
        l.push({ id: `pool-${i}`, type: 'pool', size: Math.max(2, 4 - i), label: `${poolingType} Pooling` });
      }
    }
    
    // Output layer
    l.push({ id: 'output', type: '1d', size: classLabels.length, label: 'Output Predictions' });
    return l;
  }, [convLayersCount, poolingType, classLabels]);

  const activeProbeEpoch = useMemo(() => {
    if (mode !== 'Train' || !probeData || probeData.epochs.length === 0) return null;
    const ep = Math.floor(step / TICKS_PER_EPOCH);
    const idx = Math.max(0, Math.min(probeData.epochs.length - 1, ep));
    return probeData.epochs[idx];
  }, [mode, probeData, step]);

  // Derive activation values based on recorded Kaggle probe, recorded weights, and selected sample
  const getActivation = (layerIdx: number, nodeIdx: number) => {
    let act: number;
    const layer = layers[layerIdx];
    const stat =
      layerStats && layerStats.length > 0
        ? layer?.id.startsWith('conv-1') || layer?.id.startsWith('pool-1')
          ? layerStats[0]
          : layer?.id.startsWith('conv-2') || layer?.id.startsWith('pool-2')
          ? layerStats[Math.min(1, layerStats.length - 1)]
          : layer?.id === 'output'
          ? layerStats[layerStats.length - 1]
          : layerStats[Math.min(layerStats.length - 1, Math.max(0, layerIdx - 1))]
        : undefined;

    if (layerIdx === layers.length - 1) {
      if (activeProbeEpoch && activeProbeEpoch.probs.length > 0) {
        const probVal = activeProbeEpoch.probs[nodeIdx] ?? activeProbeEpoch.probs[nodeIdx % activeProbeEpoch.probs.length];
        return Number.isFinite(probVal) ? Math.max(0, Math.min(1, probVal)) : 0;
      }
      // Output layer: reflect selected sample & recorded validation/train confidence
      const sampleClassMap: Record<string, number> = {
        mnist_0: 0,
        mnist_3: 1,
        mnist_7: 2,
        cifar_plane: 0,
        cifar_car: 1,
        cifar_ship: 2,
        xray_normal: 0,
        xray_pneumonia: 1,
        xray_cardio: 2,
      };
      const currentClassIdx = sampleClassMap[selectedSample.id] ?? 0;
      const isTargetClass = nodeIdx === currentClassIdx;

      if (mode === 'Train') {
        const realAcc = latestMetrics?.valAccuracy ?? latestMetrics?.accuracy;
        if (typeof realAcc === 'number' && Number.isFinite(realAcc) && layerStats) {
          const targetProb = Math.max(0.05, Math.min(0.99, realAcc));
          const otherClasses = datasetKey === 'xray' ? 2 : 9;
          const restProb = (1 - targetProb) / otherClasses;
          const jitter = step === 0 ? 0 : Math.sin(step * 0.4 + nodeIdx) * 0.008;
          act = isTargetClass
            ? Math.max(0.05, Math.min(0.99, targetProb + jitter))
            : Math.max(0.005, restProb - jitter * 0.25);
        } else {
          const trainProgress = Math.min(1, (step % 40) / 25);
          act = isTargetClass
            ? 0.4 + trainProgress * 0.55 + Math.sin(step + nodeIdx) * 0.05
            : Math.max(0.02, (1 - trainProgress) * 0.3 + Math.cos(step + nodeIdx) * 0.04);
        }
      } else {
        // Inference: strong confident prediction
        act = isTargetClass ? 0.92 : (nodeIdx === (currentClassIdx + 1) % classLabels.length ? 0.05 : 0.03);
      }
    } else if (mode === 'Train') {
      if (activeProbeEpoch && activeProbeEpoch.layerMeanActs.length > 0) {
        const meanAct = activeProbeEpoch.layerMeanActs[Math.min(activeProbeEpoch.layerMeanActs.length - 1, Math.max(0, layerIdx - 1))];
        if (!Number.isFinite(meanAct) || Math.abs(meanAct) >= 1e6) return Infinity;
        return Math.max(0.05, Math.min(0.98, Math.tanh(Math.abs(meanAct) * 1.4)));
      }
      if (stat) {
        const weightStrength = Math.min(0.85, 0.22 + stat.std * 0.8 + stat.norm * 0.03);
        const pulse = Math.sin((step * 0.35) + layerIdx + nodeIdx * 0.7) * 0.5 + 0.5;
        act = Math.max(0.08, Math.min(0.98, weightStrength * (0.6 + 0.4 * pulse)));
      } else {
        act = Math.sin((step * 0.5) + layerIdx + nodeIdx) * 0.5 + 0.5;
      }
    } else {
      const cycle = step % (layers.length * 15 + 20);
      const distance = Math.abs(cycle - layerIdx * 15);
      act = Math.max(0.1, Math.exp(-Math.pow(distance, 2) / 30));
    }

    if (!activeProbeEpoch && mode === 'Train' && hyperparams.failureMode === 'Exploding Gradients') {
      if (step > 15) return Infinity;
      act = act * Math.pow(1.5, step / 5);
    } else if (!activeProbeEpoch && mode === 'Train' && hyperparams.failureMode === 'Vanishing Gradients') {
      act = act * Math.pow(0.5, step / 10);
    }

    return act;
  };

  return (
    <div className="w-full min-h-full flex flex-col items-center justify-start p-4 relative bg-slate-950 gap-6 pb-28">
      {/* Unified Stage 1: Optical Scan, Single 6×6 Tensor & 3×3 Live Convolution Arithmetic (AUDIT-01 & AUDIT-03) */}
      <div className="w-full flex justify-center relative z-20">
        <CNNUnifiedConvolution
          dataSource={dataSource}
          selectedSample={selectedSample}
          onSelectSample={setSelectedSample}
          hoveredCellIdx={hoveredCellIdx}
          onHoverCell={setHoveredCellIdx}
          isPlaying={isPlaying}
          step={step}
          stride={hyperparams.stride || 1}
          onAskTutor={onAskTutor}
        />
      </div>

      {/* Stage 2: Deep Feature Hierarchy & Classification */}
      <div className="w-full max-w-5xl bg-slate-900/60 border border-slate-800 rounded-2xl p-6 backdrop-blur-sm relative z-20 mb-8">
        <div className="flex flex-wrap items-center justify-between border-b border-slate-800 pb-3 mb-6 gap-3">
          <div className="flex items-center gap-2 font-mono">
            <span className="w-2 h-2 rounded-full bg-indigo-500" />
            <span className="text-xs font-bold text-slate-200 uppercase tracking-wide">
              02. Deep Feature Hierarchy & Classification
            </span>
            <span className="text-slate-600">·</span>
            <span className="text-[11px] text-slate-400">
              Conv2D → MaxPool → Dense
            </span>
          </div>
          <span className="text-[11px] font-mono text-slate-400">
            Active Sample: <span className="text-indigo-300 font-semibold">{selectedSample.name}</span>
          </span>
        </div>

        <div className="flex items-center justify-between w-full relative">
          {layers.map((layer, lIdx) => (
            <React.Fragment key={layer.id}>
              <div className="flex flex-col items-center gap-4 relative z-10 hover:z-50">
                <LayerTooltip
                  label={layer.label}
                  description={getArchitectureTooltip('CNN', layer.label)}
                  position={lIdx === 0 ? 'left' : lIdx >= layers.length - 2 ? 'right' : 'center'}
                  onAskTutor={
                    onAskTutor
                      ? () =>
                          onAskTutor(
                            `Explain the "${layer.label}" stage in this CNN pipeline on "${selectedSample.name}" (convLayers=${convLayersCount}, pooling=${poolingType}, stride=${hyperparams.stride || 1}, mode=${mode}).`
                          )
                      : undefined
                  }
                />
                
                {layer.type === '2d' || layer.type === 'conv' || layer.type === 'pool' ? (
                  <div 
                    className="grid gap-1 p-1.5 bg-slate-950/80 rounded-xl border border-slate-800/80"
                    style={{ gridTemplateColumns: `repeat(${layer.size}, minmax(0, 1fr))` }}
                    id={
                      layer.type === 'conv' || lIdx === 1
                        ? "tour-cnn-filter"
                        : (layer.type === 'pool' || (lIdx === 2 && layer.type !== '1d') ? "tour-cnn-pool" : undefined)
                    }
                  >
                    {Array.from({ length: layer.size * layer.size }).map((_, nIdx) => {
                      const rawAct = getActivation(lIdx, nIdx);
                      const isNaN = rawAct === Infinity;
                      const act = isNaN ? 1 : rawAct;
                      
                      // Node feature representations
                      let nodeContent = null;
                      if (lIdx === 0) {
                        // Display 5x5 sub-tensor of the digitized image
                        const gridVal = selectedSample.grid[nIdx] ?? 0.1;
                        nodeContent = (
                          <div 
                            className="w-full h-full flex items-center justify-center text-[7.5px] font-mono font-bold"
                            style={{ 
                              backgroundColor: `rgba(99, 102, 241, ${gridVal * 0.8 + 0.1})`,
                              color: gridVal > 0.4 ? '#ffffff' : '#94a3b8'
                            }}
                          >
                            {gridVal.toFixed(1)}
                          </div>
                        );
                      } else if (layer.label.includes('Conv') || layer.label.includes('Pool')) {
                        if (lIdx === 1 || lIdx === 2) {
                          const edgeType = nIdx % 4;
                          nodeContent = (
                            <div className="w-full h-full relative flex items-center justify-center opacity-80">
                              {edgeType === 0 && <div className="w-full h-0.5 bg-indigo-200" />}
                              {edgeType === 1 && <div className="w-0.5 h-full bg-indigo-200" />}
                              {edgeType === 2 && <div className="w-full h-0.5 bg-indigo-200 rotate-45" />}
                              {edgeType === 3 && <div className="w-full h-0.5 bg-indigo-200 -rotate-45" />}
                            </div>
                          );
                        } else {
                          const shapeType = nIdx % 3;
                          nodeContent = (
                            <div className="w-full h-full relative flex items-center justify-center opacity-80">
                              {shapeType === 0 && <div className="w-2.5 h-2.5 border border-indigo-200 rounded-full" />}
                              {shapeType === 1 && <div className="w-2 h-2 border border-indigo-200 rotate-45" />}
                              {shapeType === 2 && <div className="w-2 h-2 bg-indigo-200 rounded-full" />}
                            </div>
                          );
                        }
                      }

                      return (
                        <motion.div
                          key={nIdx}
                          className="w-5 h-5 sm:w-7 sm:h-7 rounded-sm relative group hover:z-50 cursor-crosshair overflow-hidden flex items-center justify-center border border-slate-800/80"
                          animate={{
                            backgroundColor: isNaN ? 'rgba(244, 63, 94, 0.6)' : `rgba(99, 102, 241, ${act * 0.4})`,
                            scale: mode === 'Train' && act > 0.8 ? 1.08 : 1,
                          }}
                          transition={{ duration: 0.3 }}
                        >
                          {isNaN ? (
                            <span className="text-[9px] font-mono text-white font-bold">NaN</span>
                          ) : (
                            nodeContent
                          )}

                          {/* Hover Tooltip */}
                          <div className="absolute left-full ml-2 top-1/2 -translate-y-1/2 px-2.5 py-1.5 bg-slate-800 border border-slate-600 rounded-md shadow-xl opacity-0 group-hover:opacity-100 pointer-events-none transition-opacity z-50 whitespace-nowrap">
                            <div className="text-[11px] text-slate-300 flex flex-col gap-1">
                              <div className="flex justify-between gap-3">
                                <span>Activation</span>
                                <span className={`font-mono ${isNaN ? "text-rose-400 font-medium" : "text-indigo-300"}`}>
                                  {isNaN ? 'NaN' : act.toFixed(4)}
                                </span>
                              </div>
                              <div className="text-slate-400 text-[11px]">
                                {lIdx === 0 ? 'Ingested pixel scalar' : (lIdx < 3 ? 'Edge filter map' : 'High-level texture feature')}
                              </div>
                            </div>
                          </div>
                        </motion.div>
                      );
                    })}
                  </div>
                ) : (
                  /* Output Layer with Real Class Labels */
                  <div className="flex flex-col gap-2 p-2.5 bg-slate-950/80 rounded-xl border border-slate-800/80 min-w-[140px]">
                    {classLabels.map((lbl, nIdx) => {
                      const act = getActivation(lIdx, nIdx);
                      const isPredicted = act > 0.5;
                      return (
                        <div key={lbl} className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-[11px] font-mono">
                            <span className={isPredicted ? 'text-emerald-300 font-bold' : 'text-slate-400'}>
                              {lbl}
                            </span>
                            <span className={isPredicted ? 'text-emerald-400 font-bold' : 'text-slate-400'}>
                              {(act * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                            <motion.div 
                              className={`h-full ${isPredicted ? 'bg-emerald-500' : 'bg-slate-600'}`}
                              animate={{ width: `${Math.min(100, act * 100)}%` }}
                              transition={{ duration: 0.3 }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Connecting lines between layers */}
              {lIdx < layers.length - 1 && (
                <div className="relative flex-1 h-8 flex items-center justify-center mx-2 -z-10">
                  <div className="absolute w-full h-0.5 bg-gradient-to-r from-indigo-500/10 via-indigo-500/50 to-indigo-500/10" />
                  {mode === 'Train' && isPlaying && (
                    <motion.div 
                      className="absolute w-full h-0.5 bg-gradient-to-l from-rose-500/0 via-rose-500 to-rose-500/0"
                      animate={{
                        backgroundPosition: ['100% 0', '0% 0'],
                        opacity: [0, 1, 0]
                      }}
                      transition={{ duration: 1.5, repeat: Infinity, ease: 'linear' }}
                      style={{ backgroundSize: '200% 100%' }}
                    />
                  )}
                </div>
              )}
            </React.Fragment>
          ))}
        </div>

        {/* Failure Mode Diagnostics Probes (from recorded layerStats) */}
        {hyperparams.failureMode === 'Vanishing Gradients' && mode === 'Train' && layerStats && layerStats.length > 0 && (() => {
          const first = layerStats[0];
          const val = step > 0 ? first.gradNorm : undefined;
          const display = val === undefined || !Number.isFinite(val) ? '?' : val === 0 ? '0' : Math.abs(val) < 1e-3 ? val.toExponential(2) : val.toFixed(4);
          return (
            <div className="absolute bottom-3 left-4 z-10 bg-slate-950/90 border border-rose-500/50 rounded-lg px-3 py-1.5 shadow-lg flex items-center gap-3">
              <span className="text-xs font-bold text-rose-400 font-mono">{first.name.toUpperCase()} GRADIENT</span>
              <span className="text-xs text-slate-200 font-mono tabular-nums">{display}</span>
            </div>
          );
        })()}
        
        {hyperparams.failureMode === 'Exploding Gradients' && mode === 'Train' && layerStats && layerStats.length > 0 && (() => {
          const stat = layerStats[Math.min(1, layerStats.length - 1)];
          const val = step > 0 ? stat.gradNorm : undefined;
          const display = val === undefined || !Number.isFinite(val) ? (step > 0 ? 'NaN' : '?') : (Math.abs(val) >= 1e3 || (val !== 0 && Math.abs(val) < 1e-3)) ? val.toExponential(2) : val.toFixed(3);
          return (
            <div className="absolute bottom-3 right-4 z-10 bg-slate-950/90 border border-rose-500/50 rounded-lg px-3 py-1.5 shadow-lg flex items-center gap-3">
              <span className="text-xs font-bold text-rose-400 font-mono">{stat.name.toUpperCase()} GRADIENT</span>
              <span className="text-xs text-slate-200 font-mono tabular-nums">{display}</span>
            </div>
          );
        })()}
      </div>

    </div>
  );
};
