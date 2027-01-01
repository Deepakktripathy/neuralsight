import React, { useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { Hyperparameters, Mode, UseCase, DataSource } from '../../types';
import { LayerTooltip } from '../LayerTooltip';
import { getArchitectureTooltip } from '../../utils/tooltips';
import { X, Minimize2, Maximize2, MessageSquare } from 'lucide-react';
import type { TraceLayerStat } from '../../lib/traceConfig';
import { TICKS_PER_EPOCH } from '../../lib/traceConfig';
import type { MLPProbeData } from '../../lib/traceStore';

interface StandardNNVisualizerProps {
  hyperparams: Hyperparameters;
  step: number;
  mode: Mode;
  useCase: UseCase;
  dataSource: DataSource;
  layerStats?: TraceLayerStat[];
  probeData?: MLPProbeData | null;
  onAskTutor?: (prompt: string) => void;
}

export const StandardNNVisualizer: React.FC<StandardNNVisualizerProps> = ({
  hyperparams,
  step,
  mode,
  useCase,
  dataSource,
  layerStats,
  probeData,
  onAskTutor,
}) => {
  const [inspectedNode, setInspectedNode] = useState<{lIdx: number, nIdx: number, act: number, bias: number} | null>(null);
  const [isDecisionSpaceMinimized, setIsDecisionSpaceMinimized] = useState(false);
  const numHiddenLayers = Math.max(1, hyperparams.layers - 2);
  const neuronsPerLayer = Math.min(10, hyperparams.mlpNeuronsPerLayer || 8); // Render-safe node cap for UI aesthetics
  
  const layers = useMemo(() => {
    const l = [];
    // Input layer
    const inputSize = dataSource === 'MNIST (Handwriting)' ? 8 : (dataSource === 'Iris' ? 4 : 5);
    l.push({ id: 'input', size: inputSize, label: 'Input Features' });
    
    // Hidden layers
    for (let i = 0; i < numHiddenLayers; i++) {
      l.push({ id: `hidden-${i}`, size: neuronsPerLayer, label: `Hidden Layer ${i + 1}` });
    }
    
    // Output layer
    const outputSize = useCase === 'Classification' ? 3 : 1;
    l.push({ id: 'output', size: outputSize, label: 'Output' });
    return l;
  }, [numHiddenLayers, neuronsPerLayer, useCase, dataSource]);

  const getLayerStatForIndex = (lIdx: number): TraceLayerStat | undefined => {
    if (!layerStats || layerStats.length === 0 || lIdx === 0) return undefined;
    if (lIdx === layers.length - 1) return layerStats[layerStats.length - 1];
    return layerStats[Math.min(layerStats.length - 1, lIdx - 1)];
  };

  const dataPoints = useMemo(() => Array.from({ length: 20 }).map((_, i) => {
    const isClassA = i < 10;
    const pseudoRandom = Math.abs((Math.sin(i * 12.9898) * 43758.5453) % 1);
    const r = 20 + pseudoRandom * 30;
    const theta = (i * 0.5) + (isClassA ? 0 : Math.PI);
    const x = 50 + r * Math.cos(theta);
    const y = 50 + r * Math.sin(theta);
    return { x, y, isClassA };
  }), []);

  const activeProbeEpoch = useMemo(() => {
    if (mode !== 'Train' || !probeData || probeData.epochs.length === 0) return null;
    const ep = Math.floor(step / TICKS_PER_EPOCH);
    let best = probeData.epochs[0];
    let bestDist = Math.abs(best.epoch - ep);
    for (const candidate of probeData.epochs) {
      const dist = Math.abs(candidate.epoch - ep);
      if (dist < bestDist) {
        best = candidate;
        bestDist = dist;
      }
    }
    return best;
  }, [mode, probeData, step]);

  const layerActivations = useMemo(() => {
    return layers.map((layer, lIdx) => {
      const stat = lIdx > 0 && layerStats && layerStats.length > 0
        ? (lIdx === layers.length - 1
            ? layerStats[layerStats.length - 1]
            : layerStats[Math.min(layerStats.length - 1, lIdx - 1)])
        : undefined;
      const recordedLayer =
        activeProbeEpoch && lIdx > 0 && activeProbeEpoch.sampleActivations.length > 0
          ? activeProbeEpoch.sampleActivations[
              lIdx === layers.length - 1
                ? activeProbeEpoch.sampleActivations.length - 1
                : Math.min(activeProbeEpoch.sampleActivations.length - 1, lIdx - 1)
            ]
          : null;

      return Array.from({ length: layer.size }, (_, nIdx) => {
        let act = 0;
        if (mode === 'Train') {
          if (recordedLayer && recordedLayer.length > 0) {
            const rawVal = recordedLayer[nIdx % recordedLayer.length];
            if (!Number.isFinite(rawVal) || Math.abs(rawVal) >= 1e6) return Infinity;
            return Math.max(0.05, Math.min(0.98, Math.abs(rawVal)));
          }
          if (stat) {
            const normGain = Math.min(0.65, 0.2 + stat.std * 0.6 + stat.norm * 0.04);
            const nodePhase = Math.sin((step * 0.25) + lIdx * 1.7 + nIdx * 1.1) * 0.5 + 0.5;
            const meanShift = Math.tanh(stat.mean * 2 + (nIdx - layer.size / 2) * 0.15) * 0.15;
            act = Math.max(0.08, Math.min(0.98, normGain * (0.65 + 0.35 * nodePhase) + meanShift));
          } else {
            act = Math.sin((step * 0.3) + lIdx * 2 + nIdx) * 0.5 + 0.5;
          }
        } else {
          const cycle = step % (layers.length * 15 + 20);
          const distance = Math.abs(cycle - lIdx * 15);
          act = Math.max(0.1, Math.exp(-Math.pow(distance, 2) / 30));
        }

        // Apply Failure Modes only when no recorded probe layer is driving real activations
        if (!recordedLayer && hyperparams.failureMode === 'Exploding Gradients' && mode === 'Train') {
          if (step > 15) return Infinity;
          act = act * Math.pow(1.5, step / 5);
        } else if (!recordedLayer && hyperparams.failureMode === 'Vanishing Gradients' && mode === 'Train') {
          act = act * Math.pow(0.5, step / 10);
        }

        return act;
      });
    });
  }, [layers, step, mode, hyperparams.failureMode, layerStats, activeProbeEpoch]);

  const getNodeCenterY = (layerSize: number, nodeIdx: number) => {
    const halfTotalHeight = layerSize * 24 - 8;
    const nodeOffset = nodeIdx * 48 + 16;
    return `calc(50% - ${halfTotalHeight}px + ${nodeOffset}px)`;
  };

  return (
    <div className="w-full min-h-full flex flex-col items-center justify-start p-4 sm:p-6 pt-12 relative bg-slate-950 pb-28">
      {/* Background Ambience */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,#1e293b,transparent_70%)] opacity-30 pointer-events-none" />

      {/* Visual Decision Boundary Floating Overlay */}
      {useCase === 'Classification' && (
        isDecisionSpaceMinimized ? (
          <button
            onClick={() => setIsDecisionSpaceMinimized(false)}
            className="absolute top-4 left-4 sm:left-6 z-30 bg-slate-900/90 hover:bg-slate-800 border border-slate-700/80 px-3 py-1.5 rounded-xl shadow-xl backdrop-blur-md flex items-center gap-2 text-xs font-mono text-slate-300 transition-all hover:scale-105 cursor-pointer"
            title="Expand 2D Decision Space"
            aria-label="Expand 2D Decision Space"
          >
            <span className="w-2 h-2 rounded-full bg-indigo-400" />
            <span>Decision Space</span>
            <Maximize2 className="w-3.5 h-3.5 text-slate-400" />
          </button>
        ) : (
          <div className="absolute top-4 left-4 sm:left-6 w-40 h-40 bg-slate-900/90 border border-slate-700/80 rounded-xl overflow-hidden shadow-2xl backdrop-blur-md flex flex-col z-20 transition-all">
            <div className="px-2.5 py-1.5 bg-slate-800/90 border-b border-slate-700 flex justify-between items-center">
              <span className="text-[11px] font-mono text-slate-300 uppercase tracking-wider font-semibold">Decision Space</span>
              <div className="flex items-center gap-1.5">
                {hyperparams.failureMode === 'Overfitting' && (
                  <span className="text-[11px] text-rose-400 font-bold">Overfit!</span>
                )}
                <button
                  onClick={() => setIsDecisionSpaceMinimized(true)}
                  className="text-slate-400 hover:text-slate-200 transition-colors p-0.5 cursor-pointer"
                  title="Minimize Decision Space"
                  aria-label="Minimize Decision Space"
                >
                  <Minimize2 className="w-3 h-3" />
                </button>
              </div>
            </div>
            <div className="relative flex-1 bg-slate-950">
              {/* Decision boundary background */}
              <motion.div 
                className="absolute inset-0 opacity-40"
                style={{
                  background: `linear-gradient(${hyperparams.failureMode === 'Overfitting' ? Math.sin(step) * 360 : 45 + Math.sin(step*0.1)*30}deg, rgba(99,102,241,1) 0%, rgba(99,102,241,0) 50%, rgba(52,211,153,0) 50%, rgba(52,211,153,1) 100%)`
                }}
              />
              {hyperparams.failureMode === 'Overfitting' && (
                <motion.div 
                  className="absolute inset-0 opacity-30 mix-blend-screen"
                  style={{
                    background: `radial-gradient(circle at ${50 + Math.sin(step*0.5)*20}% ${50 + Math.cos(step*0.3)*20}%, rgba(244,63,94,0.8) 0%, transparent 40%)`
                  }}
                />
              )}
              
              {/* Data Points */}
              <div className="absolute inset-0">
                {dataPoints.map((pt, i) => (
                  <div 
                    key={i}
                    className={`absolute w-1.5 h-1.5 rounded-full shadow-sm -translate-x-1/2 -translate-y-1/2 ${pt.isClassA ? 'bg-indigo-400' : 'bg-emerald-400'}`}
                    style={{ left: `${pt.x}%`, top: `${pt.y}%` }}
                  />
                ))}
              </div>
            </div>
          </div>
        )
      )}

      {/* Main Neural Network Architecture Canvas */}
      <div className="w-full max-w-4xl relative z-10 h-[480px] mx-auto mt-2">
        {/* Draw connections */}
        <svg className="absolute inset-0 w-full h-full pointer-events-none will-change-transform">
          <defs>
            <style>{`
              @keyframes backpropFlow {
                from { stroke-dashoffset: 0; }
                to { stroke-dashoffset: 18; }
              }
              .backprop-pulse {
                stroke-dasharray: 6 12;
                animation: backpropFlow 0.8s linear infinite;
              }
            `}</style>
          </defs>
          {layers.map((layer, lIdx) => {
            if (lIdx === layers.length - 1) return null;
            const nextLayer = layers[lIdx + 1];
            return Array.from({ length: layer.size }).map((_, sourceIdx) => (
              Array.from({ length: nextLayer.size }).map((_, targetIdx) => {
                const x1 = `${(lIdx / (layers.length - 1)) * 100}%`;
                const y1 = getNodeCenterY(layer.size, sourceIdx);
                const x2 = `${((lIdx + 1) / (layers.length - 1)) * 100}%`;
                const y2 = getNodeCenterY(nextLayer.size, targetIdx);
                const act1 = layerActivations[lIdx]?.[sourceIdx] ?? 0;
                const act2 = layerActivations[lIdx + 1]?.[targetIdx] ?? 0;
                const opacity = (hyperparams.failureMode === 'Exploding Gradients' && step > 15) ? 1 : Math.max(0.1, act1 * act2 * 0.5);
                const isFirstWeight = lIdx === 0 && sourceIdx === 0 && targetIdx === 0;

                return (
                  <g key={`${lIdx}-${sourceIdx}-${targetIdx}`} id={isFirstWeight ? "tour-weight" : undefined}>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={mode === 'Train' ? "rgba(99, 102, 241, 0.4)" : "rgba(99, 102, 241, 1)"}
                      strokeWidth={opacity * 3}
                      opacity={opacity}
                      style={{ transition: 'opacity 0.2s ease, stroke-width 0.2s ease' }}
                    />
                    {mode === 'Train' && (
                      <line
                        x1={x2}
                        y1={y2}
                        x2={x1}
                        y2={y1}
                        className="backprop-pulse"
                        stroke="rgba(244, 63, 94, 0.8)"
                        strokeWidth={Math.max(1, opacity * 3)}
                        opacity={opacity}
                      />
                    )}
                  </g>
                );
              })
            ));
          })}
        </svg>

        {/* Live Probes for Sandbox Diagnostics (from recorded layerStats) */}
        {hyperparams.failureMode === 'Vanishing Gradients' && mode === 'Train' && layerStats && layerStats.length > 0 && (() => {
          const first = layerStats[0];
          const last = layerStats[layerStats.length - 1];
          const fmt = (v?: number) => {
            if (v === undefined || !Number.isFinite(v)) return '?';
            if (v === 0) return '0';
            const abs = Math.abs(v);
            return abs < 1e-3 || abs >= 1e3 ? v.toExponential(2) : v.toFixed(4);
          };
          return (
            <div className="absolute bottom-2 left-2 right-2 flex justify-between pointer-events-none z-10">
              <div className="bg-slate-900/90 border border-rose-500/50 rounded-lg p-2 shadow-lg">
                <span className="text-xs font-bold text-rose-400 font-mono block mb-1">{first.name.toUpperCase()} GRADIENT</span>
                <span className="text-xs text-slate-200 font-mono tabular-nums">{step > 0 ? fmt(first.gradNorm) : '?'}</span>
              </div>
              <div className="bg-slate-900/90 border border-emerald-500/50 rounded-lg p-2 shadow-lg">
                <span className="text-xs font-bold text-emerald-400 font-mono block mb-1">{last.name.toUpperCase()} GRADIENT</span>
                <span className="text-xs text-slate-200 font-mono tabular-nums">{step > 0 ? fmt(last.gradNorm) : '?'}</span>
              </div>
            </div>
          );
        })()}
        
        {hyperparams.failureMode === 'Exploding Gradients' && mode === 'Train' && layerStats && layerStats.length > 0 && (() => {
          const first = layerStats[0];
          const fmt = (v?: number) => {
            if (v === undefined || !Number.isFinite(v)) return step > 0 ? 'NaN' : '?';
            if (v === 0) return '0';
            const abs = Math.abs(v);
            return abs < 1e-3 || abs >= 1e3 ? v.toExponential(2) : v.toFixed(3);
          };
          return (
            <div className="absolute bottom-2 right-2 pointer-events-none z-10">
              <div className="bg-slate-900/90 border border-rose-500/50 rounded-lg p-2 shadow-lg">
                <span className="text-xs font-bold text-rose-400 font-mono block mb-1">{first.name.toUpperCase()} ?W? / ???</span>
                <span className="text-xs text-slate-200 font-mono tabular-nums">
                  {fmt(first.norm)} / {step > 0 ? fmt(first.gradNorm) : '?'}
                </span>
              </div>
            </div>
          );
        })()}

        {/* Layers & Neurons */}
        {layers.map((layer, lIdx) => (
          <div 
            key={layer.id} 
            className="absolute top-0 bottom-0 flex flex-col items-center justify-center w-8 z-10 hover:z-50"
            style={{ 
              left: `${(lIdx / (layers.length - 1)) * 100}%`,
              transform: 'translateX(-50%)'
            }}
          >
            {lIdx === 0 && (
              <div id="tour-layer-gap" className="absolute top-1/4 bottom-1/4 w-[150px] -right-[150px] pointer-events-none" />
            )}
            <div className="absolute -top-8 left-1/2 -translate-x-1/2">
              <LayerTooltip
                label={layer.label}
                description={getArchitectureTooltip('StandardNN', layer.label)}
                position={lIdx === 0 ? 'left' : lIdx === layers.length - 1 ? 'right' : 'center'}
                onAskTutor={
                  onAskTutor
                    ? () =>
                        onAskTutor(
                          `Explain the "${layer.label}" layer (${layer.size} neurons) in this Standard NN at step ${step} (mode: ${mode}, failureMode: "${hyperparams.failureMode}"). What computation happens here?`
                        )
                    : undefined
                }
              />
            </div>
            
            <div className="flex flex-col items-center justify-center w-full gap-4 relative">
              {Array.from({ length: layer.size }).map((_, nIdx) => {
                const act = layerActivations[lIdx]?.[nIdx] ?? 0;
                const isOutput = lIdx === layers.length - 1;
                const bias = Math.sin(lIdx * 10 + nIdx) * 0.5;
                const isNaN = act === Infinity;
                const isFirstNeuron = lIdx === 0 && nIdx === 0;
                const isInspected = inspectedNode?.lIdx === lIdx && inspectedNode?.nIdx === nIdx;

                const borderColor = isNaN 
                  ? '#f43f5e' 
                  : isInspected 
                  ? '#818cf8' 
                  : isOutput 
                  ? `rgba(52, 211, 153, ${act})` 
                  : `rgba(99, 102, 241, ${act})`;

                const glowShadow = isNaN 
                  ? '0 0 16px rgba(244, 63, 94, 0.8)' 
                  : isInspected 
                  ? '0 0 16px rgba(129, 140, 248, 0.6)' 
                  : act > 0.5 
                  ? `0 0 12px ${isOutput ? 'rgba(52, 211, 153, 0.4)' : 'rgba(99, 102, 241, 0.4)'}` 
                  : 'none';

                return (
                  <div
                    key={nIdx}
                    id={isFirstNeuron ? "tour-neuron" : undefined}
                    onClick={() => {
                      setInspectedNode(prev => 
                        prev?.lIdx === lIdx && prev?.nIdx === nIdx 
                          ? null 
                          : { lIdx, nIdx, act: isNaN ? NaN : act, bias }
                      );
                    }}
                    className="w-8 h-8 rounded-full border-2 bg-slate-900 relative z-20 flex items-center justify-center overflow-hidden shrink-0 group hover:z-50 cursor-pointer hover:border-indigo-400 transition-colors duration-200"
                    style={{
                      borderColor,
                      boxShadow: glowShadow
                    }}
                  >
                    <div 
                      className="absolute inset-0 transition-opacity duration-200"
                      style={{
                        backgroundColor: isNaN ? '#f43f5e' : (isOutput ? '#34d399' : '#6366f1'),
                        opacity: isNaN ? 1 : act * 0.8
                      }}
                    />
                    {isNaN ? (
                      <span className="text-[10px] font-mono text-white mix-blend-difference relative z-30 hover:z-50 font-bold">NaN</span>
                    ) : isOutput && (
                      <span className="text-[10px] font-mono text-white mix-blend-difference relative z-30 hover:z-50">
                        {act.toFixed(2)}
                      </span>
                    )}
                    
                    {/* Interactive Node Tooltip */}
                    <div className={`absolute ${isOutput ? 'right-full mr-3' : 'left-full ml-3'} top-1/2 -translate-y-1/2 px-2.5 py-1.5 bg-slate-800 border border-slate-600 rounded-lg shadow-xl opacity-0 group-hover:opacity-100 pointer-events-none transition-opacity z-50 whitespace-nowrap`}>
                      <div className="text-[11px] text-slate-300 font-mono flex flex-col gap-1">
                        <div className="flex justify-between gap-4">
                          <span>Value:</span>
                          <span className={isNaN ? "text-rose-400 font-bold" : (isOutput ? "text-emerald-300" : "text-indigo-300")}>{isNaN ? 'NaN' : act.toFixed(4)}</span>
                        </div>
                        <div className="flex justify-between gap-4">
                          <span>Bias:</span>
                          <span className="text-amber-300">{bias.toFixed(4)}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      {/* Node Inspection Modal */}
      {inspectedNode && (
        <div className="absolute bottom-6 right-6 w-64 bg-slate-900/95 border border-indigo-500/40 rounded-xl shadow-2xl backdrop-blur-xl z-50 overflow-hidden animate-in fade-in slide-in-from-bottom-4">
          <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-slate-800 bg-slate-800/50">
            <h3 className="text-xs font-medium text-slate-200 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-indigo-500" />
              Neuron Inspection
            </h3>
            <button 
              onClick={() => setInspectedNode(null)}
              className="text-slate-400 hover:text-slate-200 transition-colors p-0.5 cursor-pointer"
              aria-label="Close inspection"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          
          <div className="p-3.5 space-y-3">
            <div className="space-y-1">
              <div className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold">Location</div>
              <div className="text-xs font-mono text-indigo-300">
                Layer {inspectedNode.lIdx + 1}, Neuron {inspectedNode.nIdx + 1}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold">Mathematics</div>
              <div className="bg-slate-950 rounded-md p-3 font-mono text-[11px] space-y-2">
                <div className="flex justify-between text-slate-300">
                  <span>z = ∑(w·x) + b</span>
                  <span className="text-slate-400">Summation</span>
                </div>
                <div className="flex justify-between text-slate-300 border-t border-slate-800 pt-2">
                  <span>a = σ(z)</span>
                  <span className="text-slate-400">Activation</span>
                </div>
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold">Current State</div>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <div className="bg-slate-950 rounded border border-slate-800 p-2 flex flex-col gap-1">
                  <span className="text-slate-400 text-[11px]">Bias (b)</span>
                  <span className="text-amber-400 font-semibold">{inspectedNode.bias.toFixed(4)}</span>
                </div>
                <div className="bg-slate-950 rounded border border-slate-800 p-2 flex flex-col gap-1">
                  <span className="text-slate-400 text-[11px]">Output (a)</span>
                  <span className="text-emerald-400 font-semibold">{Number.isNaN(inspectedNode.act) ? 'NaN' : inspectedNode.act.toFixed(4)}</span>
                </div>
                {(() => {
                  const stat = getLayerStatForIndex(inspectedNode.lIdx);
                  if (!stat) return null;
                  return (
                    <>
                      <div className="bg-slate-950 rounded border border-slate-800 p-2 flex flex-col gap-1">
                        <span className="text-slate-400 text-xs">Layer ?W?</span>
                        <span className="text-indigo-300 font-semibold">{stat.norm.toFixed(3)}</span>
                      </div>
                      <div className="bg-slate-950 rounded border border-slate-800 p-2 flex flex-col gap-1">
                        <span className="text-slate-400 text-xs">Grad ??W?</span>
                        <span className="text-rose-300 font-semibold">
                          {stat.gradNorm !== undefined
                            ? stat.gradNorm !== 0 && (Math.abs(stat.gradNorm) < 1e-3 || Math.abs(stat.gradNorm) >= 1e3)
                              ? stat.gradNorm.toExponential(1)
                              : stat.gradNorm.toFixed(4)
                            : '?'}
                        </span>
                      </div>
                    </>
                  );
                })()}
              </div>
            </div>
            
            {onAskTutor && (
              <button
                onClick={() =>
                  onAskTutor(
                    `Explain Neuron ${inspectedNode.nIdx + 1} in Layer ${inspectedNode.lIdx + 1} (${layers[inspectedNode.lIdx]?.label}). Its current activation is ${Number.isNaN(inspectedNode.act) ? 'NaN' : inspectedNode.act.toFixed(4)} and bias is ${inspectedNode.bias.toFixed(4)}.`
                  )
                }
                className="w-full py-1.5 px-3 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-xs font-semibold text-indigo-200 flex items-center justify-center gap-1.5 transition-colors cursor-pointer"
              >
                <MessageSquare className="w-3.5 h-3.5 text-indigo-400" />
                <span>Explain this neuron</span>
              </button>
            )}

            <div className="pt-2 border-t border-slate-800">
              <p className="text-[11px] text-slate-400 leading-relaxed">
                This neuron takes inputs from the previous layer, multiplies them by weights, adds a bias, and passes the result through an activation function to determine its output.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
