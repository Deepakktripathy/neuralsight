import React, { useState, useMemo } from 'react';
import { motion } from 'motion/react';
import { Hyperparameters, Mode, UseCase, DataSource } from '../../types';
import { LayerTooltip } from '../LayerTooltip';
import { GANSampleRenderer } from './GANSampleRenderer';
import type { MetricPoint } from '../MetricsChart';
import type { GANProbeData } from '../../lib/traceStore';
import { TICKS_PER_EPOCH } from '../../lib/traceConfig';
import { Shuffle, Sliders, Eye, Grid3X3, Sparkles, Scale, MessageSquare } from 'lucide-react';

interface GANVisualizerProps {
  hyperparams: Hyperparameters;
  step: number;
  mode: Mode;
  useCase?: UseCase;
  dataSource?: DataSource;
  latestMetrics?: MetricPoint;
  probeData?: GANProbeData | null;
  onAskTutor?: (prompt: string) => void;
}

const formatGanLoss = (v: number): string => {
  if (!Number.isFinite(v)) return 'NaN';
  if (Math.abs(v) >= 1000) return v.toExponential(2);
  return v.toFixed(3);
};

// Deterministic pseudo-random helper
const seededRandom = (seed: number) => {
  const x = Math.sin(seed * 12.9898 + 33.1) * 43758.5453;
  return x - Math.floor(x);
};

export const GANVisualizer: React.FC<GANVisualizerProps> = ({
  hyperparams,
  step,
  mode,
  dataSource = 'Celebrity Faces (CelebA)',
  latestMetrics,
  probeData,
  onAskTutor,
}) => {
  const isModeCollapse = mode === 'Train' && hyperparams.failureMode === 'Mode Collapse';

  const activeProbeEpoch = useMemo(() => {
    if (mode !== 'Train' || !probeData || !probeData.epochs.length) return null;
    const ep = Math.floor(step / TICKS_PER_EPOCH);
    let best = probeData.epochs[0];
    for (const candidate of probeData.epochs) {
      if (candidate.epoch <= ep) {
        best = candidate;
      } else {
        break;
      }
    }
    return best;
  }, [mode, probeData, step]);

  // Interactive state for Latent Walk & View Mode
  const [interactiveLatent, setInteractiveLatent] = useState<number[]>([0.2, -0.5, 0.8, -0.1, 0.4, -0.3, 0.6, -0.7]);
  const [viewMode, setViewMode] = useState<'single' | 'batch' | 'walk'>('single');
  const [interpolationAlpha, setInterpolationAlpha] = useState<number>(0.5);
  const [latentSeedA, setLatentSeedA] = useState<number>(10);
  const [latentSeedB, setLatentSeedB] = useState<number>(50);

  // Active latent vector in standard training vs Latent Walk
  const latentVector = useMemo(() => {
    if (viewMode === 'walk' || mode === 'Inference') {
      // Interpolate between vector A and B based on slider
      return interactiveLatent.map((_, i) => {
        const vA = (seededRandom(latentSeedA + i) * 2 - 1);
        const vB = (seededRandom(latentSeedB + i) * 2 - 1);
        return Number((vA * (1 - interpolationAlpha) + vB * interpolationAlpha).toFixed(2));
      });
    }
    // Values cycle deterministically with training step
    return Array.from({ length: 8 }).map((_, i) => {
      const base = seededRandom(step * 10 + i * 3);
      return Number((base * 2 - 1).toFixed(2));
    });
  }, [viewMode, mode, step, interactiveLatent, interpolationAlpha, latentSeedA, latentSeedB]);

  // Reshuffle seeds
  const handleRandomizeLatent = () => {
    setLatentSeedA(Math.floor(Math.random() * 1000));
    setLatentSeedB(Math.floor(Math.random() * 1000));
    setInteractiveLatent(Array.from({ length: 8 }).map(() => Number((Math.random() * 2 - 1).toFixed(2))));
  };

  // Adversarial game dynamics derived from recorded probe / trace metrics
  const gameStats = useMemo(() => {
    const clamp01 = (n: number) => Math.max(0, Math.min(1, n));

    if (mode === 'Train' && activeProbeEpoch) {
      const probReal = clamp01(
        Number.isFinite(activeProbeEpoch.dRealAcc) ? activeProbeEpoch.dRealAcc : 0.5
      );
      const validScores = Array.isArray(activeProbeEpoch.dScores)
        ? activeProbeEpoch.dScores.filter((s) => Number.isFinite(s))
        : [];
      const probFake = clamp01(
        validScores.length > 0
          ? validScores.reduce((a, b) => a + b, 0) / validScores.length
          : Number.isFinite(activeProbeEpoch.dFakeAcc)
          ? activeProbeEpoch.dFakeAcc
          : 0.5
      );
      const lossG = Number.isFinite(activeProbeEpoch.gLoss) ? activeProbeEpoch.gLoss : 0.693;
      const lossD = Number.isFinite(activeProbeEpoch.dLoss) ? activeProbeEpoch.dLoss : 0.693;
      const equilibriumBalance = Math.max(5, Math.min(95, Math.round(50 + (probReal - probFake) * 50)));

      return {
        probReal,
        probFake,
        lossG,
        lossD,
        equilibriumBalance,
        diversityScore: Math.round(25 + Math.abs(probReal - probFake) * 70),
        gradientGNorm: Number(Math.min(1, Math.abs(lossG) / 4 + Math.abs(probReal - probFake) * 0.5).toFixed(3)),
      };
    }

    if (mode === 'Train' && latestMetrics) {
      const probFake = clamp01(
        typeof latestMetrics.accuracy === 'number' && Number.isFinite(latestMetrics.accuracy)
          ? latestMetrics.accuracy
          : 0.5
      );
      const probReal = clamp01(
        typeof latestMetrics.valAccuracy === 'number' && Number.isFinite(latestMetrics.valAccuracy)
          ? latestMetrics.valAccuracy
          : 0.5
      );
      const lossG = Number.isFinite(latestMetrics.loss) ? latestMetrics.loss : 0.693;
      const lossD =
        typeof latestMetrics.valLoss === 'number' && Number.isFinite(latestMetrics.valLoss)
          ? latestMetrics.valLoss
          : 0.693;
      const equilibriumBalance = Math.max(5, Math.min(95, Math.round(50 + (probReal - probFake) * 50)));

      return {
        probReal,
        probFake,
        lossG,
        lossD,
        equilibriumBalance,
        diversityScore: Math.round(25 + Math.abs(probReal - probFake) * 70),
        gradientGNorm: Number(Math.min(1, Math.abs(lossG) / 4 + Math.abs(probReal - probFake) * 0.5).toFixed(3)),
      };
    }

    return {
      probReal: 0.5,
      probFake: 0.5,
      lossG: 0.693,
      lossD: 0.693,
      equilibriumBalance: 50,
      diversityScore: 85,
      gradientGNorm: 0.25,
    };
  }, [mode, activeProbeEpoch, latestMetrics]);

  // Which training phase is happening at this step (4-phase cycle)
  const trainingCyclePhase = step % 2 === 0 ? 'D_STEP' : 'G_STEP';

  return (
    <div className="w-full min-h-full flex flex-col p-3 sm:p-5 relative bg-slate-950 text-slate-100 pb-36">
      
      {/* Top Header & Context Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4 pb-3 border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="px-2.5 py-1 rounded-md bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 font-mono text-xs flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            <span className="font-semibold">GAN</span>
          </div>
          <span className="text-xs text-slate-400 font-mono hidden sm:inline">
            Minimax: <span className="text-slate-300">G(z) vs D(x)</span>
          </span>
        </div>

        {/* View Controls & Toggles */}
        <div className="flex items-center gap-2">
          <div className="flex items-center bg-slate-900 border border-slate-800 rounded-lg p-0.5">
            <button
              onClick={() => setViewMode('single')}
              className={`px-2.5 py-1 rounded text-xs font-medium transition-colors flex items-center gap-1 cursor-pointer ${
                viewMode === 'single' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Detailed single sample view"
            >
              <Eye className="w-3 h-3" /> Single
            </button>
            <button
              onClick={() => setViewMode('batch')}
              className={`px-2.5 py-1 rounded text-xs font-medium transition-colors flex items-center gap-1 cursor-pointer ${
                viewMode === 'batch' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Batch diversity grid (inspect for mode collapse)"
            >
              <Grid3X3 className="w-3 h-3" /> Batch Grid
            </button>
            <button
              onClick={() => setViewMode('walk')}
              className={`px-2.5 py-1 rounded text-xs font-medium transition-colors flex items-center gap-1 cursor-pointer ${
                viewMode === 'walk' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Interpolate smoothly between latent seeds"
            >
              <Sliders className="w-3 h-3" /> Latent Walk
            </button>
          </div>

          {viewMode === 'walk' && (
            <button
              onClick={handleRandomizeLatent}
              className="px-2.5 py-1 rounded-lg bg-indigo-600/20 border border-indigo-500/40 text-indigo-300 hover:bg-indigo-600 hover:text-white transition-colors text-xs font-medium flex items-center gap-1.5 shadow-sm cursor-pointer"
            >
              <Shuffle className="w-3.5 h-3.5" /> Randomize Seed
            </button>
          )}

          {onAskTutor && (
            <button
              type="button"
              onClick={() =>
                onAskTutor(
                  `Explain this GAN training state at step ${step}: Generator loss L_G = ${formatGanLoss(gameStats.lossG)}, Discriminator loss L_D = ${formatGanLoss(gameStats.lossD)}, D(x_real) = ${(gameStats.probReal * 100).toFixed(1)}%, D(G(z)_fake) = ${(gameStats.probFake * 100).toFixed(1)}%, and failureMode = "${hyperparams.failureMode}". What should move toward Nash equilibrium (50/50)?`
                )
              }
              className="px-2.5 py-1.5 rounded-lg bg-indigo-500/15 hover:bg-indigo-500/25 border border-indigo-500/35 text-xs font-medium text-indigo-200 transition-colors flex items-center gap-1.5 cursor-pointer"
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span>Explain this</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Adversarial Pipeline Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        
        {/* Left Col (Generator Network G): Latent vector -> Transposed Conv -> Fake Output */}
        <div
          id="tour-gan-generator"
          className="lg:col-span-6 bg-slate-900/60 border border-indigo-500/30 rounded-2xl p-4 flex flex-col justify-between shadow-xl relative backdrop-blur-sm"
        >
          {/* Header (AUDIT-10: Zero-Pill Discipline) */}
          <div className="flex items-center justify-between mb-2 border-b border-slate-800/80 pb-2">
            <div className="flex items-center gap-2 font-mono flex-wrap">
              <h3 className="text-xs font-bold uppercase tracking-wider text-indigo-300">
                01. Generator G(z; θ_g)
              </h3>
              <span className="text-slate-600">·</span>
              <span className="text-[11px] text-slate-400 font-normal">
                z ~ N(0, I) → 8×8 Map
              </span>
              <LayerTooltip
                label="Generator"
                description="Learns a mapping from a low-dimensional continuous latent distribution z ~ N(0, I) to high-dimensional realistic data samples using Transposed Convolutions."
                position="right"
                onAskTutor={
                  onAskTutor
                    ? () =>
                        onAskTutor(
                          `Explain the GAN Generator G(z) architecture (Latent z -> ConvT -> RGB) at step ${step} where L_G = ${formatGanLoss(gameStats.lossG)} and failureMode = "${hyperparams.failureMode}".`
                        )
                    : undefined
                }
              />
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              Loss L_G: <span className="text-indigo-400 font-bold">{formatGanLoss(gameStats.lossG)}</span>
            </div>
          </div>

          {/* Generator Sub-Components Pipeline (AUDIT-09: Direct Hairline Dividers, Zero Nested Boxes) */}
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-4 sm:gap-0 sm:divide-x sm:divide-slate-800/70 items-center py-2">
            
            {/* Latent Vector Stage (4 cols) */}
            <div id="tour-gan-latent" className="sm:col-span-4 flex flex-col items-center gap-1.5 sm:pr-3 w-full">
              <div className="flex items-center justify-between w-full max-w-[140px] text-[11px] font-mono text-slate-400">
                <span>Latent z ~ N(0, I)</span>
              </div>

              {/* In Latent Walk: Show Sliders & Interpolator */}
              {viewMode === 'walk' ? (
                <div className="w-full max-w-[150px] p-2 bg-slate-950/70 rounded-xl border border-slate-800/80 flex flex-col gap-2">
                  <div className="flex items-center justify-between text-[11px] text-slate-300 font-medium">
                    <span className="flex items-center gap-1"><Sliders className="w-3 h-3 text-indigo-400" /> Morph</span>
                    <span className="font-mono text-indigo-400">{Math.round(interpolationAlpha * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.02"
                    aria-label="Latent space interpolation morph"
                    value={interpolationAlpha}
                    onChange={(e) => setInterpolationAlpha(parseFloat(e.target.value))}
                    className="w-full h-1.5 accent-indigo-500 bg-slate-800 rounded-lg cursor-pointer"
                  />
                  <div className="flex justify-between text-[11px] text-slate-400 font-mono">
                    <span>A ({latentSeedA})</span>
                    <span>B ({latentSeedB})</span>
                  </div>

                  <div className="pt-1.5 border-t border-slate-800/80 grid grid-cols-2 gap-1">
                    {latentVector.slice(0, 4).map((val, idx) => (
                      <div key={idx} className="flex flex-col text-[11px] font-mono text-slate-400">
                        <span>z[{idx}]: <span className="text-slate-200">{val}</span></span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                /* In Single / Batch: Clean Latent Matrix */
                <div className="grid grid-cols-4 gap-1 p-1.5 bg-slate-950/70 rounded-xl border border-slate-800/80">
                  {latentVector.map((val, i) => (
                    <motion.div
                      key={i}
                      className="w-6 h-6 rounded-md bg-indigo-500/20 border border-indigo-500/40 flex items-center justify-center text-[8px] font-mono text-indigo-300"
                      animate={{
                        borderColor: trainingCyclePhase === 'G_STEP' ? 'rgba(99, 102, 241, 0.9)' : 'rgba(99, 102, 241, 0.3)',
                        backgroundColor: `rgba(99, 102, 241, ${Math.max(0.1, (val + 1) * 0.25)})`
                      }}
                      transition={{ duration: 0.3 }}
                      title={`z[${i}] = ${val}`}
                    >
                      {val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                    </motion.div>
                  ))}
                </div>
              )}
            </div>

            {/* Transposed Convolutions / Upsampling Architecture Graphic (4 cols) */}
            <div className="sm:col-span-4 flex items-center justify-center gap-1.5 text-slate-500 sm:px-3 py-1 sm:py-0 w-full">
              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">Dense</div>
                <div className="w-9 h-14 bg-indigo-500/20 border border-indigo-500/40 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-indigo-300 text-center px-0.5">
                  4x4<br/>64ch
                </div>
              </div>

              <div className="w-2.5 h-0.5 bg-indigo-500/40" />

              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">ConvT</div>
                <div className="w-11 h-18 bg-indigo-500/25 border border-indigo-500/50 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-indigo-200 text-center px-0.5">
                  8x8<br/>32ch
                </div>
              </div>

              <div className="w-2.5 h-0.5 bg-indigo-500/40" />

              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">Tanh</div>
                <div className="w-12 h-22 bg-indigo-500/30 border border-indigo-500/60 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-indigo-100 text-center px-0.5">
                  12x12<br/>RGB
                </div>
              </div>
            </div>

            {/* Generated Fake Sample Output (4 cols) — automatically expands to 4 seeds on Mode Collapse */}
            <div id="tour-gan-output" className="sm:col-span-4 flex flex-col items-center sm:pl-3 w-full">
              {isModeCollapse && viewMode === 'single' ? (
                <div className="flex flex-col items-center gap-1.5">
                  <span className="text-[11px] font-mono text-rose-400 font-semibold">4 Seeds · Collapsed</span>
                  <div className="grid grid-cols-2 gap-1.5 p-1 bg-slate-950/70 rounded-xl border border-rose-500/40">
                    {[0, 1, 2, 3].map((seed) => (
                      <GANSampleRenderer
                        key={seed}
                        dataSource={dataSource}
                        step={step}
                        failureMode={hyperparams.failureMode}
                        latentVector={latentVector}
                        seedOffset={seed}
                        isReal={false}
                        size="sm"
                        showPixelInspector={false}
                        recordedSample={mode === 'Train' ? activeProbeEpoch?.samples?.[seed] : undefined}
                      />
                    ))}
                  </div>
                </div>
              ) : viewMode !== 'batch' ? (
                <GANSampleRenderer
                  dataSource={dataSource}
                  step={step}
                  failureMode={hyperparams.failureMode}
                  latentVector={latentVector}
                  seedOffset={0}
                  isReal={false}
                  size="md"
                  label="Generated Fake G(z)"
                  recordedSample={viewMode === 'single' && mode === 'Train' ? activeProbeEpoch?.samples?.[0] : undefined}
                />
              ) : (
                <div className="flex flex-col items-center gap-1">
                  <span className="text-[11px] font-mono text-slate-400">Batch (4 Seeds)</span>
                  <div className="grid grid-cols-2 gap-1.5 p-1 bg-slate-950/70 rounded-xl border border-indigo-500/30">
                    {[0, 1, 2, 3].map((seed) => (
                      <GANSampleRenderer
                        key={seed}
                        dataSource={dataSource}
                        step={step}
                        failureMode={hyperparams.failureMode}
                        latentVector={latentVector}
                        seedOffset={seed}
                        isReal={false}
                        size="sm"
                        showPixelInspector={false}
                        recordedSample={mode === 'Train' ? activeProbeEpoch?.samples?.[seed] : undefined}
                      />
                    ))}
                  </div>
                </div>
              )}
            </div>

          </div>

          {/* Generator Footer Details */}
          <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>Activation: <strong className="text-indigo-300">ReLU + Tanh</strong></span>
            <span>Gradient Flow ∇_G: <strong className="text-indigo-300">{gameStats.gradientGNorm}</strong></span>
          </div>
        </div>

        {/* Right Col (Discriminator Network D): Real x & Fake G(z) -> Conv2D -> Real/Fake Probability */}
        <div
          id="tour-gan-discriminator"
          className="lg:col-span-6 bg-slate-900/60 border border-emerald-500/30 rounded-2xl p-4 flex flex-col justify-between shadow-xl relative backdrop-blur-sm"
        >
          {/* Header (AUDIT-10: Zero-Pill Discipline) */}
          <div className="flex items-center justify-between mb-2 border-b border-slate-800/80 pb-2">
            <div className="flex items-center gap-2 font-mono flex-wrap">
              <h3 className="text-xs font-bold uppercase tracking-wider text-emerald-300">
                02. Discriminator D(x; θ_d)
              </h3>
              <span className="text-slate-600">·</span>
              <span className="text-[11px] text-slate-400 font-normal">
                Conv2D → P(Real)
              </span>
              <LayerTooltip
                label="Discriminator"
                description="Acts as a classifier that inspects input images (both ground truth real samples and generated fakes) and outputs the scalar probability P(Real)."
                position="left"
                onAskTutor={
                  onAskTutor
                    ? () =>
                        onAskTutor(
                          `Explain the GAN Discriminator D(x) at step ${step}: D(x_real) = ${(gameStats.probReal * 100).toFixed(1)}%, D(G(z)_fake) = ${(gameStats.probFake * 100).toFixed(1)}%, L_D = ${formatGanLoss(gameStats.lossD)}.`
                        )
                    : undefined
                }
              />
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              Loss L_D: <span className="text-emerald-400 font-bold">{formatGanLoss(gameStats.lossD)}</span>
            </div>
          </div>

          {/* Discriminator Sub-Components Pipeline (AUDIT-09: Direct Hairline Dividers, Unified Score Panel) */}
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-4 sm:gap-0 sm:divide-x sm:divide-slate-800/70 items-center my-auto py-2">
            
            {/* Real Data Stream (4 cols) */}
            <div className="sm:col-span-4 flex flex-col items-center gap-2 sm:pr-3 w-full">
              <GANSampleRenderer
                dataSource={dataSource}
                step={step}
                failureMode={hyperparams.failureMode}
                latentVector={latentVector}
                seedOffset={step % 4}
                isReal={true}
                size="md"
                label="Real Data x ~ p_data"
              />
            </div>

            {/* Discriminator Downsampling Convolutions (4 cols) */}
            <div className="sm:col-span-4 flex items-center justify-center gap-1.5 text-slate-400 sm:px-3 py-1 sm:py-0 w-full">
              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">Conv2D</div>
                <div className="w-12 h-22 bg-emerald-500/20 border border-emerald-500/40 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-emerald-300 text-center px-0.5">
                  6x6<br/>32ch
                </div>
              </div>

              <div className="w-2.5 h-0.5 bg-emerald-500/40" />

              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">Conv2D</div>
                <div className="w-11 h-18 bg-emerald-500/25 border border-emerald-500/50 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-emerald-200 text-center px-0.5">
                  3x3<br/>64ch
                </div>
              </div>

              <div className="w-2.5 h-0.5 bg-emerald-500/40" />

              <div className="flex flex-col items-center gap-1">
                <div className="text-[11px] font-mono text-slate-400">Sigmoid</div>
                <div className="w-9 h-14 bg-emerald-500/30 border border-emerald-500/60 rounded-lg flex flex-col items-center justify-center text-[10px] font-mono text-emerald-100 text-center px-0.5 font-semibold">
                  D(x)<br/>[0, 1]
                </div>
              </div>
            </div>

            {/* Discriminator Unified Prediction Panel */}
            <div className="sm:col-span-4 flex flex-col gap-2.5 sm:pl-3 w-full">
              <div className="p-2.5 bg-slate-950/70 rounded-xl border border-slate-800/80 flex flex-col gap-2.5">
                <div className="flex flex-col gap-1">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-slate-400">D(x_real)</span>
                    <span className="text-emerald-400 font-bold">{(gameStats.probReal * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-emerald-400 transition-all duration-300"
                      style={{ width: `${gameStats.probReal * 100}%` }}
                    />
                  </div>
                  <span className="text-[11px] text-emerald-300/80 font-mono text-right">Target: 100% (Real)</span>
                </div>

                <div className="h-px bg-slate-800/80" />

                <div className="flex flex-col gap-1">
                  <div className="flex justify-between text-[11px] font-mono">
                    <span className="text-slate-400">D(G(z)_fake)</span>
                    <span className="text-rose-400 font-bold">{(gameStats.probFake * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-rose-400 transition-all duration-300"
                      style={{ width: `${gameStats.probFake * 100}%` }}
                    />
                  </div>
                  <span className="text-[11px] text-rose-300/80 font-mono text-right">
                    Target: 0% D | 100% G
                  </span>
                </div>
              </div>
            </div>

          </div>

          {/* Discriminator Footer Details */}
          <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>Activation: <strong className="text-emerald-300">LeakyReLU(0.2) + Sigmoid</strong></span>
            <span>Target Distribution: <strong className="text-slate-200">{dataSource}</strong></span>
          </div>
        </div>

      </div>

      {/* Minimax Game & Nash Equilibrium Arena Bar */}
      <div
        id="tour-gan-minimax"
        className="mt-4 bg-slate-900/90 border border-slate-800 rounded-2xl p-3.5 shadow-xl backdrop-blur-md"
      >
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 mb-2.5">
          <div className="flex items-center gap-2">
            <Scale className="w-4 h-4 text-amber-400" />
            <h4 className="text-xs font-bold text-slate-200 font-mono uppercase tracking-wider">
              Minimax Game Objective & Nash Equilibrium
            </h4>
          </div>

          <div className="text-[11px] font-mono text-slate-400 flex flex-wrap items-center gap-2 sm:gap-3">
            <span>Formula: <code className="text-amber-300 font-semibold">min_G max_D V(D, G)</code></span>
            <span className="text-slate-600 hidden sm:inline">|</span>
            <span>Ideal Balance: <strong className="text-emerald-400">D(x) = D(G(z)) = 0.50</strong></span>
          </div>
        </div>

        {/* Tug-of-war Bar */}
        <div className="space-y-2">
          <div className="flex justify-between items-center text-[11px] font-mono px-1">
            <span className="text-indigo-400 font-medium flex items-center gap-1">
              <span>Generator Fools D</span>
              <span className="text-indigo-300/80 font-mono">(D(G(z)) → 1.0)</span>
            </span>
            <span className="text-amber-400 font-bold bg-amber-400/10 px-2.5 py-0.5 rounded border border-amber-400/30 text-[11px] tracking-wide">
              Nash Equilibrium (50/50)
            </span>
            <span className="text-emerald-400 font-medium flex items-center gap-1">
              <span>Discriminator Catches Fakes</span>
              <span className="text-emerald-300/80 font-mono">(D(x) → 1.0)</span>
            </span>
          </div>

          <div className="relative h-5 w-full bg-slate-950 rounded-full overflow-hidden border border-slate-700/80 shadow-inner">
            <div className="absolute top-0 bottom-0 left-1/2 w-0.5 -translate-x-1/2 bg-amber-400 z-20 shadow-[0_0_8px_rgba(251,191,36,0.8)]" />

            <motion.div
              className="absolute top-0 bottom-0 left-0 bg-gradient-to-r from-indigo-600 via-indigo-500 to-indigo-400 flex items-center justify-start pl-2"
              animate={{ width: `${100 - gameStats.equilibriumBalance}%` }}
              transition={{ duration: 0.3 }}
            >
              {100 - gameStats.equilibriumBalance > 18 && (
                <span className="text-[11px] font-mono text-white font-bold drop-shadow">
                  G: {(100 - gameStats.equilibriumBalance).toFixed(0)}%
                </span>
              )}
            </motion.div>

            <motion.div
              className="absolute top-0 bottom-0 right-0 bg-gradient-to-l from-emerald-600 via-emerald-500 to-emerald-400 flex items-center justify-end pr-2"
              animate={{ width: `${gameStats.equilibriumBalance}%` }}
              transition={{ duration: 0.3 }}
            >
              {gameStats.equilibriumBalance > 18 && (
                <span className="text-[11px] font-mono text-white font-bold drop-shadow">
                  D: {gameStats.equilibriumBalance.toFixed(0)}%
                </span>
              )}
            </motion.div>
          </div>

          <div className="flex flex-wrap items-center justify-between text-[11px] font-mono text-slate-400 pt-0.5 px-1 gap-1">
            <span className="text-indigo-400/90">L_G = -log(D(G(z))): {formatGanLoss(gameStats.lossG)}</span>
            <span className="px-2 py-0.5 bg-slate-800/90 border border-slate-700 rounded text-slate-300 font-medium">
              Current Game Balance: {gameStats.equilibriumBalance > 60 ? 'Discriminator Winning' : gameStats.equilibriumBalance < 40 ? 'Generator Winning' : 'Near Nash Equilibrium'}
            </span>
            <span className="text-emerald-400/90">L_D = -log(D(x)) - log(1 - D(G(z))): {formatGanLoss(gameStats.lossD)}</span>
          </div>
        </div>
      </div>

    </div>
  );
};
