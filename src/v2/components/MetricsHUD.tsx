import React, { useState } from 'react';
import { Activity, Maximize2, Minimize2, AlertTriangle, ArrowUp, ArrowDown } from 'lucide-react';
import { MetricsChart } from './MetricsChart';
import { SandboxDiagnosticsPanel } from './SandboxDiagnosticsPanel';
import { Architecture, FailureMode, Mode } from '../types';
import { MetricSet, TICKS_PER_EPOCH } from '../lib/traceConfig';

interface MetricsHUDProps {
  data: { step: number; loss: number; accuracy?: number; valLoss?: number; valAccuracy?: number }[];
  isOverfitting?: boolean;
  failureMode?: FailureMode;
  architecture: Architecture;
  step: number;
  mode?: Mode;
  epochs?: number;
  metricSet?: MetricSet;
  traceStatus?: 'ok' | 'diverged' | 'early_stopped';
  traceLoadError?: boolean;
}

const EXPLODING_LOSS_THRESHOLD = 1e7;

function TrendArrow({
  current,
  previous,
  lowerIsBetter = false,
  toneOverride,
  ariaNote,
}: {
  current?: number;
  previous?: number;
  lowerIsBetter?: boolean;
  toneOverride?: 'amber' | 'rose';
  ariaNote?: string;
}) {
  if (current === undefined || previous === undefined) return null;

  if (Number.isNaN(current)) {
    return lowerIsBetter ? (
      <ArrowUp className="w-3.5 h-3.5 text-rose-400 shrink-0" aria-label="Diverging to NaN" />
    ) : (
      <ArrowDown className="w-3.5 h-3.5 text-rose-400 shrink-0" aria-label="Degrading" />
    );
  }

  if (Number.isNaN(previous)) return null;

  const diff = current - previous;
  if (Math.abs(diff) < 1e-4) return null;

  const isUp = diff > 0;
  const isImproving = lowerIsBetter ? !isUp : isUp;
  const colorClass =
    toneOverride === 'rose'
      ? 'text-rose-400'
      : toneOverride === 'amber'
      ? 'text-amber-400'
      : isImproving
      ? 'text-emerald-400'
      : 'text-rose-400';

  const label = ariaNote || (isImproving ? 'Improving' : 'Degrading');

  return isUp ? (
    <ArrowUp className={`w-3.5 h-3.5 shrink-0 ${colorClass}`} aria-label={label} />
  ) : (
    <ArrowDown className={`w-3.5 h-3.5 shrink-0 ${colorClass}`} aria-label={label} />
  );
}

export const MetricsHUD: React.FC<MetricsHUDProps> = React.memo(({
  data,
  isOverfitting,
  failureMode = 'None',
  architecture,
  step,
  mode = 'Train',
  epochs = 100,
  metricSet = 'classification',
  traceStatus,
  traceLoadError = false,
}) => {
  const [isExpanded, setIsExpanded] = useState(false);
  const isGAN = architecture === 'GAN';
  const isRL = !isGAN && metricSet === 'rl';
  const isRegression = !isGAN && !isRL && metricSet === 'regression';

  const hasData = data.length > 0;
  const latest = data[data.length - 1] || {
    step: 0,
    loss: Number.NaN,
    accuracy: undefined,
    valLoss: undefined,
    valAccuracy: undefined,
  };
  const previous = data.length >= 2 ? data[data.length - 2] : undefined;

  const hasActiveFault = failureMode !== 'None';
  const isNanDiverged = hasData && Number.isNaN(latest.loss);
  const isFiniteExploding =
    hasData && Number.isFinite(latest.loss) && Math.abs(latest.loss) >= EXPLODING_LOSS_THRESHOLD;
  const isExplodingState = isNanDiverged || isFiniteExploding;
  const isDivergedRun = traceStatus === 'diverged';
  const isOverfitState = Boolean(isOverfitting || failureMode === 'Overfitting');
  const isUnhealthyState = hasActiveFault || isExplodingState || isDivergedRun || isOverfitState;

  // Derived step & status details
  const epochLabel =
    mode === 'Train'
      ? `${isRL ? 'EPISODE' : 'EPOCH'} ${Math.min(Math.floor(step / TICKS_PER_EPOCH), epochs)} / ${epochs}`
      : `STEP ${step.toString().padStart(4, '0')}`;

  const phaseLabel = (() => {
    if (mode === 'Inference') return 'INFERENCE';
    if (isGAN) return step % 2 === 0 ? 'UPDATE D' : 'UPDATE G';
    if (isRL) return step % TICKS_PER_EPOCH < TICKS_PER_EPOCH / 2 ? 'ROLLOUT' : 'Q-UPDATE';
    return step % TICKS_PER_EPOCH < TICKS_PER_EPOCH / 2 ? 'FORWARD' : 'BACKPROP';
  })();

  const phaseColor = (() => {
    if (mode === 'Inference') return 'text-indigo-300';
    if (isGAN) return step % 2 === 0 ? 'text-emerald-400' : 'text-indigo-400';
    return step % TICKS_PER_EPOCH < TICKS_PER_EPOCH / 2 ? 'text-indigo-400' : 'text-rose-400';
  })();

  const statusDescription = (() => {
    if (mode === 'Train' && !hasData && traceLoadError) {
      return 'Recorded trace unavailable for this configuration.';
    }
    if (isNanDiverged) return 'Loss overflowed to NaN — lower the learning rate.';
    if (isFiniteExploding) return 'Loss exploding (diverging gradients) — lower the learning rate.';
    if (isOverfitState && step > 4) return 'Train drops while Validation climbs (memorizing).';
    if (step === 0) return `Ready for ${mode === 'Train' ? 'training' : 'inference'}.`;

    if (mode === 'Inference') {
      if (isGAN) return 'Sampling z ~ N(0, I) → G(z).';
      if (isRL) return 'Acting greedily from learned Q-values.';
      if (architecture === 'Transformer' || architecture === 'RNN') return 'Predicting next token.';
      if (architecture === 'CNN') return 'Scanning spatial kernels.';
      return 'Running forward pass.';
    }

    if (isGAN) {
      if (step % 4 === 0) return 'Generating fake sample G(z).';
      if (step % 4 === 1) return 'Scoring fake sample D(G(z)).';
      if (step % 4 === 2) return 'Scoring real sample D(x).';
      return 'Updating Generator weights.';
    }

    const isForwardPass = step % TICKS_PER_EPOCH < TICKS_PER_EPOCH / 2;
    if (isRL) {
      return isForwardPass
        ? 'Sampling action via ε-greedy policy.'
        : 'Updating Q-network against Bellman target.';
    }
    if (isForwardPass) {
      if (architecture === 'CNN') return 'Extracting spatial features.';
      if (architecture === 'Transformer') return 'Computing multi-head attention.';
      if (architecture === 'RNN') return 'Updating recurrent hidden state.';
      return 'Computing layer activations.';
    } else {
      if (architecture === 'CNN') return 'Updating conv filter weights.';
      return 'Backpropagating error gradients.';
    }
  })();

  const renderMetricSummary = (compact = false) => {
    if (!hasData) {
      return (
        <span
          className={
            mode === 'Train' && traceLoadError
              ? 'text-xs text-rose-300 tabular-nums'
              : 'text-xs text-slate-400 tabular-nums'
          }
        >
          {mode === 'Train' ? (traceLoadError ? 'Trace unavailable' : 'Loading…') : '—'}
        </span>
      );
    }

    const formatScalarLoss = (v: number, decimals: number) => {
      if (Number.isNaN(v)) return 'NaN';
      const abs = Math.abs(v);
      if (abs >= 1000 || (abs > 0 && abs < 1e-3)) return v.toExponential(1);
      return v.toFixed(decimals);
    };

    if (isGAN) {
      const faultTone = hasActiveFault ? 'rose' : undefined;
      return (
        <div className="flex items-center gap-2 text-xs tabular-nums">
          <span className="text-slate-400 inline-flex items-center gap-1">
            L_G:{' '}
            <strong className={hasActiveFault ? 'text-rose-300' : 'text-indigo-300'}>
              {formatScalarLoss(latest.loss, 2)}
            </strong>
            <TrendArrow
              current={latest.loss}
              previous={previous?.loss}
              lowerIsBetter
              toneOverride={faultTone}
            />
          </span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-400 inline-flex items-center gap-1">
            L_D:{' '}
            <strong className="text-rose-300">
              {formatScalarLoss(latest.valLoss ?? 0, 2)}
            </strong>
            {!compact && (
              <TrendArrow
                current={latest.valLoss}
                previous={previous?.valLoss}
                lowerIsBetter
                toneOverride={failureMode === 'Discriminator Overpowering' ? 'amber' : faultTone}
                ariaNote={failureMode === 'Discriminator Overpowering' ? 'Discriminator overpowering' : undefined}
              />
            )}
          </span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-400 inline-flex items-center gap-1">
            D(G):{' '}
            <strong className={hasActiveFault ? 'text-amber-300' : 'text-emerald-300'}>
              {((latest.accuracy ?? 0) * 100).toFixed(0)}%
            </strong>
            <TrendArrow
              current={latest.accuracy}
              previous={previous?.accuracy}
              toneOverride={hasActiveFault ? 'amber' : undefined}
            />
          </span>
        </div>
      );
    }

    if (isRL) {
      return (
        <div className="flex items-center gap-2 text-xs tabular-nums flex-wrap">
          <span className="text-slate-400 inline-flex items-center gap-1">
            TD:{' '}
            <strong className={isExplodingState ? 'text-rose-400' : 'text-indigo-300'}>
              {formatScalarLoss(latest.loss, 3)}
            </strong>
            <TrendArrow
              current={latest.loss}
              previous={previous?.loss}
              lowerIsBetter
              toneOverride={isUnhealthyState ? 'rose' : undefined}
            />
          </span>
          {latest.accuracy !== undefined && (
            <>
              <span className="text-slate-600">·</span>
              <span className="text-slate-400 inline-flex items-center gap-1">
                Rew:{' '}
                <strong
                  className={
                    isUnhealthyState || latest.accuracy < 0 ? 'text-amber-300' : 'text-emerald-300'
                  }
                >
                  {latest.accuracy.toFixed(1)}
                </strong>
                <TrendArrow
                  current={latest.accuracy}
                  previous={previous?.accuracy}
                  toneOverride={isUnhealthyState ? 'rose' : undefined}
                />
              </span>
            </>
          )}
          {!compact && latest.valAccuracy !== undefined && (
            <>
              <span className="text-slate-600">·</span>
              <span className="text-slate-400 inline-flex items-center gap-1">
                ε:{' '}
                <strong className="text-amber-300">
                  {(Math.max(0, Math.min(1, latest.valAccuracy)) * 100).toFixed(0)}%
                </strong>
              </span>
            </>
          )}
        </div>
      );
    }

    const lossTone = isOverfitState ? 'amber' : isUnhealthyState ? 'rose' : undefined;
    const accTone = isOverfitState ? 'amber' : isUnhealthyState ? 'rose' : undefined;

    return (
      <div className="flex items-center gap-2 text-xs tabular-nums flex-wrap">
        <span className="text-slate-400 inline-flex items-center gap-1">
          {isOverfitState ? 'Train:' : 'Loss:'}{' '}
          <strong className={isExplodingState ? 'text-rose-400' : isOverfitState ? 'text-amber-300' : 'text-indigo-300'}>
            {formatScalarLoss(latest.loss, 3)}
          </strong>
          <TrendArrow
            current={latest.loss}
            previous={previous?.loss}
            lowerIsBetter
            toneOverride={lossTone}
            ariaNote={isOverfitState ? 'Train loss dropping while overfitting' : undefined}
          />
        </span>

        {isOverfitState && latest.valLoss !== undefined ? (
          <>
            <span className="text-slate-600">·</span>
            <span className="text-slate-400 inline-flex items-center gap-1">
              Val:{' '}
              <strong className="text-rose-400">
                {formatScalarLoss(latest.valLoss, 3)}
              </strong>
              <TrendArrow
                current={latest.valLoss}
                previous={previous?.valLoss}
                lowerIsBetter
                toneOverride="rose"
                ariaNote="Validation loss climbing"
              />
            </span>
          </>
        ) : (
          latest.accuracy !== undefined && (
            <>
              <span className="text-slate-600">·</span>
              <span className="text-slate-400 inline-flex items-center gap-1">
                {isRegression ? 'R²:' : 'Acc:'}{' '}
                <strong
                  className={
                    isUnhealthyState
                      ? 'text-amber-300'
                      : isRegression && latest.accuracy < 0
                      ? 'text-amber-300'
                      : 'text-emerald-300'
                  }
                >
                  {isRegression ? latest.accuracy.toFixed(3) : `${(latest.accuracy * 100).toFixed(1)}%`}
                </strong>
                <TrendArrow
                  current={latest.accuracy}
                  previous={previous?.accuracy}
                  toneOverride={accTone}
                />
              </span>
            </>
          )
        )}

        {!compact && metricSet === 'lm' && !isExplodingState && (() => {
          const pplLoss = latest.valLoss ?? latest.loss;
          if (!Number.isFinite(pplLoss)) return null;
          const ppl = Math.exp(Math.min(20, pplLoss));
          const pplText = ppl >= 1000 ? `${(ppl / 1000).toFixed(1)}k` : ppl.toFixed(1);
          return (
            <>
              <span className="text-slate-600">·</span>
              <span className="text-slate-400 inline-flex items-center gap-1" title="Validation Perplexity = exp(val_loss)">
                PPL:{' '}
                <strong className="text-amber-300">{pplText}</strong>
              </span>
            </>
          );
        })()}
      </div>
    );
  };

  return (
    <div className="fixed bottom-20 right-4 sm:right-6 z-30 font-mono select-none">
      {isExpanded ? (
        <div className="w-[92vw] sm:w-[465px] bg-slate-900/95 backdrop-blur-md border border-slate-800/80 rounded-2xl shadow-2xl shadow-slate-950/70 flex flex-col overflow-hidden animate-in fade-in zoom-in-95 duration-150 font-sans">
          {/* Unified Step-by-Step Status Header */}
          <div className="px-3.5 py-2 bg-slate-950/50 border-b border-slate-800/70 flex flex-col gap-1 text-xs select-none">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-mono text-xs tabular-nums min-w-0">
                <Activity className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                <span className="text-indigo-300 font-semibold">{epochLabel}</span>
              </div>
              <span className={`font-mono text-xs font-semibold ${phaseColor}`}>
                {phaseLabel}
              </span>
            </div>

            <div className="min-w-0">
              <span className="text-xs text-slate-300 font-medium leading-snug block">
                {statusDescription}
              </span>
            </div>
          </div>

          {/* Seamlessly Integrated Sandbox Diagnostics (when fault is active) */}
          {hasActiveFault && (
            <SandboxDiagnosticsPanel
              failureMode={failureMode}
              architecture={architecture}
              isEmbedded={true}
            />
          )}

          {/* Unified Metrics Chart Canvas */}
          <div className="p-3 h-[185px] font-mono">
            <MetricsChart
              data={data}
              isOverfitting={isOverfitting}
              architecture={architecture}
              metricSet={metricSet}
              mode={mode}
            />
          </div>

          {/* Bottom Bar: Live Values + Collapse Control */}
          <div className="flex items-center justify-between gap-2 px-3.5 py-1.5 bg-slate-950/40 border-t border-slate-800/70 font-mono text-xs">
            {renderMetricSummary(false)}

            <button
              onClick={() => setIsExpanded(false)}
              className="flex items-center gap-1 px-2 py-0.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/70 transition-colors cursor-pointer text-xs shrink-0"
              title="Minimize Dashboard"
              aria-label="Minimize Dashboard"
            >
              <Minimize2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      ) : (
        <button
          onClick={() => setIsExpanded(true)}
          className="bg-slate-900/90 hover:bg-slate-800/90 backdrop-blur-md border border-slate-800/80 hover:border-slate-700/80 px-3.5 py-1.5 rounded-xl shadow-lg shadow-slate-950/40 flex items-center gap-2.5 cursor-pointer transition-all hover:-translate-y-0.5 group"
          title="Click to expand full telemetry & execution dashboard"
        >
          <Activity className="w-3.5 h-3.5 text-indigo-400 group-hover:text-indigo-300 transition-colors shrink-0" />

          {/* Unified Step & Phase Tag */}
          <div className="flex items-center gap-1.5 text-xs font-mono tabular-nums">
            <span className="text-indigo-300 font-semibold">{epochLabel}</span>
            <span className="text-slate-600">·</span>
            <span className={`font-semibold ${phaseColor}`}>{phaseLabel}</span>
          </div>

          <span className="text-slate-700 hidden sm:inline" aria-hidden="true">|</span>

          {/* Active Diagnostic Status Text in Collapsed Bar */}
          {isUnhealthyState && (
            <>
              <span className="flex items-center gap-1 text-xs text-rose-300 font-sans font-semibold">
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                <span className="truncate max-w-[115px]">
                  {hasActiveFault
                    ? failureMode
                    : isNanDiverged
                    ? 'NaN'
                    : isFiniteExploding
                    ? 'Exploding'
                    : isDivergedRun
                    ? 'Diverged'
                    : 'Overfit'}
                </span>
              </span>
              <span className="text-slate-700 hidden sm:inline" aria-hidden="true">|</span>
            </>
          )}

          {/* Metrics numbers with accurate directional trend arrows */}
          {renderMetricSummary(true)}

          <Maximize2 className="w-3.5 h-3.5 text-slate-400 group-hover:text-slate-200 transition-colors ml-0.5 shrink-0" />
        </button>
      )}
    </div>
  );
});
