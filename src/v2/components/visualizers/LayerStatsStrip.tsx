import React from 'react';
import type { TraceLayerStat } from '../../lib/traceConfig';

interface LayerStatsStripProps {
  layerStats?: TraceLayerStat[];
  step: number;
}

function formatStat(val: number): string {
  if (!Number.isFinite(val)) return '—';
  if (val === 0) return '0';
  const abs = Math.abs(val);
  if (abs < 1e-3 || abs >= 1e3) return val.toExponential(1);
  return val.toFixed(3);
}

export const LayerStatsStrip: React.FC<LayerStatsStripProps> = React.memo(({ layerStats, step }) => {
  if (!layerStats || layerStats.length === 0) return null;

  return (
    <div className="w-full max-w-5xl z-10 flex flex-wrap items-center gap-2 px-1">
      {layerStats.map((stat) => {
        const hasGrad = step > 0 && stat.gradNorm !== undefined;
        const isVanishing = hasGrad && Math.abs(stat.gradNorm!) < 1e-6;
        const isExploding = hasGrad && Math.abs(stat.gradNorm!) > 1e2;
        return (
          <div
            key={stat.name}
            className="flex items-center gap-2 px-2.5 py-1 rounded-lg bg-slate-900/80 border border-slate-800/80 font-mono text-xs tabular-nums"
          >
            <span className="text-slate-300 font-semibold">{stat.name}</span>
            <span className="text-slate-500">‖W‖</span>
            <span className="text-indigo-300">{formatStat(stat.norm)}</span>
            {hasGrad && (
              <>
                <span className="text-slate-600">·</span>
                <span className="text-slate-500">‖∇‖</span>
                <span
                  className={
                    isExploding
                      ? 'text-rose-400 font-semibold'
                      : isVanishing
                      ? 'text-amber-300'
                      : 'text-emerald-300'
                  }
                >
                  {formatStat(stat.gradNorm!)}
                </span>
              </>
            )}
          </div>
        );
      })}
    </div>
  );
});
