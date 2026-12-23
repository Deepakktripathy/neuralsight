import React, { useMemo, useRef, useState, useEffect } from 'react';
import { Architecture, Mode } from '../types';
import { MetricSet, TICKS_PER_EPOCH } from '../lib/traceConfig';

export interface MetricPoint {
  step: number;
  loss: number;
  accuracy?: number;
  valLoss?: number;
  valAccuracy?: number;
}

interface MetricsChartProps {
  data: MetricPoint[];
  isOverfitting?: boolean;
  architecture?: Architecture;
  metricSet?: MetricSet;
  mode?: Mode;
}

interface SeriesConfig {
  key: 'loss' | 'valLoss' | 'accuracy' | 'valAccuracy';
  name: string;
  color: string;
  dashed?: boolean;
  strokeWidth: number;
  isPercent?: boolean;
  axis: 'primary' | 'secondary';
}

function formatTickValue(v: number): string {
  if (!Number.isFinite(v)) return '';
  if (Math.abs(v) >= 1e9) return v.toExponential(1);
  if (Math.abs(v) >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (Math.abs(v) >= 1_000) return `${(v / 1_000).toFixed(0)}k`;
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

export const MetricsChart: React.FC<MetricsChartProps> = React.memo(
  ({ data, isOverfitting, architecture, metricSet = 'classification', mode = 'Train' }) => {
    const isGAN = architecture === 'GAN';
    const isRL = !isGAN && metricSet === 'rl';
    const isRegression = !isGAN && !isRL && metricSet === 'regression';
    const containerRef = useRef<HTMLDivElement | null>(null);
    const [size, setSize] = useState<{ width: number; height: number }>({
      width: 480,
      height: 150,
    });
    const [hoverIdx, setHoverIdx] = useState<number | null>(null);

    useEffect(() => {
      const el = containerRef.current;
      if (!el) return;
      const update = () => {
        const w = el.clientWidth;
        const h = el.clientHeight;
        if (w > 0 && h > 0) {
          setSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
        }
      };
      update();
      const observer = new ResizeObserver(update);
      observer.observe(el);
      return () => observer.disconnect();
    }, []);

    const useDualAxis = useMemo(() => {
      if (isOverfitting) return false;
      if (isRL) return true;
      if (isGAN) {
        for (const pt of data) {
          if (
            (Number.isFinite(pt.loss) && pt.loss > 10) ||
            (typeof pt.valLoss === 'number' && Number.isFinite(pt.valLoss) && pt.valLoss > 10)
          ) {
            return true;
          }
        }
        return false;
      }
      for (const pt of data) {
        if (
          (Number.isFinite(pt.loss) && Math.abs(pt.loss) > 100) ||
          (typeof pt.valLoss === 'number' && Number.isFinite(pt.valLoss) && Math.abs(pt.valLoss) > 100)
        ) {
          return true;
        }
        if (
          isRegression &&
          ((typeof pt.accuracy === 'number' && Number.isFinite(pt.accuracy) && pt.accuracy < -2) ||
            (typeof pt.valAccuracy === 'number' && Number.isFinite(pt.valAccuracy) && pt.valAccuracy < -2))
        ) {
          return true;
        }
      }
      return false;
    }, [data, isGAN, isRL, isRegression, isOverfitting]);

    const series = useMemo<SeriesConfig[]>(() => {
      const isClassification = !isGAN && !isRL && (metricSet === 'classification' || metricSet === 'lm');
      const list: SeriesConfig[] = [
        {
          key: 'loss',
          name: isGAN
            ? 'Generator Loss (L_G)'
            : isRL
            ? 'TD Loss (MSE)'
            : isOverfitting
            ? 'Train Loss'
            : 'Loss',
          color: '#818cf8',
          strokeWidth: 2,
          axis: 'primary',
        },
      ];
      if (!isRL && data[0]?.valLoss !== undefined) {
        list.push({
          key: 'valLoss',
          name: isGAN ? 'Discriminator Loss (L_D)' : 'Validation Loss',
          color: '#f43f5e',
          dashed: !isGAN && !isOverfitting,
          strokeWidth: 2,
          axis: 'primary',
        });
      }
      if (data[0]?.accuracy !== undefined && !isOverfitting) {
        list.push({
          key: 'accuracy',
          name: isGAN
            ? 'D(G(z)) Fake Score'
            : isRL
            ? 'Mean Reward'
            : isRegression
            ? 'Train R²'
            : 'Accuracy',
          color: '#34d399',
          strokeWidth: 1.5,
          isPercent: isGAN || isClassification,
          axis: useDualAxis ? 'secondary' : 'primary',
        });
      }
      if (!isRL && data[0]?.valAccuracy !== undefined && !isOverfitting) {
        list.push({
          key: 'valAccuracy',
          name: isGAN ? 'D(x) Real Score' : isRegression ? 'Validation R²' : 'Validation Accuracy',
          color: '#fbbf24',
          dashed: !isGAN,
          strokeWidth: 1.5,
          isPercent: isGAN || isClassification,
          axis: useDualAxis ? 'secondary' : 'primary',
        });
      }
      return list;
    }, [data, isGAN, isRL, isOverfitting, isRegression, metricSet, useDualAxis]);

    const hasLargeLoss = useMemo(
      () => data.some((pt) => Number.isFinite(pt.loss) && Math.abs(pt.loss) >= 1e9),
      [data]
    );
    const padLeft = hasLargeLoss ? 52 : 36;
    const padRight = useDualAxis ? 38 : 14;
    const padTop = 8;
    const padBottom = 20;
    const plotW = Math.max(40, size.width - padLeft - padRight);
    const plotH = Math.max(40, size.height - padTop - padBottom);

    const computeBounds = (targetAxis: 'primary' | 'secondary' | 'all') => {
      let minVal = Infinity;
      let maxVal = -Infinity;
      for (const pt of data) {
        for (const s of series) {
          if (targetAxis !== 'all' && s.axis !== targetAxis) continue;
          const val = pt[s.key];
          if (typeof val === 'number' && Number.isFinite(val)) {
            if (val < minVal) minVal = val;
            if (val > maxVal) maxVal = val;
          }
        }
      }
      if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
        return { min: 0, max: 1 };
      }
      if (minVal === maxVal) {
        return { min: Math.max(0, minVal - 0.5), max: maxVal + 0.5 };
      }
      const margin = (maxVal - minVal) * 0.08;
      return {
        min: minVal >= 0 && minVal - margin < 0 ? 0 : minVal - margin,
        max: maxVal + margin,
      };
    };

    const { yMin, yMax, secMin, secMax, yTicks, secTicks, xTicks, paths } = useMemo(() => {
      const primaryBounds = computeBounds(useDualAxis ? 'primary' : 'all');
      const secondaryBounds = useDualAxis ? computeBounds('secondary') : primaryBounds;

      const primaryRange = Math.max(1e-6, primaryBounds.max - primaryBounds.min);
      const secondaryRange = Math.max(1e-6, secondaryBounds.max - secondaryBounds.min);
      const getX = (idx: number) =>
        data.length <= 1 ? padLeft + plotW / 2 : padLeft + (idx / (data.length - 1)) * plotW;
      const getYForAxis = (val: number, axis: 'primary' | 'secondary') => {
        const bounds = axis === 'secondary' && useDualAxis ? secondaryBounds : primaryBounds;
        const range = axis === 'secondary' && useDualAxis ? secondaryRange : primaryRange;
        return padTop + plotH - ((val - bounds.min) / range) * plotH;
      };

      const builtPaths = series.map((s) => {
        let d = '';
        let openSegment = false;
        for (let i = 0; i < data.length; i++) {
          const raw = data[i][s.key];
          if (typeof raw !== 'number' || !Number.isFinite(raw)) {
            openSegment = false;
            continue;
          }
          const x = getX(i).toFixed(1);
          const y = getYForAxis(raw, s.axis).toFixed(1);
          d += openSegment ? ` L ${x} ${y}` : ` M ${x} ${y}`;
          openSegment = true;
        }
        return { ...s, d: d.trim() };
      });

      const yTickList = [0, 0.25, 0.5, 0.75, 1].map((t) => {
        const value = primaryBounds.min + (1 - t) * primaryRange;
        return {
          y: padTop + t * plotH,
          label: formatTickValue(value),
        };
      });

      const secTickList = useDualAxis
        ? [0, 0.5, 1].map((t) => {
            const value = secondaryBounds.min + (1 - t) * secondaryRange;
            return {
              y: padTop + t * plotH,
              label: formatTickValue(value),
            };
          })
        : [];

      const xCount = Math.min(data.length, 5);
      const xTickList: { x: number; label: number }[] = [];
      if (data.length === 1) {
        xTickList.push({ x: getX(0), label: data[0].step });
      } else if (data.length > 1) {
        const seenIdx = new Set<number>();
        for (let i = 0; i < xCount; i++) {
          const idx = Math.round((i / Math.max(1, xCount - 1)) * (data.length - 1));
          if (!seenIdx.has(idx)) {
            seenIdx.add(idx);
            xTickList.push({ x: getX(idx), label: data[idx].step });
          }
        }
      }

      return {
        yMin: primaryBounds.min,
        yMax: primaryBounds.max,
        secMin: secondaryBounds.min,
        secMax: secondaryBounds.max,
        yTicks: yTickList,
        secTicks: secTickList,
        xTicks: xTickList,
        paths: builtPaths,
      };
    }, [data, series, plotW, plotH, useDualAxis]);

    const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
      if (data.length === 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const relX = e.clientX - rect.left - padLeft;
      if (relX < -8 || relX > plotW + 8) {
        setHoverIdx(null);
        return;
      }
      const ratio = Math.max(0, Math.min(1, relX / plotW));
      const idx = data.length === 1 ? 0 : Math.round(ratio * (data.length - 1));
      setHoverIdx(idx);
    };

    const hoveredPoint = hoverIdx !== null ? data[hoverIdx] : null;
    const hoverX =
      hoverIdx !== null && data.length > 0
        ? data.length === 1
          ? padLeft + plotW / 2
          : padLeft + (hoverIdx / (data.length - 1)) * plotW
        : 0;

    return (
      <div className="w-full h-full flex flex-col">
        <div className="flex items-center justify-between mb-1 px-2 flex-wrap gap-1.5">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              {isGAN ? 'Adversarial Metrics' : isRL ? 'RL Telemetry' : 'Live Metrics'}
            </h3>
            {isGAN && (
              <div className="flex items-center gap-2 text-xs font-mono">
                <span className="flex items-center gap-1 text-indigo-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#818cf8]" />
                  L_G
                </span>
                <span className="flex items-center gap-1 text-rose-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#f43f5e]" />
                  L_D
                </span>
                <span className="flex items-center gap-1 text-emerald-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#34d399]" />
                  D(G)
                </span>
                <span className="flex items-center gap-1 text-amber-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#fbbf24]" />
                  D(x)
                </span>
              </div>
            )}
            {isRL && (
              <div className="flex items-center gap-2 text-xs font-mono">
                <span className="flex items-center gap-1 text-indigo-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#818cf8]" />
                  TD
                </span>
                <span className="flex items-center gap-1 text-emerald-300">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#34d399]" />
                  Reward
                </span>
              </div>
            )}
          </div>
          {isGAN && (
            <span
              className="text-xs font-mono text-slate-400"
              title="When G perfectly mimics the dataset, D cannot distinguish real from fake and outputs 50% for both."
            >
              Nash: <strong className="text-amber-300">50/50</strong>
            </span>
          )}
        </div>

        <div ref={containerRef} className="flex-1 min-h-0 relative select-none">
          {isOverfitting && data.length > 10 && (
            <div className="absolute top-2 right-4 z-10 bg-slate-950/90 border border-slate-800/80 px-2.5 py-1.5 rounded-lg pointer-events-none shadow-md">
              <div className="flex items-center gap-1.5 mb-0.5">
                <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                <span className="text-xs font-bold text-rose-400 uppercase tracking-wide">
                  Memorization
                </span>
              </div>
              <div className="text-xs text-slate-400 flex items-center gap-2">
                <span>
                  Train:{' '}
                  <strong className="text-indigo-300 font-mono">
                    {data[data.length - 1].loss.toFixed(3)}
                  </strong>
                </span>
                <span>
                  Val:{' '}
                  <strong className="text-rose-400 font-mono">
                    {(data[data.length - 1].valLoss || 0).toFixed(3)}
                  </strong>
                </span>
              </div>
            </div>
          )}

          <svg
            width={size.width}
            height={size.height}
            viewBox={`0 0 ${size.width} ${size.height}`}
            className="block overflow-visible cursor-crosshair"
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setHoverIdx(null)}
          >
            {/* Horizontal grid lines & Y axis labels */}
            {yTicks.map((tick, idx) => (
              <g key={idx}>
                <line
                  x1={padLeft}
                  y1={tick.y}
                  x2={padLeft + plotW}
                  y2={tick.y}
                  stroke="#334155"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 6}
                  y={tick.y + 3}
                  textAnchor="end"
                  fill="#94a3b8"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                >
                  {tick.label}
                </text>
              </g>
            ))}

            {/* Optional right-side secondary Y axis labels (for extreme negative R² runs) */}
            {secTicks.map((tick, idx) => (
              <text
                key={`sec-${idx}`}
                x={padLeft + plotW + 6}
                y={tick.y + 3}
                textAnchor="start"
                fill="#34d399"
                fontSize="10"
                fontFamily="var(--font-mono)"
              >
                {tick.label}
              </text>
            ))}

            {/* X axis baseline & labels */}
            <line
              x1={padLeft}
              y1={padTop + plotH}
              x2={padLeft + plotW}
              y2={padTop + plotH}
              stroke="#475569"
              strokeWidth={1}
            />
            {xTicks.map((tick, idx) => {
              const displayLabel =
                mode === 'Train'
                  ? (() => {
                      const ep = tick.label / TICKS_PER_EPOCH;
                      return Number.isInteger(ep) ? `${ep}` : ep.toFixed(1);
                    })()
                  : `${tick.label}`;
              return (
                <text
                  key={idx}
                  x={tick.x}
                  y={padTop + plotH + 14}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                >
                  {displayLabel}
                </text>
              );
            })}

            {/* Metric lines */}
            {paths.map(
              (p) =>
                p.d && (
                  <path
                    key={p.key}
                    d={p.d}
                    fill="none"
                    stroke={p.color}
                    strokeWidth={p.strokeWidth}
                    strokeDasharray={p.dashed ? '4 4' : undefined}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )
            )}

            {/* Hover crosshair & dots */}
            {hoveredPoint && (
              <g pointerEvents="none">
                <line
                  x1={hoverX}
                  y1={padTop}
                  x2={hoverX}
                  y2={padTop + plotH}
                  stroke="#64748b"
                  strokeWidth={1}
                  strokeDasharray="2 2"
                />
                {series.map((s) => {
                  const val = hoveredPoint[s.key];
                  if (typeof val !== 'number' || !Number.isFinite(val)) return null;
                  const minB = s.axis === 'secondary' && useDualAxis ? secMin : yMin;
                  const maxB = s.axis === 'secondary' && useDualAxis ? secMax : yMax;
                  const cy =
                    padTop + plotH - ((val - minB) / Math.max(1e-6, maxB - minB)) * plotH;
                  return (
                    <circle
                      key={s.key}
                      cx={hoverX}
                      cy={cy}
                      r={3.5}
                      fill={s.color}
                      stroke="#0f172a"
                      strokeWidth={1.5}
                    />
                  );
                })}
              </g>
            )}
          </svg>

          {/* Interactive Hover Tooltip */}
          {hoveredPoint && (
            <div
              className="absolute top-1 z-20 bg-slate-800/95 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-100 shadow-xl pointer-events-none font-mono space-y-0.5"
              style={{
                left: hoverX > size.width * 0.55 ? undefined : Math.min(size.width - 170, hoverX + 10),
                right: hoverX > size.width * 0.55 ? Math.max(8, size.width - hoverX + 10) : undefined,
              }}
            >
              <div className="text-slate-300 font-semibold border-b border-slate-700 pb-0.5 mb-0.5">
                {mode === 'Train'
                  ? `${isRL ? 'Episode' : 'Epoch'} ${(hoveredPoint.step / TICKS_PER_EPOCH).toFixed(1)}`
                  : `Step ${hoveredPoint.step}`}
              </div>
              {series.map((s) => {
                const val = hoveredPoint[s.key];
                if (typeof val !== 'number') return null;
                const formatted = !Number.isFinite(val)
                  ? 'NaN'
                  : s.isPercent
                  ? `${(val * 100).toFixed(1)}%`
                  : Math.abs(val) >= 1000
                  ? val.toExponential(2)
                  : val.toFixed(4);
                return (
                  <div key={s.key} className="flex items-center justify-between gap-3">
                    <span className="flex items-center gap-1.5 text-slate-300">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: s.color }}
                      />
                      <span>{s.name}:</span>
                    </span>
                    <span style={{ color: s.color }} className="font-semibold">
                      {formatted}
                    </span>
                  </div>
                );
              })}
              {isRL && typeof hoveredPoint.valAccuracy === 'number' && Number.isFinite(hoveredPoint.valAccuracy) && (
                <div className="flex items-center justify-between gap-3">
                  <span className="text-slate-300">Epsilon (ε):</span>
                  <span className="text-amber-300 font-semibold">
                    {(Math.max(0, Math.min(1, hoveredPoint.valAccuracy)) * 100).toFixed(1)}%
                  </span>
                </div>
              )}
              {isRL && typeof hoveredPoint.valLoss === 'number' && Number.isFinite(hoveredPoint.valLoss) && (
                <div className="flex items-center justify-between gap-3">
                  <span className="text-slate-300">Ep. Length:</span>
                  <span className="text-slate-200 font-semibold">
                    {Math.round(hoveredPoint.valLoss)} steps
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    );
  }
);
