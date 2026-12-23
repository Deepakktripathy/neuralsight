import React, { useRef, useState, useCallback } from 'react';
import { Play, Pause, SkipForward, SkipBack, RotateCcw, Gauge } from 'lucide-react';
import { cn } from '../lib/utils';
import { TICKS_PER_EPOCH } from '../lib/traceConfig';

interface PlaybackControlsProps {
  isPlaying: boolean;
  togglePlay: () => void;
  stepForward: () => void;
  stepBackward: () => void;
  reset: () => void;
  speed: number;
  setSpeed: (s: number) => void;
  step?: number;
  maxEpochs?: number;
  onSeek?: (nextStep: number) => void;
  unitLabel?: 'Epoch' | 'Episode';
  showScrubber?: boolean;
}

export const PlaybackControls: React.FC<PlaybackControlsProps> = React.memo(({
  isPlaying,
  togglePlay,
  stepForward,
  stepBackward,
  reset,
  speed,
  setSpeed,
  step = 0,
  maxEpochs = 0,
  onSeek,
  unitLabel = 'Epoch',
  showScrubber = false,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [hoverRatio, setHoverRatio] = useState<number | null>(null);

  const maxStep = Math.max(0, maxEpochs * TICKS_PER_EPOCH);
  const progressRatio = maxStep > 0 ? Math.max(0, Math.min(1, step / maxStep)) : 0;
  const currentEpoch = Math.min(maxEpochs, Math.floor(step / TICKS_PER_EPOCH));

  const getRatioFromClientX = useCallback((clientX: number) => {
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  }, []);

  const seekByRatio = useCallback(
    (ratio: number) => {
      if (!onSeek || maxStep <= 0) return;
      const targetEpoch = Math.round(ratio * maxEpochs);
      onSeek(Math.max(0, Math.min(maxStep, targetEpoch * TICKS_PER_EPOCH)));
    },
    [onSeek, maxStep, maxEpochs]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!showScrubber || maxStep <= 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    const ratio = getRatioFromClientX(e.clientX);
    setHoverRatio(ratio);
    seekByRatio(ratio);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const ratio = getRatioFromClientX(e.clientX);
    setHoverRatio(ratio);
    if (isDragging) {
      seekByRatio(ratio);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isDragging) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      setIsDragging(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!onSeek || maxStep <= 0) return;
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      onSeek(Math.min(maxStep, (currentEpoch + 1) * TICKS_PER_EPOCH));
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onSeek(Math.max(0, (currentEpoch - 1) * TICKS_PER_EPOCH));
    } else if (e.key === 'Home') {
      e.preventDefault();
      onSeek(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      onSeek(maxStep);
    }
  };

  const hoverEpoch = hoverRatio !== null ? Math.round(hoverRatio * maxEpochs) : currentEpoch;

  return (
    <>
      {/* Interactive top-edge progress scrubber (replaces border line without adding a second slider) */}
      {showScrubber && maxStep > 0 && onSeek && (
        <div
          ref={trackRef}
          role="slider"
          tabIndex={0}
          aria-label={`${unitLabel} scrubber`}
          aria-valuemin={0}
          aria-valuemax={maxEpochs}
          aria-valuenow={currentEpoch}
          aria-valuetext={`${unitLabel} ${currentEpoch} of ${maxEpochs}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => {
            if (!isDragging) setHoverRatio(null);
          }}
          onKeyDown={handleKeyDown}
          className="absolute -top-2 left-0 right-0 h-4 flex items-center cursor-pointer group z-30 select-none touch-none focus:outline-none"
        >
          <div
            className={cn(
              'w-full bg-slate-800/90 relative transition-[height] duration-150',
              isDragging ? 'h-1.5' : 'h-0.5 group-hover:h-1.5'
            )}
          >
            {hoverRatio !== null && (
              <div
                className="absolute inset-y-0 left-0 bg-indigo-400/25 pointer-events-none"
                style={{ width: `${hoverRatio * 100}%` }}
              />
            )}
            <div
              className="absolute inset-y-0 left-0 bg-indigo-500 transition-[width] duration-75"
              style={{ width: `${progressRatio * 100}%` }}
            />
            <div
              className={cn(
                'absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-indigo-400 border-2 border-slate-950 shadow transition-opacity duration-150 pointer-events-none',
                isDragging ? 'opacity-100 scale-110' : 'opacity-0 group-hover:opacity-100'
              )}
              style={{ left: `${progressRatio * 100}%` }}
            />
          </div>

          {hoverRatio !== null && (
            <div
              className="absolute -top-7 -translate-x-1/2 px-2 py-0.5 rounded-md bg-slate-950/95 border border-slate-700/80 text-xs font-mono text-indigo-200 whitespace-nowrap pointer-events-none shadow-lg tabular-nums"
              style={{ left: `${Math.max(4, Math.min(96, hoverRatio * 100))}%` }}
            >
              {unitLabel} {hoverEpoch} / {maxEpochs}
            </div>
          )}
        </div>
      )}

      <div className="flex flex-col gap-2 px-4 py-2 w-full justify-center h-full">
        <div className="flex items-center justify-between">
          {/* Main Transport */}
          <div className="flex items-center gap-2">
            <button
              onClick={reset}
              className="p-2 text-slate-400 hover:text-white hover:bg-slate-800 rounded-full transition-colors cursor-pointer"
              title="Reset Simulation"
              aria-label="Reset simulation"
            >
              <RotateCcw className="w-4 h-4" />
            </button>

            <div className="h-6 w-px bg-slate-700 mx-1" />

            <button
              onClick={stepBackward}
              disabled={isPlaying}
              className="p-2 text-slate-300 hover:text-white disabled:opacity-30 hover:bg-slate-800 rounded-full transition-colors cursor-pointer disabled:cursor-not-allowed"
              title="Step Backward"
              aria-label="Step backward"
            >
              <SkipBack className="w-4 h-4" />
            </button>

            <button
              onClick={togglePlay}
              className={cn(
                "p-3 rounded-full transition-all shadow-lg cursor-pointer",
                isPlaying
                  ? "bg-amber-500 hover:bg-amber-400 text-slate-900 shadow-amber-500/20"
                  : "bg-indigo-500 hover:bg-indigo-400 text-white shadow-indigo-500/20"
              )}
              title={isPlaying ? "Pause simulation" : "Play simulation"}
              aria-label={isPlaying ? "Pause simulation" : "Play simulation"}
            >
              {isPlaying ? (
                <Pause className="w-5 h-5 fill-current" />
              ) : (
                <Play className="w-5 h-5 fill-current" />
              )}
            </button>

            <button
              onClick={stepForward}
              disabled={isPlaying}
              className="p-2 text-slate-300 hover:text-white disabled:opacity-30 hover:bg-slate-800 rounded-full transition-colors cursor-pointer disabled:cursor-not-allowed"
              title="Step Forward"
              aria-label="Step forward"
            >
              <SkipForward className="w-4 h-4" />
            </button>
          </div>

          {/* Speed */}
          <div className="flex items-center gap-3 bg-slate-800/50 px-3 py-1.5 rounded-full border border-slate-700/50">
            <Gauge className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
            <input
              type="range"
              min="100"
              max="2000"
              step="100"
              aria-label="Simulation playback speed"
              value={2100 - speed}
              onChange={(e) => setSpeed(2100 - parseInt(e.target.value, 10))}
              className="w-20 accent-indigo-500 h-1.5 bg-slate-700 rounded-lg appearance-none cursor-pointer"
            />
          </div>
        </div>
      </div>
    </>
  );
});
