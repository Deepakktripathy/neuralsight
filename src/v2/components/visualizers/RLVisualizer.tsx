import React, { useState, useMemo } from 'react';
import { Hyperparameters, Mode, DataSource } from '../../types';
import { DQNGridworld } from './dqn/DQNGridworld';
import { DQNCartPole } from './dqn/DQNCartPole';
import { DQNMarketTrading } from './dqn/DQNMarketTrading';
import { DQNNetworkView } from './dqn/DQNNetworkView';
import { DQNReplayBuffer } from './dqn/DQNReplayBuffer';
import { DQNMathModal } from './dqn/DQNMathModal';
import type { MetricPoint } from '../MetricsChart';
import type { DQNProbeData } from '../../lib/traceStore';
import { TICKS_PER_EPOCH } from '../../lib/traceConfig';
import { Database, Gamepad2, Zap, MessageSquare } from 'lucide-react';

interface RLVisualizerProps {
  hyperparams: Hyperparameters;
  step: number;
  mode: Mode;
  dataSource?: DataSource;
  latestMetrics?: MetricPoint;
  probeData?: DQNProbeData | null;
  isSpotlightOpen?: boolean;
  onAskTutor?: (prompt: string) => void;
}

type DQNViewTab = 'environment' | 'mechanics';

export const RLVisualizer: React.FC<RLVisualizerProps> = ({
  hyperparams,
  step,
  mode,
  dataSource = 'Gridworld Maze',
  latestMetrics,
  probeData,
  isSpotlightOpen = false,
  onAskTutor,
}) => {
  const [activeTab, setActiveTab] = useState<DQNViewTab>('environment');
  const [isMathModalOpen, setIsMathModalOpen] = useState(false);
  const [selectedCell, setSelectedCell] = useState<{ x: number; y: number } | null>(null);

  // When guided spotlight tour opens, ensure we are on the environment tab so tour elements are in DOM
  React.useEffect(() => {
    if (isSpotlightOpen && activeTab !== 'environment') {
      setActiveTab('environment');
    }
  }, [isSpotlightOpen]);

  const isPoorExploration = mode === 'Train' && hyperparams.failureMode === 'Poor Exploration';

  // Exploration schedule dynamically derived from hyperparams.dqnExplorationSchedule
  const explorationSchedule = hyperparams.dqnExplorationSchedule || 'Standard';
  const discountFactor = hyperparams.dqnDiscountFactor ?? 0.90;

  const activeProbeEp = useMemo(() => {
    if (mode !== 'Train' || !probeData || probeData.episodes.length === 0) return null;
    const ep = Math.floor(step / TICKS_PER_EPOCH);
    const idx = Math.max(0, Math.min(probeData.episodes.length - 1, ep));
    return probeData.episodes[idx];
  }, [mode, probeData, step]);

  const activeProbeStepIdx = useMemo(() => {
    if (!activeProbeEp || activeProbeEp.steps.length === 0) return 0;
    const tick = step % TICKS_PER_EPOCH;
    return Math.min(activeProbeEp.steps.length - 1, tick);
  }, [activeProbeEp, step]);

  const activeProbeStep =
    activeProbeEp && activeProbeEp.steps.length > 0
      ? activeProbeEp.steps[activeProbeStepIdx]
      : null;

  // Exploration rate epsilon: use real trace/probe epsilon during Train playback when matched
  const epsilon = useMemo(() => {
    if (mode === 'Inference') return 0.0; // pure greedy exploitation in inference
    if (activeProbeEp && typeof activeProbeEp.eps === 'number' && Number.isFinite(activeProbeEp.eps)) {
      return Math.max(0, Math.min(1, activeProbeEp.eps));
    }
    if (
      mode === 'Train' &&
      latestMetrics &&
      typeof latestMetrics.valAccuracy === 'number' &&
      Number.isFinite(latestMetrics.valAccuracy)
    ) {
      return Math.max(0, Math.min(1, latestMetrics.valAccuracy));
    }
    if (isPoorExploration) return 0.0;

    // Fallback when trace metrics are not yet loaded
    const decayDivisor = explorationSchedule === 'Fast (Greedy)' ? 40 : (explorationSchedule === 'High Exploration' ? 240 : 120);
    const minEpsilon = explorationSchedule === 'High Exploration' ? 0.20 : 0.05;
    return Math.max(minEpsilon, 1.0 - (step / decayDivisor));
  }, [mode, isPoorExploration, activeProbeEp, latestMetrics, step, explorationSchedule]);

  // Environment-specific state and dynamics
  const envType = dataSource?.includes('CartPole')
    ? 'cartpole'
    : dataSource?.includes('Market')
    ? 'market'
    : 'gridworld';

  // 1. Gridworld Dynamics
  const targetX = 5;
  const targetY = 5;
  const gridSize = 6;

  // Paths
  const normalGridPath = useMemo(() => [
    { x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 1, y: 2 },
    { x: 0, y: 2 }, { x: 0, y: 3 }, { x: 1, y: 3 }, { x: 2, y: 3 },
    { x: 3, y: 3 }, { x: 3, y: 4 }, { x: 4, y: 4 }, { x: 4, y: 5 },
    { x: 5, y: 5 }
  ], []);

  const stuckGridPath = useMemo(() => [
    { x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }
  ], []);

  const activeGridPath = isPoorExploration ? stuckGridPath : normalGridPath;
  const gridCycle = step % (activeGridPath.length + (isPoorExploration ? 0 : 4));
  const currentGridIdx = Math.min(activeGridPath.length - 1, gridCycle);
  const agentPos =
    envType === 'gridworld' &&
    activeProbeStep &&
    typeof activeProbeStep.x === 'number' &&
    typeof activeProbeStep.y === 'number'
      ? { x: activeProbeStep.x, y: activeProbeStep.y }
      : activeGridPath[currentGridIdx];
  const nextGridPos = activeGridPath[Math.min(activeGridPath.length - 1, currentGridIdx + 1)];

  // Actions for current environment
  const actions = useMemo(() => {
    if (envType === 'cartpole') return ['LEFT', 'RIGHT'];
    if (envType === 'market') return ['BUY', 'HOLD', 'SELL'];
    return ['UP', 'DOWN', 'LEFT', 'RIGHT'];
  }, [envType]);

  // Current action selection
  const selectedAction = useMemo(() => {
    if (activeProbeStep && actions[activeProbeStep.a]) {
      return actions[activeProbeStep.a];
    }
    if (envType === 'cartpole') {
      return step % 3 === 0 ? 'LEFT' : 'RIGHT';
    }
    if (envType === 'market') {
      const mod = step % 5;
      return mod === 0 ? 'BUY' : mod === 3 ? 'SELL' : 'HOLD';
    }
    // Gridworld: determine action from movement
    const dx = nextGridPos.x - agentPos.x;
    const dy = nextGridPos.y - agentPos.y;
    if (dx > 0) return 'RIGHT';
    if (dx < 0) return 'LEFT';
    if (dy > 0) return 'DOWN';
    if (dy < 0) return 'UP';
    return 'RIGHT';
  }, [activeProbeStep, actions, envType, nextGridPos, agentPos, step]);

  // Dice roll for exploration vs exploitation
  const isExploring = useMemo(() => {
    if (activeProbeStep) return activeProbeStep.exploring;
    if (epsilon <= 0) return false;
    const pseudoRandom = ((step * 17) % 100) / 100;
    return pseudoRandom < epsilon;
  }, [activeProbeStep, step, epsilon]);

  // Real Kaggle Q-Values when available; procedural fallback otherwise
  const qValues = useMemo(() => {
    if (activeProbeStep && activeProbeStep.q.length === actions.length) {
      let maxIdx = 0;
      for (let i = 1; i < activeProbeStep.q.length; i++) {
        if (activeProbeStep.q[i] > activeProbeStep.q[maxIdx]) maxIdx = i;
      }
      return actions.map((act, idx) => ({
        action: act,
        value: activeProbeStep.q[idx],
        isGreedy: idx === maxIdx,
        isChosen: idx === activeProbeStep.a,
      }));
    }
    return actions.map((act, idx) => {
      const isGreedy = act === selectedAction;
      let baseVal = 0.35 + ((step * 7 + idx * 13) % 40) / 100;
      if (isGreedy) baseVal = Math.max(baseVal, 0.82);
      if (isPoorExploration && act !== selectedAction) baseVal = 0.15;
      return {
        action: act,
        value: baseVal,
        isGreedy,
        isChosen: isExploring ? (idx === (step % actions.length)) : isGreedy
      };
    });
  }, [activeProbeStep, actions, selectedAction, isPoorExploration, isExploring, step]);

  // State Vector representations
  const stateVector = useMemo(() => {
    if (envType === 'cartpole') {
      if (activeProbeStep && activeProbeStep.s.length >= 4) {
        return [
          { label: 'Cart Pos (x)', value: activeProbeStep.s[0] },
          { label: 'Cart Vel (ẋ)', value: activeProbeStep.s[1] },
          { label: 'Pole Angle (θ)', value: activeProbeStep.s[2] },
          { label: 'Angle Vel (θ̇)', value: activeProbeStep.s[3] },
        ];
      }
      const epStep = step % 160;
      const x = Math.sin(epStep * 0.15) * 1.1;
      const v = Math.cos(epStep * 0.15) * 0.25;
      const angle = (Math.sin(epStep * 0.35) * 4.2) / 12.0;
      const angVel = Math.cos(epStep * 0.35) * 0.12;
      return [
        { label: 'Cart Pos (x)', value: x },
        { label: 'Cart Vel (ẋ)', value: v },
        { label: 'Pole Angle (θ)', value: angle },
        { label: 'Angle Vel (θ̇)', value: angVel }
      ];
    }
    if (envType === 'market') {
      if (activeProbeStep && activeProbeStep.s.length >= 4) {
        return [
          { label: 'Price Mom.', value: activeProbeStep.s[0] },
          { label: 'RSI / 100', value: activeProbeStep.s[1] },
          { label: 'Holdings', value: activeProbeStep.s[2] },
          { label: 'MACD Signal', value: activeProbeStep.s[3] },
        ];
      }
      return [
        { label: 'Price Mom.', value: 0.42 },
        { label: 'RSI / 100', value: 0.58 },
        { label: 'Holdings', value: 0.50 },
        { label: 'MACD Signal', value: 0.18 }
      ];
    }
    if (activeProbeStep && activeProbeStep.s.length >= 4) {
      return [
        { label: 'Agent X', value: activeProbeStep.s[0] },
        { label: 'Agent Y', value: activeProbeStep.s[1] },
        { label: 'Target ΔX', value: activeProbeStep.s[2] },
        { label: 'Target ΔY', value: activeProbeStep.s[3] },
      ];
    }
    return [
      { label: 'Agent X', value: agentPos.x / (gridSize - 1) },
      { label: 'Agent Y', value: agentPos.y / (gridSize - 1) },
      { label: 'Target ΔX', value: (targetX - agentPos.x) / gridSize },
      { label: 'Target ΔY', value: (targetY - agentPos.y) / gridSize }
    ];
  }, [activeProbeStep, envType, agentPos, step, targetX, targetY, gridSize]);

  // Current Reward calculation
  const reward = useMemo(() => {
    if (activeProbeStep) return activeProbeStep.r;
    if (envType === 'cartpole') return 1.0;
    if (envType === 'market') return selectedAction === 'BUY' ? 0.75 : 0.05;
    if (agentPos.x === targetX && agentPos.y === targetY) return 1.0;
    if ((agentPos.x === 3 && agentPos.y === 2) || (agentPos.x === 4 && agentPos.y === 1)) return -0.5;
    return -0.01;
  }, [activeProbeStep, envType, agentPos, targetX, targetY, selectedAction]);

  const stateDesc = envType === 'cartpole' 
    ? `x=${stateVector[0].value.toFixed(1)}, θ=${(stateVector[2].value * 12).toFixed(1)}°`
    : envType === 'market'
    ? `P=$145.2, RSI=58`
    : `(${agentPos.x}, ${agentPos.y})`;

  const nextStateDesc = envType === 'cartpole'
    ? `x=${(stateVector[0].value + 0.1).toFixed(1)}, θ=${((stateVector[2].value - 0.05) * 12).toFixed(1)}°`
    : envType === 'market'
    ? `P=$146.1, RSI=62`
    : `(${nextGridPos.x}, ${nextGridPos.y})`;

  return (
    <div className="w-full min-h-full flex flex-col items-center justify-start p-4 sm:p-6 relative bg-slate-950 gap-6">
      
      {/* Background Ambience */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(99,102,241,0.08),transparent_65%)] pointer-events-none" />

      {/* Top Header Controls: View Switcher (Environment vs Replay Buffer) */}
      <div className="w-full max-w-5xl bg-slate-900/90 border border-slate-800 rounded-2xl p-4 backdrop-blur-md shadow-xl flex flex-col sm:flex-row items-center justify-between gap-4 z-20">
        
        {/* Left: View Tabs */}
        <div className="flex items-center gap-2 w-full sm:w-auto">
          <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider font-semibold mr-1 hidden sm:inline">
            View:
          </span>

          <div className="bg-slate-950 p-1 rounded-xl border border-slate-800 flex items-center gap-1 shadow-inner">
            <button
              onClick={() => setActiveTab('environment')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'environment'
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                  : 'text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              <Gamepad2 className="w-3.5 h-3.5" />
              <span>Environment & Policy</span>
            </button>

            <button
              onClick={() => setActiveTab('mechanics')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'mechanics'
                  ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                  : 'text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              <span>Replay & Target Net</span>
            </button>
          </div>
        </div>

        {/* Right: Math Inspector & Tutor Triggers */}
        <div className="flex items-center gap-2 w-full sm:w-auto justify-end">
          <button
            onClick={() => setIsMathModalOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-500/20 text-amber-300 border border-amber-500/40 hover:bg-amber-500/30 transition-all shadow-sm cursor-pointer"
          >
            <Zap className="w-3.5 h-3.5 text-amber-400" />
            <span>Bellman Math</span>
          </button>

          {onAskTutor && (
            <button
              type="button"
              onClick={() =>
                onAskTutor(
                  `Explain this DQN decision at step ${step}: state=${stateDesc}, selectedAction="${selectedAction}", epsilon=${epsilon.toFixed(2)}, gamma=${discountFactor}, ${latestMetrics && typeof latestMetrics.accuracy === 'number' ? `meanReward=${latestMetrics.accuracy.toFixed(2)}, tdLoss=${latestMetrics.loss.toFixed(3)}, ` : ''}reward=${reward}, and failureMode="${hyperparams.failureMode}". Why did the agent pick this action and how does Bellman target updating work?`
                )
              }
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-500/15 hover:bg-indigo-500/25 text-indigo-200 border border-indigo-500/35 transition-colors cursor-pointer"
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span>Explain this</span>
            </button>
          )}
        </div>

      </div>

      {/* Main View Area */}
      <div className="w-full max-w-5xl flex justify-center z-10">
        {activeTab === 'environment' ? (
          <div className="w-full grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            
            {/* Left Column: Environment Simulation Canvas (7 cols) */}
            <div id="tour-dqn-env" className="w-full lg:col-span-6 flex flex-col items-center justify-center bg-slate-900/60 border border-slate-800 rounded-3xl p-5 shadow-2xl backdrop-blur-md">
              {envType === 'cartpole' ? (
                <DQNCartPole
                  step={step}
                  selectedAction={selectedAction}
                  isPoorExploration={isPoorExploration}
                  realStep={
                    activeProbeStep
                      ? { s: activeProbeStep.s, done: activeProbeStep.done, stepInEp: activeProbeStepIdx }
                      : null
                  }
                />
              ) : envType === 'market' ? (
                <DQNMarketTrading
                  step={step}
                  selectedAction={selectedAction}
                  isPoorExploration={isPoorExploration}
                  realSteps={activeProbeEp?.steps ?? null}
                  realStepIdx={activeProbeStepIdx}
                />
              ) : (
                <DQNGridworld
                  agentX={agentPos.x}
                  agentY={agentPos.y}
                  targetX={targetX}
                  targetY={targetY}
                  gridSize={gridSize}
                  selectedAction={selectedAction}
                  isPoorExploration={isPoorExploration}
                  onSelectCell={(x, y) => setSelectedCell({ x, y })}
                  selectedCell={selectedCell}
                  gamma={discountFactor}
                  valueGrid={activeProbeEp?.valueGrid ?? null}
                  policyGrid={activeProbeEp?.policyGrid ?? null}
                />
              )}
            </div>

            {/* Right Column: Deep Q-Network & Policy Engine (6 cols) */}
            <div className="lg:col-span-6 flex flex-col items-center justify-center">
              <DQNNetworkView
                stateVector={stateVector}
                qValues={qValues}
                epsilon={epsilon}
                isExploring={isExploring}
                selectedAction={selectedAction}
                isPoorExploration={isPoorExploration}
                numHiddenLayers={hyperparams.layers || 2}
                step={step}
                onInspectMath={() => setIsMathModalOpen(true)}
              />
            </div>

          </div>
        ) : (
          /* Mechanics Tab: Replay Buffer & Target Network */
          <DQNReplayBuffer
            step={step}
            currentTransition={{
              s: stateDesc,
              a: selectedAction,
              r: reward,
              sPrime: nextStateDesc
            }}
            isPoorExploration={isPoorExploration}
          />
        )}
      </div>

      {/* Mathematical Bellman Inspector Modal */}
      <DQNMathModal
        isOpen={isMathModalOpen}
        onClose={() => setIsMathModalOpen(false)}
        stateDesc={stateDesc}
        actionDesc={selectedAction}
        reward={reward}
        nextStateDesc={nextStateDesc}
        qValues={qValues}
        nextMaxQ={0.88}
        gamma={discountFactor}
        alpha={hyperparams.learningRate || 0.01}
        failureMode={hyperparams.failureMode}
        onAskTutor={onAskTutor}
      />

    </div>
  );
};
