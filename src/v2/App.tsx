import React, { useState, useCallback, Suspense, lazy } from 'react';
import { Sidebar } from './components/Sidebar';
import { PlaybackControls } from './components/PlaybackControls';
import { MetricsHUD } from './components/MetricsHUD';
import { CNNVisualizer } from './components/visualizers/CNNVisualizer';
import { TransformerVisualizer } from './components/visualizers/TransformerVisualizer';
import { RLVisualizer } from './components/visualizers/RLVisualizer';
import { StandardNNVisualizer } from './components/visualizers/StandardNNVisualizer';
import { GANVisualizer } from './components/visualizers/GANVisualizer';
import { RNNVisualizer } from './components/visualizers/RNNVisualizer';
import { Architecture, Mode, UseCase, Hyperparameters, DataSource } from './types';
import {
  HelpCircle,
  Code2,
  Eye,
  BookOpen,
  PanelLeftOpen,
  ChevronDown,
  MessageSquare,
} from 'lucide-react';
import { cn } from './lib/utils';
import { DatasetPreviewModal } from './components/DatasetPreviewModal';
import { CodeExportModal } from './components/CodeExportModal';
import { WelcomeTour } from './components/WelcomeTour';
import { SpotlightTour, TourStep } from './components/SpotlightTour';
import { ArchitectureSelectionHub } from './components/ArchitectureSelectionHub';
import { ModelConfigurationPage } from './components/ModelConfigurationPage';
import { ARCHITECTURE_METADATA } from './lib/architectureConfig';
import type { ChatMessage, SimulationContextSnapshot } from './components/AIChatDrawer';
import {
  clampEpochsForDataset,
  getDatasetEpochSpec,
  RuntimeTrace,
  TICKS_PER_EPOCH,
} from './lib/traceConfig';
import {
  buildTraceSeriesUpToStep,
  CNNProbeData,
  DQNProbeData,
  GANProbeData,
  getCachedProbe,
  getCachedTrace,
  interpolateLayerStats,
  interpolateTracePoint,
  loadProbeByEntry,
  loadTraceByEntry,
  MLPProbeData,
  resolveTraceEntry,
  RNNProbeData,
  snapHyperparamsToRecordedTrace,
  TraceProbeData,
  TransformerProbeData,
} from './lib/traceStore';
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
} from './components/ui/dropdown-menu';

const CustomModelVisualizer = lazy(() =>
  import('./components/visualizers/CustomModelVisualizer').then((m) => ({
    default: m.CustomModelVisualizer,
  }))
);

const GlossaryPanel = lazy(() =>
  import('./components/GlossaryPanel').then((m) => ({
    default: m.GlossaryPanel,
  }))
);

const AIChatDrawer = lazy(() =>
  import('./components/AIChatDrawer').then((m) => ({
    default: m.AIChatDrawer,
  }))
);

const WELCOME_SEEN_KEY = 'neuralsight_welcome_seen';

const TOUR_STEPS: Partial<Record<Architecture, TourStep[]>> = {
  'Standard NN': [
    { id: 'tour-neuron', title: 'This is a Neuron', description: 'It receives inputs, multiplies them by weights, adds a bias, and passes the result through an activation function.' },
    { id: 'tour-weight', title: 'This is a Weight', description: 'The connections between neurons. Thicker or brighter lines mean the model has learned a stronger relationship.' },
    { id: 'tour-layer-gap', title: 'Fully Connected Layer', description: 'Notice how every neuron in a layer connects to every neuron in the next. This dense web helps standard neural networks learn complex functions.' }
  ],
  'CNN': [
    { id: 'tour-cnn-filter', title: 'Convolutional Filter/Kernel', description: 'Instead of connecting everything, a small filter slides across the image. It looks for local patterns like edges, curves, and textures.' },
    { id: 'tour-cnn-pool', title: 'Max Pooling Operation', description: 'This operation shrinks the feature maps, keeping only the strongest signals. It helps the network become robust to small shifts or distortions.' }
  ],
  'Transformer': [
    { id: 'tour-transformer-attention', title: 'Self-Attention Mechanism', description: 'This dense web shows how every word "looks" at every other word. Attention allows the model to understand context and relationships regardless of distance.' }
  ],
  'RNN': [
    { id: 'tour-rnn-cell', title: 'RNN Cell', description: 'Unlike standard networks, RNN cells process inputs one by one, updating their internal state at each step to maintain memory.' },
    { id: 'tour-rnn-hidden-state', title: 'Hidden State', description: 'This carries the "memory" from previous steps forward. It allows the network to remember context, but can struggle with long-term dependencies (Vanishing Gradients).' }
  ],
  'GAN': [
    { id: 'tour-gan-latent', title: 'Latent Noise Vector (z)', description: 'Continuous noise sampled from Gaussian distribution z ~ N(0, I). In Inference mode, drag the morph slider to smoothly interpolate through the latent manifold and generate new variations.' },
    { id: 'tour-gan-generator', title: 'The Generator G(z)', description: 'Uses Transposed Convolutions to synthesize images without ever seeing real photos! It learns purely through feedback from the Discriminator.' },
    { id: 'tour-gan-output', title: 'Generated Synthetic Sample & Diversity', description: 'Watch the pixels evolve from static fuzz to crisp features. In healthy training, the 2x2 batch grid shows distinct diverse outputs; in Mode Collapse, all batch tiles become identical clones.' },
    { id: 'tour-gan-discriminator', title: 'The Discriminator D(x)', description: 'A convolutional network that evaluates real images D(x) and fakes D(G(z)). Watch its real vs. fake score meters: D wants D(x)=100% and D(G(z))=0%, while G fights to push D(G(z)) up.' },
    { id: 'tour-gan-minimax', title: 'Minimax Game & 50-50 Nash Equilibrium', description: 'G and D push this tug-of-war bar back and forth. At optimal Nash Equilibrium, G matches real data perfectly, leaving D to guess at random: D(x) = D(G(z)) = 0.50 (50/50 balance)!' }
  ],
  'DQN': [
    { id: 'tour-dqn-env', title: 'The Environment', description: 'The simulated world where the agent operates. It provides the current state and gives rewards based on the agent\'s actions.' },
    { id: 'tour-dqn-qvals', title: 'Q-Values', description: 'The neural network predicts the expected future reward (Q-value) for each possible action. The agent usually picks the action with the highest Q-value.' }
  ]
};

export type ViewStage = 'select-arch' | 'configure' | 'studio';

export default function App() {
  const getInitialParam = (key: string, fallback: string) => {
    if (typeof window !== 'undefined') {
      const p = new URLSearchParams(window.location.search).get(key);
      return p || fallback;
    }
    return fallback;
  };

  // Start on the Architecture Selection Hub unless deep-linked via URL params.
  // `view` wins over `arch` so ?arch=CNN&view=configure reaches Setup rather than Studio.
  const [viewStage, setViewStage] = useState<ViewStage>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      const view = params.get('view');
      if (view === 'configure') {
        return 'configure';
      }
      if (view === 'studio' || params.has('arch')) {
        return 'studio';
      }
    }
    return 'select-arch';
  });

  const [architecture, setArchitecture] = useState<Architecture>(() => {
    return getInitialParam('arch', 'Standard NN') as Architecture;
  });

  const [isSidebarOpen, setIsSidebarOpen] = useState(() => {
    if (typeof window !== 'undefined') {
      return window.innerWidth >= 768;
    }
    return true;
  });

  const [mode, setMode] = useState<Mode>('Train');

  const [dataSource, setDataSource] = useState<DataSource>(() => {
    const initialArch = getInitialParam('arch', 'Standard NN') as Architecture;
    const archDefaultDataset =
      ARCHITECTURE_METADATA[initialArch]?.dataSources[0]?.id ?? 'Iris Flowers (Classification)';
    return getInitialParam('dataset', archDefaultDataset) as DataSource;
  });

  const [useCase, setUseCase] = useState<UseCase>(() => {
    const initialArch = getInitialParam('arch', 'Standard NN') as Architecture;
    const archDefaultDataset =
      ARCHITECTURE_METADATA[initialArch]?.dataSources[0]?.id ?? 'Iris Flowers (Classification)';
    const initialDataset = getInitialParam('dataset', archDefaultDataset) as DataSource;
    const spec = getDatasetEpochSpec(initialDataset, initialArch);
    const defaultTask =
      spec.metricSet === 'regression'
        ? 'Regression'
        : ARCHITECTURE_METADATA[initialArch]?.useCases[0]?.id ?? 'Classification';
    return getInitialParam('task', defaultTask) as UseCase;
  });

  const [customModelFile, setCustomModelFile] = useState<File | null>(null);

  const [hyperparams, setHyperparams] = useState<Hyperparameters>(() => {
    const initialArch = getInitialParam('arch', 'Standard NN') as Architecture;
    const archDefaultDataset =
      ARCHITECTURE_METADATA[initialArch]?.dataSources[0]?.id ?? 'Iris Flowers (Classification)';
    const initialDataset = getInitialParam('dataset', archDefaultDataset) as DataSource;
    const spec = getDatasetEpochSpec(initialDataset, initialArch);
    const params = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
    const baseInitial: Hyperparameters = {
      learningRate: 0.01,
      batchSize: 32,
      epochs: spec.defaultEpochs,
      layers: 4,
      lossFunction: spec.defaultLoss,
      optimizer: 'Adam',
      failureMode: 'None',
      attentionHeads: 2,
      convLayers: 2,
      poolingType: 'Max',
      stride: 1,
      rnnCellType: 'LSTM',
      rnnUnrollSteps: 5,
      dqnExplorationSchedule: 'Standard',
      dqnDiscountFactor: 0.90,
      mlpNeuronsPerLayer: 8,
    };
    const urlPatch: Partial<Hyperparameters> = {};
    if (params) {
      const lrRaw = params.get('lr');
      if (lrRaw !== null) {
        const lr = parseFloat(lrRaw);
        if (!Number.isNaN(lr)) urlPatch.learningRate = lr;
      }
      const bsRaw = params.get('bs');
      if (bsRaw !== null) {
        const bs = parseInt(bsRaw, 10);
        if (!Number.isNaN(bs)) urlPatch.batchSize = bs;
      }
      const optRaw = params.get('opt');
      if (optRaw) urlPatch.optimizer = optRaw as any;
      const lossRaw = params.get('loss');
      if (lossRaw) urlPatch.lossFunction = lossRaw as any;
      const epochsRaw = params.get('epochs');
      if (epochsRaw) {
        const parsedEpochs = parseInt(epochsRaw, 10);
        if (!Number.isNaN(parsedEpochs)) {
          urlPatch.epochs = clampEpochsForDataset(initialDataset, parsedEpochs, initialArch);
        }
      }
    }
    if (Object.keys(urlPatch).length === 0) {
      return baseInitial;
    }
    return snapHyperparamsToRecordedTrace(initialArch, initialDataset, baseInitial, urlPatch).next;
  });

  const [showCodeExport, setShowCodeExport] = useState(false);
  const [previewDataSource, setPreviewDataSource] = useState<DataSource | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [step, setStep] = useState(0);
  const [speed, setSpeed] = useState(1000);

  const [metricsData, setMetricsData] = useState<
    { step: number; loss: number; accuracy: number; valLoss?: number; valAccuracy?: number }[]
  >([]);

  const activeTraceMatch = React.useMemo(
    () => resolveTraceEntry(architecture, dataSource, hyperparams),
    [
      architecture,
      dataSource,
      hyperparams.learningRate,
      hyperparams.batchSize,
      hyperparams.optimizer,
      hyperparams.lossFunction,
      hyperparams.failureMode,
      hyperparams.convLayers,
      hyperparams.poolingType,
      hyperparams.stride,
      hyperparams.layers,
      hyperparams.mlpNeuronsPerLayer,
      hyperparams.rnnCellType,
      hyperparams.rnnUnrollSteps,
      hyperparams.attentionHeads,
      hyperparams.dqnExplorationSchedule,
      hyperparams.dqnDiscountFactor,
    ]
  );

  const [activeTrace, setActiveTrace] = useState<RuntimeTrace | null>(() =>
    activeTraceMatch.entry ? getCachedTrace(activeTraceMatch.entry.runId) : null
  );
  const [activeProbe, setActiveProbe] = useState<TraceProbeData | null>(() =>
    activeTraceMatch.entry ? getCachedProbe(activeTraceMatch.entry.runId) : null
  );
  const [traceLoadState, setTraceLoadState] = useState<'idle' | 'loading' | 'loaded' | 'error'>(() => {
    if (!activeTraceMatch.entry) {
      return architecture === 'Custom Model' || dataSource === 'Text Prompt' ? 'idle' : 'error';
    }
    return getCachedTrace(activeTraceMatch.entry.runId) ? 'loaded' : 'loading';
  });

  const [showWelcome, setShowWelcome] = useState(false);
  const [showGlossary, setShowGlossary] = useState(false);
  const [showChat, setShowChat] = useState(false);
  const [pendingTutorPrompt, setPendingTutorPrompt] = useState<string | null>(null);
  const [chatThreads, setChatThreads] = useState<Record<string, ChatMessage[]>>({});
  const [activeSpotlightArch, setActiveSpotlightArch] = useState<Architecture | null>(null);

  const closeSpotlight = useCallback(() => {
    setActiveSpotlightArch(null);
  }, []);

  const closeWelcome = () => {
    window.localStorage.setItem(WELCOME_SEEN_KEY, '1');
    setShowWelcome(false);
  };

  const handleAskTutor = useCallback((prompt: string) => {
    setShowGlossary(false);
    setPendingTutorPrompt(prompt);
    setShowChat(true);
  }, []);

  const handleConsumePendingPrompt = useCallback(() => {
    setPendingTutorPrompt(null);
  }, []);

  const matchedTrace =
    activeTrace && activeTrace.runId === activeTraceMatch.entry?.runId ? activeTrace : null;
  const matchedProbe =
    traceLoadState === 'loaded' &&
    activeProbe &&
    activeProbe.runId === activeTraceMatch.entry?.runId
      ? activeProbe
      : null;

  const effectiveMaxEpochs = React.useMemo(() => {
    const spec = getDatasetEpochSpec(dataSource, architecture);
    const clamped = clampEpochsForDataset(
      dataSource,
      hyperparams.epochs || spec.defaultEpochs,
      architecture
    );
    return matchedTrace ? Math.min(clamped, matchedTrace.epochsRecorded) : clamped;
  }, [architecture, dataSource, hyperparams.epochs, matchedTrace]);

  React.useEffect(() => {
    let cancelled = false;
    setStep(0);

    const entry = activeTraceMatch.entry;
    if (!entry) {
      setActiveTrace(null);
      setActiveProbe(null);
      setTraceLoadState(
        architecture === 'Custom Model' || dataSource === 'Text Prompt' ? 'idle' : 'error'
      );
      return;
    }

    const cached = getCachedTrace(entry.runId);
    if (cached) {
      setActiveTrace(cached);
      setTraceLoadState('loaded');
    } else {
      setActiveTrace(null);
      setTraceLoadState('loading');
      void loadTraceByEntry(entry).then((loaded) => {
        if (!cancelled) {
          setActiveTrace(loaded);
          setTraceLoadState(loaded ? 'loaded' : 'error');
        }
      });
    }

    const cachedProbe = getCachedProbe(entry.runId);
    if (cachedProbe) {
      setActiveProbe(cachedProbe);
    } else {
      setActiveProbe(null);
      void loadProbeByEntry(entry).then((loaded) => {
        if (!cancelled) {
          setActiveProbe(loaded);
        }
      });
    }

    return () => {
      cancelled = true;
    };
  }, [activeTraceMatch.hash, architecture, dataSource]);

  const resetSimulation = useCallback(() => {
    setIsPlaying(false);
    setStep(0);
    if (mode === 'Train' && matchedTrace) {
      const pt = interpolateTracePoint(matchedTrace, 0);
      setMetricsData([{ ...pt, accuracy: pt.accuracy ?? 0 }]);
    } else {
      setMetricsData([]);
    }
  }, [mode, matchedTrace]);

  const handleRunScenario = useCallback(
    (patch: Partial<Hyperparameters>, autoPlay = true) => {
      const { next: nextHyperparams, entry: nextEntry } = snapHyperparamsToRecordedTrace(
        architecture,
        dataSource,
        hyperparams,
        patch
      );
      setHyperparams(nextHyperparams);
      setStep(0);
      const nextCached = nextEntry ? getCachedTrace(nextEntry.runId) : null;
      if (mode === 'Train' && nextCached) {
        const pt = interpolateTracePoint(nextCached, 0);
        setMetricsData([{ ...pt, accuracy: pt.accuracy ?? 0 }]);
      } else {
        setMetricsData([]);
      }
      setIsPlaying(autoPlay);
    },
    [architecture, dataSource, mode, hyperparams]
  );

  const handleDataSourceChange = useCallback(
    (nextDataset: DataSource) => {
      setDataSource(nextDataset);
      const spec = getDatasetEpochSpec(nextDataset, architecture);
      setHyperparams((prev) => {
        const { next } = snapHyperparamsToRecordedTrace(architecture, nextDataset, prev, {
          epochs: spec.defaultEpochs,
          lossFunction: spec.defaultLoss,
        });
        return next;
      });
      const meta = ARCHITECTURE_METADATA[architecture];
      if (spec.metricSet === 'regression' && meta.useCases.some((u) => u.id === 'Regression')) {
        setUseCase('Regression');
      } else if (
        spec.metricSet === 'classification' &&
        meta.useCases.some((u) => u.id === 'Classification')
      ) {
        setUseCase('Classification');
      } else if (
        spec.metricSet === 'lm' &&
        meta.useCases.some((u) => u.id === 'Generation')
      ) {
        setUseCase('Generation');
      }
    },
    [architecture]
  );

  // Handler when user picks an architecture card on Stage 1
  const handleSelectArchitectureFromHub = (newArch: Architecture) => {
    const meta = ARCHITECTURE_METADATA[newArch];
    setArchitecture(newArch);
    if (meta.useCases.length > 0) {
      setUseCase(meta.useCases[0].id);
    }
    const firstDataset = meta.dataSources[0]?.id;
    const baseTopologyReset: Partial<Hyperparameters> = {
      failureMode: 'None',
      learningRate: 0.01,
      batchSize: 32,
      optimizer: 'Adam',
      layers: 4,
      mlpNeuronsPerLayer: 8,
      convLayers: 2,
      poolingType: 'Max',
      stride: 1,
      attentionHeads: 2,
      rnnCellType: 'LSTM',
      rnnUnrollSteps: 5,
      dqnExplorationSchedule: 'Standard',
      dqnDiscountFactor: 0.90,
    };
    if (firstDataset) {
      setDataSource(firstDataset);
      const spec = getDatasetEpochSpec(firstDataset, newArch);
      setHyperparams((prev) => ({
        ...prev,
        ...baseTopologyReset,
        epochs: spec.defaultEpochs,
        lossFunction: spec.defaultLoss,
      }));
    } else {
      setHyperparams((prev) => ({ ...prev, ...baseTopologyReset }));
    }
    setIsPlaying(false);
    setStep(0);
    setViewStage('configure');
  };

  const stepForward = useCallback(() => {
    setStep((s) => {
      if (mode === 'Train') {
        const maxTick = effectiveMaxEpochs * TICKS_PER_EPOCH;
        return Math.min(maxTick, s + 1);
      }
      return s + 1;
    });
  }, [mode, effectiveMaxEpochs]);
  const stepBackward = useCallback(() => setStep((s) => Math.max(0, s - 1)), []);
  const handleSeekStep = useCallback(
    (nextStep: number) => {
      const maxTick = effectiveMaxEpochs * TICKS_PER_EPOCH;
      setStep(Math.max(0, Math.min(maxTick, Math.floor(nextStep))));
    },
    [effectiveMaxEpochs]
  );

  // Simulation loop
  React.useEffect(() => {
    let interval: NodeJS.Timeout;

    if (isPlaying) {
      interval = setInterval(() => {
        setStep((s) => {
          if (mode === 'Train') {
            const maxTick = effectiveMaxEpochs * TICKS_PER_EPOCH;
            if (s + 1 > maxTick) {
              setIsPlaying(false);
              return s;
            }
          }
          return s + 1;
        });
      }, speed);
    }
    return () => clearInterval(interval);
  }, [isPlaying, speed, mode, effectiveMaxEpochs]);

  // Metrics update
  React.useEffect(() => {
    if (mode === 'Train' && matchedTrace) {
      const series = buildTraceSeriesUpToStep(matchedTrace, step).map((pt) => ({
        ...pt,
        accuracy: pt.accuracy ?? 0,
      }));
      setMetricsData(series);
      return;
    }

    setMetricsData([]);
  }, [step, mode, matchedTrace]);

  const activeLayerStats = React.useMemo(() => {
    if (mode !== 'Train' || !matchedTrace) {
      return undefined;
    }
    return interpolateLayerStats(matchedTrace, step);
  }, [mode, matchedTrace, step]);

  const latestMetricPoint = metricsData[metricsData.length - 1];

  const renderVisualizer = () => {
    switch (architecture) {
      case 'CNN':
        return (
          <CNNVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            useCase={useCase}
            dataSource={dataSource}
            isPlaying={isPlaying}
            layerStats={activeLayerStats}
            latestMetrics={latestMetricPoint}
            probeData={mode === 'Train' ? (matchedProbe as CNNProbeData | null) : null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'Transformer':
        return (
          <TransformerVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            dataSource={dataSource}
            isPlaying={isPlaying}
            layerStats={activeLayerStats}
            probeData={mode === 'Train' ? (matchedProbe as TransformerProbeData | null) : null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'DQN':
        return (
          <RLVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            dataSource={dataSource}
            latestMetrics={latestMetricPoint}
            probeData={mode === 'Train' ? (matchedProbe as DQNProbeData | null) : null}
            isSpotlightOpen={activeSpotlightArch !== null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'Standard NN':
        return (
          <StandardNNVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            useCase={useCase}
            dataSource={dataSource}
            layerStats={activeLayerStats}
            probeData={mode === 'Train' ? (matchedProbe as MLPProbeData | null) : null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'GAN':
        return (
          <GANVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            useCase={useCase}
            dataSource={dataSource}
            latestMetrics={latestMetricPoint}
            probeData={mode === 'Train' ? (matchedProbe as GANProbeData | null) : null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'RNN':
        return (
          <RNNVisualizer
            hyperparams={hyperparams}
            step={step}
            mode={mode}
            dataSource={dataSource}
            layerStats={activeLayerStats}
            probeData={mode === 'Train' ? (matchedProbe as RNNProbeData | null) : null}
            onAskTutor={handleAskTutor}
          />
        );
      case 'Custom Model':
        return (
          <Suspense
            fallback={
              <div className="flex items-center justify-center h-full text-xs text-slate-400">
                Loading Graph Inspector...
              </div>
            }
          >
            <CustomModelVisualizer file={customModelFile} setFile={setCustomModelFile} />
          </Suspense>
        );
      default:
        return null;
    }
  };

  const simulationContext: SimulationContextSnapshot = React.useMemo(() => {
    const latest = metricsData.length > 0 ? metricsData[metricsData.length - 1] : null;
    const first = metricsData.length > 2 ? metricsData[0] : null;
    const metricSet = getDatasetEpochSpec(dataSource, architecture).metricSet;
    const isRegression = metricSet === 'regression';
    const isRL = metricSet === 'rl';
    let recentTrend = '';
    if (latest) {
      if (Number.isNaN(latest.loss)) {
        recentTrend = 'loss diverged to NaN';
      } else if (first && !Number.isNaN(first.loss)) {
        const scorePart = isRL
          ? `mean reward ${first.accuracy.toFixed(1)} -> ${latest.accuracy.toFixed(1)}`
          : isRegression
          ? `R² ${first.accuracy.toFixed(3)} -> ${latest.accuracy.toFixed(3)}`
          : `accuracy ${(first.accuracy * 100).toFixed(1)}% -> ${(latest.accuracy * 100).toFixed(1)}%`;
        recentTrend = `over last ${metricsData.length} points: ${isRL ? 'TD loss' : 'loss'} ${first.loss.toFixed(2)} -> ${latest.loss.toFixed(2)}, ${scorePart}`;
      }
    }
    return {
      architecture,
      mode,
      useCase,
      dataSource,
      step,
      hyperparams,
      latestMetrics: latest,
      recentTrend,
    };
  }, [architecture, mode, useCase, dataSource, step, hyperparams, metricsData]);

  const handleChatMessagesChange = useCallback<React.Dispatch<React.SetStateAction<ChatMessage[]>>>(
    (updater) => {
      setChatThreads((prev) => {
        const current = prev[architecture] ?? [];
        const next = typeof updater === 'function' ? updater(current) : updater;
        return { ...prev, [architecture]: next };
      });
    },
    [architecture]
  );

  // Global modals available across all stages
  const renderGlobalModals = () => (
    <>
      {previewDataSource && (
        <DatasetPreviewModal
          dataSource={previewDataSource}
          onClose={() => setPreviewDataSource(null)}
        />
      )}
      {showGlossary && (
        <Suspense fallback={null}>
          <GlossaryPanel onClose={() => setShowGlossary(false)} architecture={architecture} />
        </Suspense>
      )}
      {showCodeExport && (
        <CodeExportModal
          onClose={() => setShowCodeExport(false)}
          architecture={architecture}
          hyperparams={hyperparams}
          useCase={useCase}
          dataSource={dataSource}
        />
      )}
    </>
  );

  // STAGE 1: Architecture Selection Feature Cards Hub
  if (viewStage === 'select-arch') {
    return (
      <>
        <ArchitectureSelectionHub
          selectedArchitecture={architecture}
          onSelectArchitecture={handleSelectArchitectureFromHub}
          onOpenGlossary={() => setShowGlossary(true)}
        />
        {renderGlobalModals()}
      </>
    );
  }

  // STAGE 2: Use Case, Target Distribution & Hyperparameters Configuration Page
  if (viewStage === 'configure') {
    return (
      <>
        <ModelConfigurationPage
          architecture={architecture}
          mode={mode}
          setMode={setMode}
          useCase={useCase}
          setUseCase={setUseCase}
          dataSource={dataSource}
          setDataSource={handleDataSourceChange}
          hyperparams={hyperparams}
          setHyperparams={setHyperparams}
          customModelFile={customModelFile}
          setCustomModelFile={setCustomModelFile}
          onBackToArchitectures={() => setViewStage('select-arch')}
          onLaunchStudio={() => {
            resetSimulation();
            setViewStage('studio');
          }}
          onPreviewDataSource={(ds) => setPreviewDataSource(ds)}
          onOpenGlossary={() => setShowGlossary(true)}
        />
        {renderGlobalModals()}
      </>
    );
  }

  // STAGE 3: Interactive Simulation Studio
  return (
    <div className="flex h-screen w-full bg-slate-950 text-slate-200 overflow-hidden font-sans relative">
      {/* Mobile Sidebar Backdrop */}
      {isSidebarOpen && (
        <div
          className="fixed inset-0 bg-slate-950/80 z-40 md:hidden backdrop-blur-sm"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      <div
        className={cn(
          "fixed md:relative z-40 h-full transition-all duration-300 shadow-2xl md:shadow-none",
          isSidebarOpen
            ? "translate-x-0 md:ml-0"
            : "-translate-x-full md:translate-x-0 md:-ml-64"
        )}
      >
        <Sidebar
          onClose={() => setIsSidebarOpen(false)}
          architecture={architecture}
          setArchitecture={setArchitecture}
          mode={mode}
          setMode={setMode}
          useCase={useCase}
          setUseCase={setUseCase}
          dataSource={dataSource}
          setDataSource={handleDataSourceChange}
          hyperparams={hyperparams}
          setHyperparams={setHyperparams}
          resetSimulation={resetSimulation}
          onRunScenario={handleRunScenario}
          onPreviewDataSource={(d) => setPreviewDataSource(d)}
          customModelFile={customModelFile}
          setCustomModelFile={setCustomModelFile}
          onOpenArchHub={() => {
            setIsPlaying(false);
            setViewStage('select-arch');
          }}
          onOpenConfigPage={() => {
            setIsPlaying(false);
            setViewStage('configure');
          }}
          maxRecordedEpochs={matchedTrace?.epochsRecorded}
        />
      </div>

      <div className="flex-1 flex flex-col relative min-h-0 min-w-0 bg-slate-950">
        {/* Studio Top Header Bar */}
        <header className="h-14 border-b border-slate-800/80 bg-slate-900/90 backdrop-blur-md px-3 sm:px-5 flex items-center justify-between shrink-0 z-30">
          {/* Left: Sidebar Expand Toggle & Active Architecture Model Indicator */}
          <div className="flex items-center gap-2.5 sm:gap-3 min-w-0">
            {!isSidebarOpen && (
              <button
                onClick={() => setIsSidebarOpen(true)}
                className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700/80 transition-colors shadow-sm shrink-0 cursor-pointer"
                title="Expand Stages & Inspector Sidebar"
                aria-label="Expand Stages & Inspector Sidebar"
              >
                <PanelLeftOpen className="w-4 h-4 text-indigo-400" />
              </button>
            )}

            <div className="flex items-center gap-2 text-xs font-medium text-slate-400 min-w-0">
              <span className="w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
              <span className="text-white font-semibold tracking-tight text-sm shrink-0">
                {ARCHITECTURE_METADATA[architecture]?.title || architecture}
              </span>
              {ARCHITECTURE_METADATA[architecture]?.fullName && (
                <>
                  <span className="text-slate-600 hidden sm:inline" aria-hidden="true">
                    ·
                  </span>
                  <span className="text-slate-400 hidden sm:inline truncate">
                    {ARCHITECTURE_METADATA[architecture].fullName}
                  </span>
                </>
              )}
            </div>
          </div>

          {/* Right Studio Action Controls: Grouped Learn Menu + AI Tutor + Primary Code Action */}
          <div className="flex items-center gap-2 shrink-0">
            {architecture !== 'Custom Model' && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button
                    className={cn(
                      "flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium transition-all border cursor-pointer whitespace-nowrap",
                      showGlossary || activeSpotlightArch !== null
                        ? "bg-indigo-600/20 text-indigo-200 border-indigo-500/50"
                        : "bg-slate-800/90 text-slate-300 hover:text-white hover:bg-slate-700/90 border-slate-700/80"
                    )}
                    aria-label="Open learning resources menu"
                  >
                    <BookOpen className="w-3.5 h-3.5 text-indigo-400" />
                    <span>Learn</span>
                    <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  <DropdownMenuItem
                    onSelect={() => {
                      setShowChat(false);
                      setShowGlossary(true);
                    }}
                  >
                    <BookOpen className="w-3.5 h-3.5 text-indigo-400" />
                    <span>Docs, TLDR &amp; Glossary</span>
                  </DropdownMenuItem>
                  {TOUR_STEPS[architecture] && (
                    <DropdownMenuItem onSelect={() => setActiveSpotlightArch(architecture)}>
                      <Eye className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Canvas Spotlight Tour</span>
                    </DropdownMenuItem>
                  )}
                  <DropdownMenuSeparator />
                  <DropdownMenuItem onSelect={() => setShowWelcome(true)}>
                    <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
                    <span>Quick-Start Guide</span>
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            )}

            <button
              onClick={() => {
                setShowGlossary(false);
                setShowChat(true);
              }}
              className={cn(
                "flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium transition-all border cursor-pointer whitespace-nowrap",
                showChat
                  ? "bg-indigo-600/20 text-indigo-200 border-indigo-500/50"
                  : "bg-slate-800/90 text-slate-300 hover:text-white hover:bg-slate-700/90 border-slate-700/80"
              )}
              aria-label="Open AI Tutor chat"
              title="Ask AI Tutor about this simulation"
            >
              <MessageSquare className="w-3.5 h-3.5 text-indigo-400" />
              <span>AI Tutor</span>
            </button>

            <button
              onClick={() => setShowCodeExport(true)}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold text-white bg-indigo-600 hover:bg-indigo-500 transition-all shadow-sm cursor-pointer whitespace-nowrap"
              title="Export PyTorch / Keras / ONNX Code"
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>Code</span>
            </button>
          </div>
        </header>

        {/* Main Interactive Canvas with Subtle Dot-Grid Surface */}
        <div className="flex-1 relative flex min-h-0 min-w-0 bg-dot-grid-subtle">
          <div className="flex-1 relative min-w-0 overflow-y-auto">
            {renderVisualizer()}
          </div>
        </div>

        {/* Bottom Panel: Compact Playback Controls & Floating Metrics HUD */}
        {architecture !== 'Custom Model' && (
          <>
            {dataSource !== 'Text Prompt' && (
              <MetricsHUD
                data={metricsData}
                isOverfitting={hyperparams.failureMode === 'Overfitting'}
                failureMode={hyperparams.failureMode}
                architecture={architecture}
                step={step}
                mode={mode}
                epochs={effectiveMaxEpochs}
                metricSet={getDatasetEpochSpec(dataSource, architecture).metricSet}
                traceStatus={matchedTrace?.status}
                traceLoadError={traceLoadState === 'error'}
              />
            )}

            <div className="relative h-16 flex items-center justify-center bg-slate-900/95 border-t border-slate-800/80 z-20 shrink-0 shadow-[0_-4px_25px_rgba(2,6,23,0.7)] px-4">
              <div className="w-full max-w-xl">
                <PlaybackControls
                  isPlaying={isPlaying}
                  togglePlay={() => setIsPlaying((p) => !p)}
                  stepForward={stepForward}
                  stepBackward={stepBackward}
                  reset={resetSimulation}
                  speed={speed}
                  setSpeed={setSpeed}
                  step={step}
                  maxEpochs={effectiveMaxEpochs}
                  onSeek={handleSeekStep}
                  unitLabel={
                    getDatasetEpochSpec(dataSource, architecture).metricSet === 'rl'
                      ? 'Episode'
                      : 'Epoch'
                  }
                  showScrubber={mode === 'Train' && dataSource !== 'Text Prompt'}
                />
              </div>
            </div>
          </>
        )}
      </div>

      {renderGlobalModals()}

      {showChat && (
        <Suspense fallback={null}>
          <AIChatDrawer
            onClose={() => setShowChat(false)}
            simulationContext={simulationContext}
            messages={chatThreads[architecture] ?? []}
            onMessagesChange={handleChatMessagesChange}
            pendingPrompt={pendingTutorPrompt}
            onConsumePendingPrompt={handleConsumePendingPrompt}
          />
        </Suspense>
      )}

      <SpotlightTour
        steps={activeSpotlightArch ? TOUR_STEPS[activeSpotlightArch] || [] : []}
        isOpen={activeSpotlightArch !== null && !showWelcome}
        onComplete={closeSpotlight}
      />
      {showWelcome && <WelcomeTour onClose={closeWelcome} architecture={architecture} />}
    </div>
  );
}
