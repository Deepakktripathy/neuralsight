import React, { useMemo, useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Hyperparameters, Mode, DataSource } from '../../types';
import { PREDEFINED_PROMPTS } from '../../lib/prompts';
import { TransformerDataIngestion } from './TransformerDataIngestion';
import { TransformerConceptA } from './TransformerConceptA';
import { TransformerConceptB } from './TransformerConceptB';
import type { TraceLayerStat } from '../../lib/traceConfig';
import { TICKS_PER_EPOCH } from '../../lib/traceConfig';
import type { TransformerProbeData } from '../../lib/traceStore';
import { LayerStatsStrip } from './LayerStatsStrip';
import { TransformerGuideModal } from './TransformerGuideModal';
import { Compass, Layers, BookOpen } from 'lucide-react';

interface TransformerVisualizerProps {
  hyperparams: Hyperparameters;
  step: number;
  mode: Mode;
  dataSource: DataSource;
  layerStats?: TraceLayerStat[];
  probeData?: TransformerProbeData | null;
  onAskTutor?: (prompt: string) => void;
}

type ConceptView = 'concept_a' | 'concept_b';

export const TransformerVisualizer: React.FC<TransformerVisualizerProps> = ({ 
  hyperparams, 
  step, 
  mode, 
  dataSource,
  layerStats,
  probeData,
  onAskTutor,
}) => {
  const [selectedPromptIdx, setSelectedPromptIdx] = useState(0);
  const [showIngestion, setShowIngestion] = useState(true);
  const [selectedConcept, setSelectedConcept] = useState<ConceptView>('concept_a');
  const [showGuideModal, setShowGuideModal] = useState(false);

  // Re-run ingestion when dataSource or prompt changes
  useEffect(() => {
    setShowIngestion(true);
  }, [selectedPromptIdx, dataSource]);

  const activePrompt = dataSource === 'Text Prompt' ? PREDEFINED_PROMPTS[selectedPromptIdx] : null;
  
  const defaultTextForSource = useMemo(() => {
    if (dataSource?.includes('IMDB')) return "The acting was superb and heartwarming";
    if (dataSource?.includes('Stock')) return "142.50 144.20 143.80 146.10 148.90";
    if (dataSource?.includes('Translation')) return "The quick brown fox jumps over dog";
    return "The bank of the river overflowed";
  }, [dataSource]);

  const inputText = dataSource === 'Text Prompt' ? activePrompt!.prompt : defaultTextForSource;

  const baseTokens = useMemo(() => {
    return inputText.trim().split(/\s+/).filter(Boolean);
  }, [inputText]);

  const isGeneratingCycle = mode === 'Inference' && dataSource === 'Text Prompt';
  
  const tokens = useMemo(() => {
    if (mode === 'Train' && probeData && probeData.tokens.length > 0) {
      return probeData.tokens;
    }
    if (isGeneratingCycle && activePrompt) {
      return [...baseTokens, activePrompt.next];
    }
    return baseTokens;
  }, [baseTokens, isGeneratingCycle, activePrompt, mode, probeData]);

  const activeProbeEpoch = useMemo(() => {
    if (mode !== 'Train' || !probeData || probeData.epochs.length === 0) return null;
    const ep = Math.floor(step / TICKS_PER_EPOCH);
    const idx = Math.max(0, Math.min(probeData.epochs.length - 1, ep));
    return probeData.epochs[idx];
  }, [mode, probeData, step]);

  return (
    <div className="w-full min-h-full flex flex-col items-center justify-start p-4 relative bg-slate-950 gap-6 pb-28">
      
      {/* Background Ambience */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(99,102,241,0.08),transparent_60%)] pointer-events-none" />

      {/* Ingestion Animation */}
      <AnimatePresence>
        {showIngestion && (
          <TransformerDataIngestion 
            tokens={tokens} 
            onComplete={() => setShowIngestion(false)} 
          />
        )}
      </AnimatePresence>

      {/* Top Controls Header: Concept Switcher + Input Selector */}
      <div className="w-full max-w-5xl bg-slate-900/90 border border-slate-800 rounded-2xl p-4 backdrop-blur-md shadow-xl flex flex-col md:flex-row items-center justify-between gap-4 z-30">
        
        {/* Concept Switcher Segmented Control */}
        <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3 w-full md:w-auto">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider font-semibold hidden sm:inline">
              View:
            </span>
            <div className="flex items-center bg-slate-950 p-1 rounded-xl border border-slate-800">
              <button
                onClick={() => setSelectedConcept('concept_a')}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  selectedConcept === 'concept_a'
                    ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Compass className="w-3.5 h-3.5" />
                <span>Q-K-V & Heatmap</span>
              </button>

              <button
                onClick={() => setSelectedConcept('concept_b')}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                  selectedConcept === 'concept_b'
                    ? 'bg-emerald-600 text-white shadow-md shadow-emerald-600/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Full Architecture</span>
              </button>
            </div>
          </div>

          <button
            onClick={() => setShowGuideModal(true)}
            className="px-3 py-1.5 rounded-xl bg-indigo-500/10 hover:bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 flex items-center gap-1.5 text-xs font-semibold transition-all shadow-sm"
          >
            <BookOpen className="w-3.5 h-3.5 text-indigo-400" />
            <span>Guide</span>
          </button>
        </div>

        {/* Input Selector / Source info */}
        <div className="flex flex-col items-start md:items-end gap-1 w-full md:w-auto">
          {dataSource === 'Text Prompt' ? (
            <>
              <label className="text-[11px] text-slate-400 uppercase tracking-widest font-semibold">
                Active Prompt
              </label>
              <select
                value={selectedPromptIdx}
                onChange={(e) => setSelectedPromptIdx(parseInt(e.target.value))}
                className="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 max-w-[280px] shadow-sm cursor-pointer truncate"
              >
                {PREDEFINED_PROMPTS.map((p, idx) => (
                  <option key={idx} value={idx}>{p.prompt}</option>
                ))}
              </select>
            </>
          ) : (
            <div className="flex flex-col items-start md:items-end">
              <span className="text-[11px] text-slate-400 font-mono">Dataset Stream</span>
              <span className="text-xs text-indigo-300 font-mono font-medium truncate max-w-[280px]">
                "{inputText}"
              </span>
            </div>
          )}
        </div>

      </div>

      {mode === 'Train' && <LayerStatsStrip layerStats={layerStats} step={step} />}

      {/* Concept Visualization Canvas */}
      <div className="w-full flex justify-center z-20 pb-8">
        <AnimatePresence mode="wait">
          {selectedConcept === 'concept_a' ? (
            <motion.div
              key="concept_a"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.25 }}
              className="w-full flex justify-center"
            >
              <TransformerConceptA
                tokens={tokens}
                mode={mode}
                step={step}
                failureMode={hyperparams.failureMode}
                dataSource={dataSource}
                attentionHeads={hyperparams.attentionHeads || 2}
                probeHeads={activeProbeEpoch?.heads ?? null}
                onAskTutor={onAskTutor}
              />
            </motion.div>
          ) : (
            <motion.div
              key="concept_b"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.25 }}
              className="w-full flex justify-center"
            >
              <TransformerConceptB
                tokens={tokens}
                mode={mode}
                step={step}
                failureMode={hyperparams.failureMode}
                dataSource={dataSource}
                onAskTutor={onAskTutor}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Interactive Guide & Walkthrough Modal */}
      {showGuideModal && (
        <TransformerGuideModal
          onClose={() => setShowGuideModal(false)}
          onSelectConcept={(c) => setSelectedConcept(c)}
        />
      )}

    </div>
  );
};
