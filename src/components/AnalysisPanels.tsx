import React, { useRef, useState } from 'react';
import {
  Play,
  Sparkles,
  Upload,
  Download,
  ShieldAlert,
  CheckCircle2,
  XCircle,
  Cpu,
  Sliders,
  Eye,
  EyeOff,
  Plus,
  Trash2,
} from 'lucide-react';
import type {
  AnalysisResultsBundle,
  CellSegmentationParams,
  ChannelConfig,
  ChannelRole,
  CompartmentParams,
  LocalEngineStatus,
  MicroscopyDataset,
  NavSectionId,
  NuclearSegmentationParams,
  PixelClassifierConfig,
  PixelColocalizationConfig,
  PixelScribbleStroke,
  PreprocessingConfig,
  PunctaDetectionParams,
  SegmentationProviderId,
  TrainedRandomForestModel,
} from '../types';
import { ORGANELLE_MARKER_PRESETS } from '../importers/datasetImporter';
import { SEGMENTATION_PROVIDER_LABELS, type OnnxModelHandle } from '../segmentation/providers';
import { formatNumber, formatPercent } from '../utils/math';

export interface RightInspectorProps {
  activeSection: NavSectionId;
  dataset: MicroscopyDataset;
  bundle: AnalysisResultsBundle | null;
  preprocessing: PreprocessingConfig;
  nuclearParams: NuclearSegmentationParams;
  cellParams: CellSegmentationParams;
  adcPunctaParams: PunctaDetectionParams;
  organellePunctaParams: PunctaDetectionParams;
  compartmentParams: CompartmentParams;
  pixelColocConfig: PixelColocalizationConfig;
  overlapThreshold: number;
  distanceThresholdUm: number;
  randomizationIterations: number;
  randomizationSeed: number;
  // AI Classifier props
  aiConfig: PixelClassifierConfig;
  scribbles: PixelScribbleStroke[];
  activeAiClassId: number;
  trainedModel: TrainedRandomForestModel | null;
  isTrainingAi: boolean;
  // Local engine & ONNX
  localEngine: LocalEngineStatus;
  onnxModel: OnnxModelHandle | null;
  // Selected inspection
  selectedCellId: number | null;
  selectedPunctumId: number | null;
  // Callbacks
  onUpdateChannel: (chId: string, patch: Partial<ChannelConfig>) => void;
  onAutoContrastChannel: (chId: string) => void;
  onChangePreprocessing: (p: PreprocessingConfig) => void;
  onChangeNuclearParams: (p: NuclearSegmentationParams) => void;
  onChangeCellParams: (p: CellSegmentationParams) => void;
  onChangeAdcPunctaParams: (p: PunctaDetectionParams) => void;
  onChangeOrganellePunctaParams: (p: PunctaDetectionParams) => void;
  onChangeCompartmentParams: (p: CompartmentParams) => void;
  onChangePixelColocConfig: (p: PixelColocalizationConfig) => void;
  onChangeOverlapThreshold: (v: number) => void;
  onChangeDistanceThresholdUm: (v: number) => void;
  onChangeRandomization: (iter: number, seed: number) => void;
  onChangeAiConfig: (cfg: PixelClassifierConfig) => void;
  onChangeActiveAiClassId: (id: number) => void;
  onClearScribbles: () => void;
  onTrainAiClassifier: () => void;
  onApplyAiToPuncta: (target: 'adc' | 'organelle') => void;
  onExportAiModel: () => void;
  onImportAiModel: (file: File) => void;
  onActivateScribbleTool: () => void;
  onLoadOnnxFile: (file: File) => void;
  onRunLocalCellpose: (target: 'nuclei' | 'cells') => void;
  onRunLocalIlastik: (projectPath: string, classIdx: number, threshold: number) => void;
  onRunAnalysis: () => void;
  isRunning: boolean;
}

export const RightInspectorPanel: React.FC<RightInspectorProps> = (props) => {
  const {
    activeSection,
    dataset,
    bundle,
    preprocessing,
    nuclearParams,
    cellParams,
    adcPunctaParams,
    organellePunctaParams,
    compartmentParams,
    pixelColocConfig,
    overlapThreshold,
    distanceThresholdUm,
    randomizationIterations,
    randomizationSeed,
    aiConfig,
    scribbles,
    activeAiClassId,
    trainedModel,
    isTrainingAi,
    localEngine,
    onnxModel,
    selectedCellId,
    selectedPunctumId,
  } = props;

  const [punctaTab, setPunctaTab] = useState<'adc' | 'organelle'>('adc');
  const [newClassName, setNewClassName] = useState('');
  const [ilastikPath, setIlastikPath] = useState('');
  const [ilastikClassIdx, setIlastikClassIdx] = useState(1);
  const [ilastikThresh, setIlastikThresh] = useState(0.5);
  const aiModelInputRef = useRef<HTMLInputElement | null>(null);
  const onnxInputRef = useRef<HTMLInputElement | null>(null);

  const selectedCellRow =
    bundle && selectedCellId !== null
      ? bundle.cellRows.find((r) => r.cellId === selectedCellId) ?? null
      : null;

  const selectedPunctum =
    bundle && selectedPunctumId !== null
      ? bundle.adcPuncta.find((p) => p.id === selectedPunctumId) ?? null
      : null;

  const selectedPunctumAssocs =
    bundle && selectedPunctumId !== null
      ? Object.values(bundle.objectColocByOrganelle)
          .map((s) => s.associations.find((a) => a.adcPunctumId === selectedPunctumId))
          .filter(Boolean)
      : [];

  return (
    <aside className="w-80 shrink-0 border-l border-slate-800 bg-slate-900/90 dark:bg-slate-900/90 flex flex-col h-full overflow-hidden text-xs">
      {/* Run Analysis Action Header */}
      <div className="p-3 border-b border-slate-800 flex items-center justify-between gap-2 bg-slate-900">
        <div className="flex items-center gap-1.5 font-semibold text-slate-200">
          <Sliders className="w-3.5 h-3.5 text-teal-400" />
          <span>Parameters &amp; Inspector</span>
        </div>
        <button
          id="btn-run-analysis"
          onClick={props.onRunAnalysis}
          disabled={props.isRunning}
          className="px-2.5 py-1 rounded bg-teal-600 hover:bg-teal-500 disabled:opacity-50 text-white font-semibold flex items-center gap-1.5 shadow-sm"
        >
          <Play className="w-3 h-3 fill-current" />
          {props.isRunning ? 'Running...' : 'Run Pipeline'}
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-4">
        {/* Selected Punctum / Cell Live Inspector (Always pinned at top when selected!) */}
        {(selectedPunctum || selectedCellRow) && (
          <div className="rounded-lg border border-teal-500/40 bg-teal-950/25 p-2.5 space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-300">
              Interactive Object Inspector
            </div>
            {selectedPunctum && (
              <div className="space-y-1.5 border-b border-slate-800 pb-2">
                <div className="font-semibold text-emerald-300">
                  ADC Punctum #{selectedPunctum.id}{' '}
                  <span className="text-slate-400 font-normal">
                    (Cell {selectedPunctum.cellId ?? 'Unassigned'} • {selectedPunctum.compartment})
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1 text-[11px] text-slate-300 tabular-nums">
                  <span>Area: {selectedPunctum.areaUm2?.toFixed(2) ?? selectedPunctum.areaPx} {selectedPunctum.areaUm2 ? 'µm²' : 'px'}</span>
                  <span>SBR: {selectedPunctum.sbr.toFixed(2)}×</span>
                  <span>Mean Int: {selectedPunctum.meanIntensity.toFixed(0)}</span>
                  <span>Circularity: {selectedPunctum.circularity.toFixed(2)}</span>
                </div>
                {selectedPunctum.isUnresolvedCluster && (
                  <div className="text-[10px] text-amber-300 bg-amber-950/50 border border-amber-500/30 rounded px-1.5 py-1">
                    Flagged as potential unresolved cluster exceeding single-spot resolution criteria.
                  </div>
                )}
                {selectedPunctumAssocs.map(
                  (assoc) =>
                    assoc && (
                      <div
                        key={assoc.organelleChannelId}
                        className="text-[11px] leading-snug bg-slate-950/70 border border-slate-800 rounded p-2 text-slate-200"
                      >
                        <div className="font-semibold text-amber-300 mb-0.5">
                          Why classified ({assoc.organelleLabel}):
                        </div>
                        {assoc.explanation}
                      </div>
                    )
                )}
              </div>
            )}

            {selectedCellRow && (
              <div className="space-y-1">
                <div className="font-semibold text-teal-200">
                  Cell #{selectedCellRow.cellId}{' '}
                  <span className="text-slate-400 font-normal">
                    ({selectedCellRow.cellAreaUm2?.toFixed(1) ?? selectedCellRow.cellAreaPx} µm²)
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[11px] tabular-nums">
                  <span className="text-slate-400">Apparent Int.:</span>
                  <span className="text-right font-medium text-slate-100">
                    {formatPercent(selectedCellRow.apparentInternalizationFraction.value)}
                  </span>
                  <span className="text-slate-400">Organelle Deliv.:</span>
                  <span className="text-right font-medium text-slate-100">
                    {formatPercent(selectedCellRow.organelleDeliveryFraction.value)}
                  </span>
                  <span className="text-slate-400">Trafficking Eff.:</span>
                  <span className="text-right font-medium text-slate-100">
                    {formatPercent(selectedCellRow.traffickingEfficiency.value)}
                  </span>
                  <span className="text-slate-400">Int. Enrichment:</span>
                  <span className="text-right font-medium text-slate-100">
                    {formatNumber(selectedCellRow.intensityEnrichment.value, 2)}×
                  </span>
                  <span className="text-slate-400">Occ. Enrichment:</span>
                  <span className="text-right font-medium text-slate-100">
                    {formatNumber(selectedCellRow.occupancyAdjustedEnrichment.value, 2)}×
                  </span>
                  <span className="text-slate-400">ADC Puncta / Org:</span>
                  <span className="text-right font-medium text-slate-100">
                    {selectedCellRow.adcPunctaCount} / {selectedCellRow.organelleCount}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Section-Specific Contextual Controls */}
        {activeSection === 'pixel-classifier' && (
          <div className="space-y-3 rounded-lg border border-teal-500/40 bg-slate-950/60 p-3">
            <div className="flex items-center justify-between">
              <div className="font-semibold text-teal-300 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" />
                Browser-Native Pixel Classifier
              </div>
              <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                Random Forest
              </span>
            </div>
            <p className="text-[11px] text-slate-400 leading-snug">
              ilastik-inspired browser-native multiscale classifier (distinct from native ilastik software).
            </p>

            {/* Target Role & Anti-Circularity Guardrail */}
            <div className="space-y-1.5">
              <label className="block text-slate-300 font-medium">Target Segmentation Role</label>
              <select
                value={aiConfig.targetRole}
                onChange={(e) =>
                  props.onChangeAiConfig({
                    ...aiConfig,
                    targetRole: e.target.value as PixelClassifierConfig['targetRole'],
                  })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-slate-200"
              >
                <option value="adc_puncta">ADC Puncta Classifier</option>
                <option value="organelle">Organelle Marker Classifier</option>
                <option value="cell_membrane">Cell / Membrane Classifier</option>
                <option value="general">General Multi-Channel</option>
              </select>

              <label className="flex items-start gap-2 text-[11px] text-slate-300 pt-1">
                <input
                  type="checkbox"
                  checked={aiConfig.enforceAntiCircularity}
                  onChange={(e) =>
                    props.onChangeAiConfig({ ...aiConfig, enforceAntiCircularity: e.target.checked })
                  }
                  className="mt-0.5 accent-teal-500"
                />
                <span>
                  Enforce anti-circularity guardrail (excludes organelle channels when training ADC classifier and vice versa)
                </span>
              </label>

              {aiConfig.excludedChannelIds.length > 0 && (
                <div className="text-[10px] text-emerald-300 bg-emerald-950/40 border border-emerald-500/30 rounded px-2 py-1">
                  Excluded to prevent circular bias:{' '}
                  {aiConfig.excludedChannelIds
                    .map((id) => dataset.channels.find((c) => c.id === id)?.name ?? id)
                    .join(', ')}
                </div>
              )}
            </div>

            {/* Interactive Class Palette */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-slate-300 font-medium">Scribble Classes</span>
                <button
                  onClick={props.onActivateScribbleTool}
                  className="text-[10px] px-2 py-0.5 rounded bg-teal-600/80 hover:bg-teal-500 text-white"
                >
                  Paint on Viewer
                </button>
              </div>
              <div className="space-y-1 max-h-40 overflow-y-auto pr-1">
                {aiConfig.classes.map((cls) => {
                  const strokeCount = scribbles.filter((s) => s.classId === cls.id).length;
                  return (
                    <div
                      key={cls.id}
                      onClick={() => {
                        props.onChangeActiveAiClassId(cls.id);
                        props.onActivateScribbleTool();
                      }}
                      className={`flex items-center justify-between px-2 py-1 rounded cursor-pointer border ${
                        activeAiClassId === cls.id
                          ? 'border-teal-400 bg-teal-950/50 text-white'
                          : 'border-slate-800 bg-slate-900/70 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <span className="flex items-center gap-1.5 truncate">
                        <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: cls.color }} />
                        <span className="truncate">{cls.name}</span>
                      </span>
                      <span className="flex items-center gap-1.5 text-[10px] text-slate-400">
                        <span>{strokeCount} strokes</span>
                        {aiConfig.classes.length > 2 && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              props.onChangeAiConfig({
                                ...aiConfig,
                                classes: aiConfig.classes.filter((c) => c.id !== cls.id),
                              });
                            }}
                            className="hover:text-rose-400"
                            title="Remove class"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="flex gap-1">
                <input
                  type="text"
                  value={newClassName}
                  onChange={(e) => setNewClassName(e.target.value)}
                  placeholder="Add custom class..."
                  className="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-[11px]"
                />
                <button
                  onClick={() => {
                    if (!newClassName.trim()) return;
                    const nextId = Math.max(0, ...aiConfig.classes.map((c) => c.id)) + 1;
                    props.onChangeAiConfig({
                      ...aiConfig,
                      classes: [
                        ...aiConfig.classes,
                        { id: nextId, name: newClassName.trim(), color: '#38bdf8' },
                      ],
                    });
                    setNewClassName('');
                  }}
                  className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                >
                  <Plus className="w-3 h-3" />
                </button>
              </div>
            </div>

            {/* Forest Hyperparameters */}
            <div className="grid grid-cols-2 gap-2">
              <label className="text-[11px] text-slate-300">
                Trees
                <input
                  type="number"
                  min={4}
                  max={100}
                  value={aiConfig.nTrees}
                  onChange={(e) => props.onChangeAiConfig({ ...aiConfig, nTrees: Number(e.target.value) || 20 })}
                  className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
                />
              </label>
              <label className="text-[11px] text-slate-300">
                Max Depth
                <input
                  type="number"
                  min={3}
                  max={18}
                  value={aiConfig.maxDepth}
                  onChange={(e) => props.onChangeAiConfig({ ...aiConfig, maxDepth: Number(e.target.value) || 10 })}
                  className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
                />
              </label>
            </div>

            <label className="block text-[11px] text-slate-300">
              Foreground Class for Probability Map
              <select
                value={aiConfig.selectedForegroundClassId}
                onChange={(e) =>
                  props.onChangeAiConfig({ ...aiConfig, selectedForegroundClassId: Number(e.target.value) })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                {aiConfig.classes.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="block text-[11px] text-slate-300">
              Probability Threshold: <span className="font-mono text-teal-300">{aiConfig.probabilityThreshold.toFixed(2)}</span>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={aiConfig.probabilityThreshold}
                onChange={(e) =>
                  props.onChangeAiConfig({ ...aiConfig, probabilityThreshold: Number(e.target.value) })
                }
                className="w-full accent-teal-500"
              />
            </label>

            <div className="flex gap-1.5">
              <button
                id="btn-train-ai"
                onClick={props.onTrainAiClassifier}
                disabled={isTrainingAi}
                className="flex-1 py-1.5 rounded bg-teal-600 hover:bg-teal-500 disabled:opacity-50 text-white font-semibold"
              >
                {isTrainingAi ? 'Training RF...' : 'Train & Preview Prob'}
              </button>
              <button
                onClick={props.onClearScribbles}
                className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
                title="Clear scribbles"
              >
                Clear
              </button>
            </div>

            {trainedModel && (
              <div className="space-y-1.5 pt-2 border-t border-slate-800 text-[11px]">
                <div className="flex justify-between text-emerald-300">
                  <span>Trained Model ({trainedModel.trees.length} trees)</span>
                  <span className="font-mono">
                    OOB: {trainedModel.oobAccuracy !== null ? `${(trainedModel.oobAccuracy * 100).toFixed(1)}%` : 'N/A'}
                  </span>
                </div>
                <div className="flex gap-1.5">
                  <button
                    onClick={() => props.onApplyAiToPuncta('adc')}
                    className="flex-1 py-1 rounded bg-emerald-700/80 hover:bg-emerald-600 text-white"
                  >
                    Apply to ADC Puncta
                  </button>
                  <button
                    onClick={() => props.onApplyAiToPuncta('organelle')}
                    className="flex-1 py-1 rounded bg-rose-700/80 hover:bg-rose-600 text-white"
                  >
                    Apply to Organelles
                  </button>
                </div>
                <div className="flex gap-1.5">
                  <button
                    onClick={props.onExportAiModel}
                    className="flex-1 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center justify-center gap-1"
                  >
                    <Download className="w-3 h-3" /> Save Model JSON
                  </button>
                  <button
                    onClick={() => aiModelInputRef.current?.click()}
                    className="flex-1 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center justify-center gap-1"
                  >
                    <Upload className="w-3 h-3" /> Load JSON
                  </button>
                  <input
                    ref={aiModelInputRef}
                    type="file"
                    accept=".json"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) props.onImportAiModel(f);
                    }}
                  />
                </div>
              </div>
            )}

            {/* Native ilastik Local Engine Bridge */}
            <div className="pt-2 border-t border-slate-800 space-y-1.5">
              <div className="flex items-center justify-between font-medium text-slate-300">
                <span>Native ilastik (Local Engine)</span>
                {localEngine.ilastikAvailable ? (
                  <span className="text-emerald-400 flex items-center gap-1 text-[10px]">
                    <CheckCircle2 className="w-3 h-3" /> Ready
                  </span>
                ) : (
                  <span className="text-slate-500 flex items-center gap-1 text-[10px]">
                    <XCircle className="w-3 h-3" /> Unavailable
                  </span>
                )}
              </div>
              <input
                type="text"
                value={ilastikPath}
                onChange={(e) => setIlastikPath(e.target.value)}
                placeholder="Path to local trained .ilp file"
                disabled={!localEngine.ilastikAvailable}
                className="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-[11px] disabled:opacity-50"
              />
              <div className="grid grid-cols-2 gap-1.5">
                <input
                  type="number"
                  min={0}
                  value={ilastikClassIdx}
                  onChange={(e) => setIlastikClassIdx(Number(e.target.value))}
                  disabled={!localEngine.ilastikAvailable}
                  className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-[11px] disabled:opacity-50"
                  placeholder="Class idx"
                />
                <input
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={0.99}
                  value={ilastikThresh}
                  onChange={(e) => setIlastikThresh(Number(e.target.value))}
                  disabled={!localEngine.ilastikAvailable}
                  className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-[11px] disabled:opacity-50"
                  placeholder="Prob thresh"
                />
              </div>
              <button
                disabled={!localEngine.ilastikAvailable || !ilastikPath.trim()}
                onClick={() => props.onRunLocalIlastik(ilastikPath, ilastikClassIdx, ilastikThresh)}
                className="w-full py-1 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-slate-200"
              >
                Run Headless Native ilastik
              </button>
            </div>
          </div>
        )}

        {/* Preprocessing Controls */}
        {activeSection === 'preprocessing' && (
          <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="font-semibold text-teal-300">Track 1 — Quantitative Intensity</div>
            <p className="text-[10px] text-slate-400">
              Applied strictly for fluorescence measurement. Never uses AI restoration or destructive smoothing.
            </p>
            <label className="block text-slate-300">
              Background Subtraction
              <select
                value={preprocessing.quantitative.backgroundMethod}
                onChange={(e) =>
                  props.onChangePreprocessing({
                    ...preprocessing,
                    quantitative: {
                      ...preprocessing.quantitative,
                      backgroundMethod: e.target.value as PreprocessingConfig['quantitative']['backgroundMethod'],
                    },
                  })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                <option value="none">None (Raw Unmodified)</option>
                <option value="percentile">Low-Percentile Offset</option>
                <option value="constant">Constant Offset</option>
                <option value="rolling_ball">Rolling-Ball Background</option>
              </select>
            </label>
            {preprocessing.quantitative.backgroundMethod === 'percentile' && (
              <label className="block text-slate-300">
                Background Percentile: {preprocessing.quantitative.backgroundPercentile}%
                <input
                  type="range"
                  min={1}
                  max={35}
                  value={preprocessing.quantitative.backgroundPercentile}
                  onChange={(e) =>
                    props.onChangePreprocessing({
                      ...preprocessing,
                      quantitative: { ...preprocessing.quantitative, backgroundPercentile: Number(e.target.value) },
                    })
                  }
                  className="w-full accent-teal-500"
                />
              </label>
            )}
            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={preprocessing.quantitative.flatFieldEnabled}
                onChange={(e) =>
                  props.onChangePreprocessing({
                    ...preprocessing,
                    quantitative: { ...preprocessing.quantitative, flatFieldEnabled: e.target.checked },
                  })
                }
                className="accent-teal-500"
              />
              Flat-Field Illumination Correction
            </label>

            <div className="font-semibold text-teal-300 pt-2 border-t border-slate-800">
              Track 2 — Segmentation Enhancement
            </div>
            <label className="block text-slate-300">
              Gaussian Smoothing σ: {preprocessing.segmentation.gaussianSigma.toFixed(1)} px
              <input
                type="range"
                min={0}
                max={3.5}
                step={0.1}
                value={preprocessing.segmentation.gaussianSigma}
                onChange={(e) =>
                  props.onChangePreprocessing({
                    ...preprocessing,
                    segmentation: { ...preprocessing.segmentation, gaussianSigma: Number(e.target.value) },
                  })
                }
                className="w-full accent-teal-500"
              />
            </label>
            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={preprocessing.segmentation.hotPixelRemoval}
                onChange={(e) =>
                  props.onChangePreprocessing({
                    ...preprocessing,
                    segmentation: { ...preprocessing.segmentation, hotPixelRemoval: e.target.checked },
                  })
                }
                className="accent-teal-500"
              />
              Hot-Pixel Impulse Removal
            </label>
          </div>
        )}

        {/* Cell & Nuclear Segmentation Controls */}
        {activeSection === 'cell-segmentation' && (
          <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="font-semibold text-teal-300 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5" /> Segmentation Provider
            </div>
            <select
              value={cellParams.provider}
              onChange={(e) => {
                const prov = e.target.value as SegmentationProviderId;
                props.onChangeCellParams({ ...cellParams, provider: prov });
                props.onChangeNuclearParams({ ...nuclearParams, provider: prov });
              }}
              className="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              {(Object.keys(SEGMENTATION_PROVIDER_LABELS) as SegmentationProviderId[]).map((pid) => (
                <option key={pid} value={pid}>
                  {SEGMENTATION_PROVIDER_LABELS[pid].name} ({SEGMENTATION_PROVIDER_LABELS[pid].mode})
                </option>
              ))}
            </select>
            <p className="text-[10px] text-slate-400">
              {SEGMENTATION_PROVIDER_LABELS[cellParams.provider].description}
            </p>

            {cellParams.provider === 'local-cellpose' && (
              <div className="p-2 rounded border border-slate-700 bg-slate-900 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-slate-200">Native Cellpose Status</span>
                  {localEngine.cellposeAvailable ? (
                    <span className="text-emerald-400 text-[10px]">v{localEngine.cellposeVersion}</span>
                  ) : (
                    <span className="text-amber-400 text-[10px]">Not Installed / Disconnected</span>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <label className="text-[10px] text-slate-400">
                    Model
                    <select
                      value={cellParams.cellposeModel}
                      onChange={(e) => props.onChangeCellParams({ ...cellParams, cellposeModel: e.target.value })}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-1.5 py-0.5 text-slate-200"
                    >
                      <option value="cyto3">cyto3</option>
                      <option value="cyto2">cyto2</option>
                      <option value="nuclei">nuclei</option>
                      <option value="cpsam">cpsam (v4+)</option>
                    </select>
                  </label>
                  <label className="text-[10px] text-slate-400">
                    Diameter (px)
                    <input
                      type="number"
                      value={cellParams.cellposeDiameter ?? 60}
                      onChange={(e) =>
                        props.onChangeCellParams({ ...cellParams, cellposeDiameter: Number(e.target.value) || null })
                      }
                      className="w-full bg-slate-950 border border-slate-700 rounded px-1.5 py-0.5 text-slate-200"
                    />
                  </label>
                </div>
                <div className="flex gap-1.5">
                  <button
                    disabled={!localEngine.cellposeAvailable}
                    onClick={() => props.onRunLocalCellpose('nuclei')}
                    className="flex-1 py-1 rounded bg-teal-700 hover:bg-teal-600 disabled:opacity-40 text-white"
                  >
                    Run Cellpose Nuclei
                  </button>
                  <button
                    disabled={!localEngine.cellposeAvailable}
                    onClick={() => props.onRunLocalCellpose('cells')}
                    className="flex-1 py-1 rounded bg-teal-700 hover:bg-teal-600 disabled:opacity-40 text-white"
                  >
                    Run Cellpose Cells
                  </button>
                </div>
              </div>
            )}

            {cellParams.provider === 'onnx' && (
              <div className="p-2 rounded border border-slate-700 bg-slate-900 space-y-1.5">
                <div className="text-[10px] text-slate-300">
                  {onnxModel
                    ? `Loaded: ${onnxModel.filename} (${onnxModel.executionProvider.toUpperCase()})`
                    : 'No local .onnx model loaded (never auto-downloads remote weights).'}
                </div>
                <button
                  onClick={() => onnxInputRef.current?.click()}
                  className="w-full py-1 rounded bg-slate-800 hover:bg-slate-700 text-teal-300"
                >
                  Select Local .onnx Model File
                </button>
                <input
                  ref={onnxInputRef}
                  type="file"
                  accept=".onnx"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) props.onLoadOnnxFile(f);
                  }}
                />
              </div>
            )}

            <div className="font-semibold text-slate-200 pt-1">Classical Nuclear &amp; Cell Controls</div>
            <label className="block text-slate-300">
              Nuclear Thresholding
              <select
                value={nuclearParams.thresholdMethod}
                onChange={(e) =>
                  props.onChangeNuclearParams({
                    ...nuclearParams,
                    thresholdMethod: e.target.value as NuclearSegmentationParams['thresholdMethod'],
                  })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                <option value="otsu">Otsu Automatic</option>
                <option value="adaptive">Local Adaptive</option>
                <option value="manual">Manual Intensity</option>
              </select>
            </label>
            <label className="block text-slate-300">
              Cell Boundary Method
              <select
                value={cellParams.method}
                onChange={(e) =>
                  props.onChangeCellParams({
                    ...cellParams,
                    method: e.target.value as CellSegmentationParams['method'],
                  })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                <option value="membrane_watershed">Membrane-Guided Watershed</option>
                <option value="otsu_seeded">ADC/Cytoplasm Otsu Seeded</option>
                <option value="distance_voronoi">Nuclear Voronoi Expansion</option>
              </select>
            </label>
            <label className="block text-slate-300">
              Membrane Threshold Factor: {cellParams.cytoplasmThresholdFactor.toFixed(2)}
              <input
                type="range"
                min={0.15}
                max={1.1}
                step={0.05}
                value={cellParams.cytoplasmThresholdFactor}
                onChange={(e) =>
                  props.onChangeCellParams({ ...cellParams, cytoplasmThresholdFactor: Number(e.target.value) })
                }
                className="w-full accent-teal-500"
              />
            </label>
            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={cellParams.excludeBorderCells}
                onChange={(e) =>
                  props.onChangeCellParams({ ...cellParams, excludeBorderCells: e.target.checked })
                }
                className="accent-teal-500"
              />
              Exclude border-touching cells
            </label>
          </div>
        )}

        {/* Puncta Detection Controls */}
        {activeSection === 'puncta-detection' && (
          <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="flex gap-1 bg-slate-900 p-1 rounded">
              <button
                onClick={() => setPunctaTab('adc')}
                className={`flex-1 py-1 rounded font-medium ${punctaTab === 'adc' ? 'bg-emerald-600 text-white' : 'text-slate-400'}`}
              >
                ADC Puncta
              </button>
              <button
                onClick={() => setPunctaTab('organelle')}
                className={`flex-1 py-1 rounded font-medium ${punctaTab === 'organelle' ? 'bg-rose-600 text-white' : 'text-slate-400'}`}
              >
                Organelles
              </button>
            </div>
            {(() => {
              const p = punctaTab === 'adc' ? adcPunctaParams : organellePunctaParams;
              const setP = punctaTab === 'adc' ? props.onChangeAdcPunctaParams : props.onChangeOrganellePunctaParams;
              return (
                <div className="space-y-2">
                  <label className="block text-slate-300">
                    Detection Engine
                    <select
                      value={p.method}
                      onChange={(e) => setP({ ...p, method: e.target.value as PunctaDetectionParams['method'] })}
                      className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
                    >
                      <option value="log">Multiscale Laplacian of Gaussian (LoG)</option>
                      <option value="dog">Difference of Gaussians (DoG)</option>
                      <option value="tophat">White Top-Hat Morphological</option>
                      <option value="adaptive">Local Adaptive Contrast</option>
                      <option value="ai_probability">AI Pixel Classifier Probability Map</option>
                    </select>
                  </label>
                  <label className="block text-slate-300">
                    Expected Spot Diameter: {p.expectedDiameterUm.toFixed(2)} µm
                    <input
                      type="range"
                      min={0.35}
                      max={4.0}
                      step={0.05}
                      value={p.expectedDiameterUm}
                      onChange={(e) => setP({ ...p, expectedDiameterUm: Number(e.target.value) })}
                      className="w-full accent-teal-500"
                    />
                  </label>
                  <label className="block text-slate-300">
                    Detection Sensitivity (σ): {p.sensitivity.toFixed(1)}
                    <input
                      type="range"
                      min={1.0}
                      max={8.0}
                      step={0.2}
                      value={p.sensitivity}
                      onChange={(e) => setP({ ...p, sensitivity: Number(e.target.value) })}
                      className="w-full accent-teal-500"
                    />
                  </label>
                  <label className="block text-slate-300">
                    Min Signal-to-Background (SBR): {p.minSbr.toFixed(2)}×
                    <input
                      type="range"
                      min={1.05}
                      max={5.0}
                      step={0.05}
                      value={p.minSbr}
                      onChange={(e) => setP({ ...p, minSbr: Number(e.target.value) })}
                      className="w-full accent-teal-500"
                    />
                  </label>
                  <label className="block text-slate-300">
                    Min Separation Distance: {p.minSeparationUm.toFixed(2)} µm
                    <input
                      type="range"
                      min={0.3}
                      max={3.0}
                      step={0.05}
                      value={p.minSeparationUm}
                      onChange={(e) => setP({ ...p, minSeparationUm: Number(e.target.value) })}
                      className="w-full accent-teal-500"
                    />
                  </label>
                  <label className="flex items-center gap-2 text-slate-300">
                    <input
                      type="checkbox"
                      checked={p.watershedSplit}
                      onChange={(e) => setP({ ...p, watershedSplit: e.target.checked })}
                      className="accent-teal-500"
                    />
                    Watershed split touching puncta
                  </label>
                </div>
              );
            })()}
          </div>
        )}

        {/* Compartment Mask Controls */}
        {activeSection === 'compartments' && (
          <div className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="font-semibold text-teal-300">Calibrated Compartment Geometry</div>
            <label className="block text-slate-300">
              Inner Plasma Membrane Band: {compartmentParams.innerMembraneBandUm.toFixed(2)} µm
              <input
                type="range"
                min={0.3}
                max={3.0}
                step={0.05}
                value={compartmentParams.innerMembraneBandUm}
                onChange={(e) =>
                  props.onChangeCompartmentParams({ ...compartmentParams, innerMembraneBandUm: Number(e.target.value) })
                }
                className="w-full accent-teal-500"
              />
            </label>
            <label className="block text-slate-300">
              Outer Membrane Halo: {compartmentParams.outerMembraneBandUm.toFixed(2)} µm
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={compartmentParams.outerMembraneBandUm}
                onChange={(e) =>
                  props.onChangeCompartmentParams({ ...compartmentParams, outerMembraneBandUm: Number(e.target.value) })
                }
                className="w-full accent-teal-500"
              />
            </label>
            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={compartmentParams.excludeNucleusFromCytoplasm}
                onChange={(e) =>
                  props.onChangeCompartmentParams({
                    ...compartmentParams,
                    excludeNucleusFromCytoplasm: e.target.checked,
                  })
                }
                className="accent-teal-500"
              />
              Exclude nuclear mask from cytoplasm
            </label>
            <p className="text-[10px] text-amber-300/90 bg-amber-950/30 border border-amber-500/30 rounded p-1.5">
              Note: Plasma membrane band masking alone cannot distinguish surface-bound from sub-cortical internalized ADC with absolute certainty.
            </p>
          </div>
        )}

        {/* Pixel & Object Colocalization & Spatial Randomization Controls */}
        {(activeSection === 'pixel-coloc' || activeSection === 'object-coloc' || activeSection === 'spatial') && (
          <div className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="font-semibold text-teal-300">Colocalization &amp; Null-Model Settings</div>
            <label className="block text-slate-300">
              Pixel Analysis ROI
              <select
                value={pixelColocConfig.roiType}
                onChange={(e) =>
                  props.onChangePixelColocConfig({
                    ...pixelColocConfig,
                    roiType: e.target.value as PixelColocalizationConfig['roiType'],
                  })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                <option value="intracellular">Intracellular Region (Recommended)</option>
                <option value="cytoplasm">Cytoplasm Only</option>
                <option value="whole_cell">Whole Cell</option>
                <option value="nucleus">Nucleus</option>
                <option value="whole_image">Whole Image (Caution: shared background)</option>
              </select>
            </label>
            <label className="block text-slate-300">
              Manders Thresholding Method
              <select
                value={pixelColocConfig.thresholdMethod}
                onChange={(e) =>
                  props.onChangePixelColocConfig({
                    ...pixelColocConfig,
                    thresholdMethod: e.target.value as PixelColocalizationConfig['thresholdMethod'],
                  })
                }
                className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
              >
                <option value="costes">Costes Automatic Regression</option>
                <option value="otsu">Otsu ROI Threshold</option>
                <option value="background_sigma">Background Median + kσ</option>
                <option value="manual">Manual Thresholds</option>
                <option value="negative_control">Negative-Control Thresholds</option>
              </select>
            </label>
            <label className="block text-slate-300">
              Object Overlap Threshold: {(overlapThreshold * 100).toFixed(0)}%
              <input
                type="range"
                min={0.05}
                max={0.8}
                step={0.05}
                value={overlapThreshold}
                onChange={(e) => props.onChangeOverlapThreshold(Number(e.target.value))}
                className="w-full accent-teal-500"
              />
            </label>
            <label className="block text-slate-300">
              Proximity Distance Threshold: {distanceThresholdUm.toFixed(2)} µm
              <input
                type="range"
                min={0.1}
                max={3.0}
                step={0.05}
                value={distanceThresholdUm}
                onChange={(e) => props.onChangeDistanceThresholdUm(Number(e.target.value))}
                className="w-full accent-teal-500"
              />
            </label>
            <div className="grid grid-cols-2 gap-2 pt-1 border-t border-slate-800">
              <label className="text-[11px] text-slate-300">
                Permutations
                <input
                  type="number"
                  min={10}
                  max={500}
                  value={randomizationIterations}
                  onChange={(e) => props.onChangeRandomization(Number(e.target.value) || 50, randomizationSeed)}
                  className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
                />
              </label>
              <label className="text-[11px] text-slate-300">
                PRNG Seed
                <input
                  type="number"
                  value={randomizationSeed}
                  onChange={(e) => props.onChangeRandomization(randomizationIterations, Number(e.target.value) || 42)}
                  className="w-full mt-0.5 bg-slate-900 border border-slate-700 rounded px-2 py-1"
                />
              </label>
            </div>
          </div>
        )}

        {/* Always-accessible Channels, Biological Roles & Display LUT Panel */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-200 uppercase tracking-wider text-[10px]">
              Channels &amp; Display LUT (Display Only)
            </span>
          </div>
          {dataset.channels.map((ch) => (
            <div
              key={ch.id}
              className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2"
            >
              <div className="flex items-center justify-between gap-1.5">
                <div className="flex items-center gap-1.5 min-w-0">
                  <input
                    type="color"
                    value={ch.color}
                    onChange={(e) => props.onUpdateChannel(ch.id, { color: e.target.value })}
                    className="w-4 h-4 rounded border-0 bg-transparent cursor-pointer shrink-0"
                    title="Display LUT color"
                  />
                  <span className="font-semibold text-slate-100 truncate">{ch.name}</span>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => props.onAutoContrastChannel(ch.id)}
                    className="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-300"
                    title="Auto display contrast (0.5–99.5%)"
                  >
                    Auto
                  </button>
                  <button
                    onClick={() => props.onUpdateChannel(ch.id, { visible: !ch.visible })}
                    className={`p-1 rounded ${ch.visible ? 'text-teal-400' : 'text-slate-600'}`}
                    title="Toggle visibility"
                  >
                    {ch.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <select
                  value={ch.role}
                  onChange={(e) => {
                    const role = e.target.value as ChannelRole;
                    props.onUpdateChannel(ch.id, { role });
                  }}
                  className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-[11px] text-slate-200"
                  title="Biological Role"
                >
                  <option value="nucleus">Nucleus</option>
                  <option value="membrane">Membrane</option>
                  <option value="adc">Labeled ADC</option>
                  <option value="organelle">Organelle</option>
                  <option value="custom">Custom</option>
                </select>

                {ch.role === 'organelle' ? (
                  <select
                    value={ch.markerPreset}
                    onChange={(e) => {
                      const preset = ORGANELLE_MARKER_PRESETS.find((p) => p.marker === e.target.value);
                      props.onUpdateChannel(ch.id, {
                        markerPreset: e.target.value,
                        compartmentLabel: preset?.defaultLabel ?? ch.compartmentLabel,
                      });
                    }}
                    className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-[11px] text-slate-200"
                    title="Organelle Marker Preset"
                  >
                    {ORGANELLE_MARKER_PRESETS.map((p) => (
                      <option key={p.marker} value={p.marker}>
                        {p.marker}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={ch.compartmentLabel}
                    onChange={(e) => props.onUpdateChannel(ch.id, { compartmentLabel: e.target.value })}
                    className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-[11px] text-slate-200"
                    placeholder="Compartment label"
                  />
                )}
              </div>

              {ch.role === 'organelle' && (
                <input
                  type="text"
                  value={ch.compartmentLabel}
                  onChange={(e) => props.onUpdateChannel(ch.id, { compartmentLabel: e.target.value })}
                  className="w-full bg-slate-900 border border-slate-800 rounded px-1.5 py-0.5 text-[10px] text-slate-300"
                  placeholder="Rename compartment..."
                />
              )}

              {/* Display Contrast Min / Max / Gamma */}
              <div className="grid grid-cols-3 gap-1 text-[10px] text-slate-400">
                <label>
                  Min
                  <input
                    type="number"
                    value={Math.round(ch.displayMin)}
                    onChange={(e) => props.onUpdateChannel(ch.id, { displayMin: Number(e.target.value) })}
                    className="w-full bg-slate-900 border border-slate-800 rounded px-1 py-0.5 text-slate-200 font-mono"
                  />
                </label>
                <label>
                  Max
                  <input
                    type="number"
                    value={Math.round(ch.displayMax)}
                    onChange={(e) => props.onUpdateChannel(ch.id, { displayMax: Number(e.target.value) })}
                    className="w-full bg-slate-900 border border-slate-800 rounded px-1 py-0.5 text-slate-200 font-mono"
                  />
                </label>
                <label>
                  γ ({ch.gamma.toFixed(1)})
                  <input
                    type="range"
                    min={0.3}
                    max={2.5}
                    step={0.1}
                    value={ch.gamma}
                    onChange={(e) => props.onUpdateChannel(ch.id, { gamma: Number(e.target.value) })}
                    className="w-full accent-teal-500 mt-1"
                  />
                </label>
              </div>
            </div>
          ))}
        </div>

        {/* Scientific Disclaimer Box */}
        <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-2.5 text-[10px] text-amber-200/90 space-y-1">
          <div className="font-semibold flex items-center gap-1 text-amber-300">
            <ShieldAlert className="w-3.5 h-3.5" /> Scientific Interpretation Boundary
          </div>
          <p>
            Fluorescence overlap does not prove molecular interaction, organelle entry, intact ADC delivery, or payload release. LysoTracker marks acidic compartments rather than exclusively mature lysosomes.
          </p>
        </div>
      </div>
    </aside>
  );
};
