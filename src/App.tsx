import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  LayoutDashboard,
  Upload,
  Microscope,
  Grid3X3,
  SlidersHorizontal,
  ScanSearch,
  Sparkles,
  Crosshair,
  Layers,
  GitCompare,
  Share2,
  Compass,
  Table2,
  BarChart3,
  Activity,
  TrendingUp,
  LineChart,
  Download,
  Settings,
  BookOpen,
  Sun,
  Moon,
  FlaskConical,
} from 'lucide-react';
import type {
  AnalysisResultsBundle,
  CellSegmentationParams,
  ChannelConfig,
  CompartmentParams,
  LocalEngineStatus,
  MicroscopyDataset,
  NavSectionId,
  NuclearSegmentationParams,
  PixelClassifierConfig,
  PixelColocalizationConfig,
  PixelScribbleStroke,
  PlateMapConfig,
  PreprocessingConfig,
  PunctaDetectionParams,
  RepresentationMode,
  TrainedRandomForestModel,
  WellSummaryRow,
} from './types';
import { generateSyntheticAdcDataset, generateSyntheticHcsPlateDemo } from './importers/syntheticGenerator';
import {
  combineSeparateChannelBuffers,
  getActiveChannelPlane,
  importTiffBuffer,
  parseExternalTabularText,
  type ParsedExternalTable,
} from './importers/datasetImporter';
import { DEFAULT_PREPROCESSING_CONFIG } from './segmentation/preprocessing';
import {
  applyMaskBrush,
  applyMaskPolygon,
  DEFAULT_CELL_PARAMS,
  DEFAULT_NUCLEAR_PARAMS,
  deleteMaskObject,
  mergeMaskObjects,
  relabelMaskObject,
  splitObjectByLine,
} from './segmentation/classicalSegmentation';
import { DEFAULT_ADC_PUNCTA_PARAMS, DEFAULT_ORGANELLE_PUNCTA_PARAMS } from './spot-detection/punctaDetector';
import { DEFAULT_COMPARTMENT_PARAMS } from './quantification/compartments';
import {
  createDefaultPixelClassifierConfig,
  extractMultiscaleFeatures,
  resolveAllowedClassifierChannels,
} from './pixel-classifier/featureExtractor';
import {
  collectTrainingSamplesFromScribbles,
  deserializePixelClassifierModel,
  predictPixelProbabilities,
  serializePixelClassifierModel,
  trainPixelRandomForest,
} from './pixel-classifier/randomForest';
import {
  loadLocalOnnxModel,
  probeLocalEngine,
  runLocalCellpose,
  runLocalIlastik,
  type OnnxModelHandle,
} from './segmentation/providers';
import { runFullAnalysisPipeline } from './workers/analysisPipeline';
import {
  buildComprehensiveExcelReport,
  buildHtmlScientificReport,
  exportCellQuantificationCsv,
  exportLabeledMaskTiff,
  exportObjectAssociationsCsv,
  triggerBrowserDownload,
} from './reporting/exporters';
import {
  listSavedProjectsFromIndexedDb,
  parseProjectPackage,
  saveProjectToIndexedDb,
  serializeProjectPackage,
  type SavedAnalysisProject,
} from './storage/projectStorage';
import { getDisplayPercentiles, sha256Hex } from './utils/math';
import {
  MicroscopyViewer,
  type EditableMaskTarget,
  type OverlayVisibility,
  type ViewerTool,
} from './viewer/MicroscopyViewer';
import { RightInspectorPanel } from './components/AnalysisPanels';
import { CenterAnalyticsView } from './components/AnalyticsViews';
import { BottomDataDock } from './components/BottomDataDock';
import { fitDoseResponse } from './pharmacology/doseResponse';
import { fitTraffickingKinetics } from './kinetics/kineticsEngine';

const NAV_ITEMS: Array<{ id: NavSectionId; label: string; icon: React.ComponentType<{ className?: string }>; group: string }> = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, group: 'Workspace' },
  { id: 'import', label: 'Image Import', icon: Upload, group: 'Workspace' },
  { id: 'viewer', label: 'Image Viewer', icon: Microscope, group: 'Workspace' },
  { id: 'plate-map', label: 'Plate Map', icon: Grid3X3, group: 'Workspace' },
  { id: 'preprocessing', label: 'Preprocessing', icon: SlidersHorizontal, group: 'Segmentation & AI' },
  { id: 'cell-segmentation', label: 'Cell Segmentation', icon: ScanSearch, group: 'Segmentation & AI' },
  { id: 'pixel-classifier', label: 'AI Pixel Classifier', icon: Sparkles, group: 'Segmentation & AI' },
  { id: 'puncta-detection', label: 'Puncta Detection', icon: Crosshair, group: 'Segmentation & AI' },
  { id: 'compartments', label: 'Compartment Masks', icon: Layers, group: 'Segmentation & AI' },
  { id: 'pixel-coloc', label: 'Pixel Colocalization', icon: GitCompare, group: 'Quantitative Analysis' },
  { id: 'object-coloc', label: 'Object Colocalization', icon: Share2, group: 'Quantitative Analysis' },
  { id: 'spatial', label: 'Spatial Analysis', icon: Compass, group: 'Quantitative Analysis' },
  { id: 'quantification', label: 'Quantification', icon: Table2, group: 'Quantitative Analysis' },
  { id: 'plate-results', label: 'Plate Results', icon: BarChart3, group: 'HCS & Pharmacology' },
  { id: 'kinetics', label: 'Trafficking Kinetics', icon: Activity, group: 'HCS & Pharmacology' },
  { id: 'pharmacology', label: 'Pharmacology', icon: TrendingUp, group: 'HCS & Pharmacology' },
  { id: 'figures', label: 'Scientific Figures', icon: LineChart, group: 'Output' },
  { id: 'export', label: 'Export Center', icon: Download, group: 'Output' },
  { id: 'settings', label: 'Settings', icon: Settings, group: 'System' },
  { id: 'documentation', label: 'Documentation', icon: BookOpen, group: 'System' },
];

const VIEWER_SECTIONS = new Set<NavSectionId>([
  'viewer',
  'preprocessing',
  'cell-segmentation',
  'pixel-classifier',
  'puncta-detection',
  'compartments',
]);

interface MaskEditSnapshot {
  cells: Int32Array | null;
  nuclei: Int32Array | null;
  adcPuncta: Int32Array | null;
  primaryOrganelle: Int32Array | null;
}

export default function App() {
  const initialSynth = useMemo(() => generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: 280, height: 280, seed: 42 }), []);
  const initialHcs = useMemo(() => generateSyntheticHcsPlateDemo(), []);

  const [darkMode, setDarkMode] = useState(true);
  const [activeSection, setActiveSection] = useState<NavSectionId>('viewer');
  const [datasets, setDatasets] = useState<MicroscopyDataset[]>([initialSynth.dataset]);
  const [activeDatasetId, setActiveDatasetId] = useState<string>(initialSynth.dataset.id);
  const dataset = useMemo(
    () => datasets.find((d) => d.id === activeDatasetId) ?? datasets[0],
    [datasets, activeDatasetId]
  );

  // Core Analysis Parameters
  const [preprocessing, setPreprocessing] = useState<PreprocessingConfig>(DEFAULT_PREPROCESSING_CONFIG);
  const [nuclearParams, setNuclearParams] = useState<NuclearSegmentationParams>(DEFAULT_NUCLEAR_PARAMS);
  const [cellParams, setCellParams] = useState<CellSegmentationParams>(DEFAULT_CELL_PARAMS);
  const [adcPunctaParams, setAdcPunctaParams] = useState<PunctaDetectionParams>(DEFAULT_ADC_PUNCTA_PARAMS);
  const [organellePunctaParams, setOrganellePunctaParams] = useState<PunctaDetectionParams>(DEFAULT_ORGANELLE_PUNCTA_PARAMS);
  const [compartmentParams, setCompartmentParams] = useState<CompartmentParams>(DEFAULT_COMPARTMENT_PARAMS);
  const [pixelColocConfig, setPixelColocConfig] = useState<PixelColocalizationConfig>({
    channelAId: 'ch_2',
    channelBId: 'ch_3',
    roiType: 'intracellular',
    thresholdMethod: 'costes',
    manualThresholdA: 800,
    manualThresholdB: 800,
    backgroundSigmaK: 2.5,
    negativeControlThresholdA: 0,
    negativeControlThresholdB: 0,
    aiProbabilityThresholdA: 0.55,
    aiProbabilityThresholdB: 0.55,
  });
  const [overlapThreshold, setOverlapThreshold] = useState(0.15);
  const [distanceThresholdUm, setDistanceThresholdUm] = useState(0.75);
  const [randomizationIterations, setRandomizationIterations] = useState(60);
  const [randomizationSeed, setRandomizationSeed] = useState(42);
  const [excludedCellIds, setExcludedCellIds] = useState<Set<number>>(new Set());

  // Analysis Output & Logs
  const [bundle, setBundle] = useState<AnalysisResultsBundle | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [progressMsg, setProgressMsg] = useState<string>('');
  const [logs, setLogs] = useState<string[]>([
    `[${new Date().toLocaleTimeString()}] ADC Trafficking Studio v0.1.0 initialized (Research Use Only).`,
  ]);

  // Interactive Viewer & Manual Editing State
  const [overlays, setOverlays] = useState<OverlayVisibility>({
    nuclei: true,
    cells: true,
    membrane: true,
    organelles: true,
    adcPuncta: true,
    colocOverlap: true,
    associations: false,
    objectIds: true,
    aiProbability: false,
  });
  const [activeTool, setActiveTool] = useState<ViewerTool>('inspect');
  const [editTarget, setEditTarget] = useState<EditableMaskTarget>('cells');
  const [brushRadius, setBrushRadius] = useState(3);
  const [selectedCellId, setSelectedCellId] = useState<number | null>(null);
  const [selectedPunctumId, setSelectedPunctumId] = useState<number | null>(null);

  // Undo/Redo history for manual mask overrides
  const [maskOverrides, setMaskOverrides] = useState<MaskEditSnapshot>({
    cells: null,
    nuclei: null,
    adcPuncta: null,
    primaryOrganelle: null,
  });
  const [undoStack, setUndoStack] = useState<MaskEditSnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<MaskEditSnapshot[]>([]);

  // Browser-Native Trainable AI Pixel Classifier State
  const [aiConfig, setAiConfig] = useState<PixelClassifierConfig>(() =>
    createDefaultPixelClassifierConfig('adc_puncta', initialSynth.dataset.channels)
  );
  const [scribbles, setScribbles] = useState<PixelScribbleStroke[]>([]);
  const [activeAiClassId, setActiveAiClassId] = useState<number>(1);
  const [trainedModel, setTrainedModel] = useState<TrainedRandomForestModel | null>(null);
  const [aiProbMap, setAiProbMap] = useState<Float32Array | null>(null);
  const [aiAdcProbMap, setAiAdcProbMap] = useState<Float32Array | null>(null);
  const [aiOrgProbMaps, setAiOrgProbMaps] = useState<Record<string, Float32Array>>({});
  const [isTrainingAi, setIsTrainingAi] = useState(false);

  // Plate, External Tables, Local Engine & Persistence
  const [plateMap, setPlateMap] = useState<PlateMapConfig>(initialHcs.plateMap);
  const [wellSummaries] = useState<WellSummaryRow[]>(initialHcs.wellSummaries);
  const [externalTable, setExternalTable] = useState<ParsedExternalTable | null>(null);
  const [localEngineUrl, setLocalEngineUrl] = useState('http://127.0.0.1:8765');
  const [localEngine, setLocalEngine] = useState<LocalEngineStatus>({
    connected: false,
    url: 'http://127.0.0.1:8765',
    cellposeAvailable: false,
    ilastikAvailable: false,
  });
  const [onnxModel, setOnnxModel] = useState<OnnxModelHandle | null>(null);
  const [savedProjects, setSavedProjects] = useState<SavedAnalysisProject[]>([]);

  const appendLog = useCallback((msg: string) => {
    setLogs((prev) => [`[${new Date().toLocaleTimeString()}] ${msg}`, ...prev].slice(0, 120));
  }, []);

  // Keep dark class synchronized on root document
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  // Load saved projects from IndexedDB on startup
  useEffect(() => {
    listSavedProjectsFromIndexedDb()
      .then(setSavedProjects)
      .catch(() => {
        // IndexedDB optional
      });
  }, []);

  // Re-evaluate allowed AI channels when targetRole or anti-circularity changes
  const handleAiConfigChange = useCallback(
    (next: PixelClassifierConfig) => {
      const { allowedIds, excludedIds } = resolveAllowedClassifierChannels(
        next.targetRole,
        dataset.channels,
        next.enforceAntiCircularity
      );
      setAiConfig({ ...next, inputChannelIds: allowedIds, excludedChannelIds: excludedIds });
    },
    [dataset.channels]
  );

  // Execute End-to-End Scientific Analysis Pipeline
  const executePipeline = useCallback(
    (overrideSnap?: MaskEditSnapshot, overrideDataset?: MicroscopyDataset) => {
      const targetDs = overrideDataset ?? dataset;
      const snap = overrideSnap ?? maskOverrides;
      setIsRunning(true);
      setProgressMsg('Running scientific analysis pipeline...');

      setTimeout(() => {
        try {
          const primaryOrgCh = targetDs.channels.find((c) => c.role === 'organelle');
          const overrideOrgs =
            snap.primaryOrganelle && primaryOrgCh ? { [primaryOrgCh.id]: snap.primaryOrganelle } : null;

          const result = runFullAnalysisPipeline({
            dataset: targetDs,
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
            overrideNucleusLabels: snap.nuclei,
            overrideCellLabels: snap.cells,
            overrideAdcPunctaLabels: snap.adcPuncta,
            overrideOrganelleLabels: overrideOrgs,
            aiAdcProbMap,
            aiOrganelleProbMaps: aiOrgProbMaps,
            excludedCellIds,
          });
          setBundle(result);
          appendLog(
            `Pipeline completed on "${targetDs.name}" in ${result.elapsedMs.toFixed(0)} ms: ${result.cells.length} cells, ${result.adcPuncta.length} ADC puncta, ${result.qcWarnings.length} QC item(s).`
          );
        } catch (err) {
          appendLog(`Pipeline error: ${err instanceof Error ? err.message : String(err)}`);
        } finally {
          setIsRunning(false);
          setProgressMsg('');
        }
      }, 15);
    },
    [
      dataset,
      maskOverrides,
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
      aiAdcProbMap,
      aiOrgProbMaps,
      excludedCellIds,
      appendLog,
    ]
  );

  // Run initial pipeline automatically on first mount
  const didInitRef = useRef(false);
  useEffect(() => {
    if (!didInitRef.current) {
      didInitRef.current = true;
      executePipeline();
    }
  }, [executePipeline]);

  // Dataset Channel & Calibration Updaters
  const updateActiveDataset = useCallback(
    (updater: (ds: MicroscopyDataset) => MicroscopyDataset) => {
      setDatasets((prev) => prev.map((d) => (d.id === dataset.id ? updater(d) : d)));
    },
    [dataset.id]
  );

  const handleUpdateChannel = (chId: string, patch: Partial<ChannelConfig>) => {
    updateActiveDataset((ds) => ({
      ...ds,
      channels: ds.channels.map((c) => (c.id === chId ? { ...c, ...patch } : c)),
    }));
  };

  const handleAutoContrastChannel = (chId: string) => {
    const ch = dataset.channels.find((c) => c.id === chId);
    if (!ch) return;
    const plane = getActiveChannelPlane(dataset, ch.index);
    const range = getDisplayPercentiles(plane, 0.5, 99.6);
    handleUpdateChannel(chId, { displayMin: range.min, displayMax: range.max });
  };

  // Load Synthetic Scenario
  const handleLoadSynthetic = (
    scenario: 'internalized_adc' | 'membrane_bound_4c' | 'multi_organelle_5ch' | 'zstack_projection_trap'
  ) => {
    const gt = generateSyntheticAdcDataset({ scenario, width: 280, height: 280, seed: 42 });
    const clearSnap: MaskEditSnapshot = { cells: null, nuclei: null, adcPuncta: null, primaryOrganelle: null };
    setDatasets((prev) => {
      const exists = prev.some((d) => d.id === gt.dataset.id);
      return exists ? prev.map((d) => (d.id === gt.dataset.id ? gt.dataset : d)) : [gt.dataset, ...prev];
    });
    setActiveDatasetId(gt.dataset.id);
    setMaskOverrides(clearSnap);
    setUndoStack([]);
    setRedoStack([]);
    setSelectedCellId(null);
    setSelectedPunctumId(null);
    setAiConfig(createDefaultPixelClassifierConfig('adc_puncta', gt.dataset.channels));
    setActiveSection('viewer');
    appendLog(`Loaded synthetic ground-truth dataset: ${gt.dataset.name}`);
    executePipeline(clearSnap, gt.dataset);
  };

  // File Importers (TIFF / OME-TIFF / PNG / JPEG)
  const handleImportFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    for (const file of files) {
      try {
        const lower = file.name.toLowerCase();
        if (lower.endsWith('.tif') || lower.endsWith('.tiff')) {
          const buf = await file.arrayBuffer();
          const ds = importTiffBuffer(buf, file.name);
          setDatasets((prev) => [ds, ...prev]);
          setActiveDatasetId(ds.id);
          const clearSnap: MaskEditSnapshot = { cells: null, nuclei: null, adcPuncta: null, primaryOrganelle: null };
          setMaskOverrides(clearSnap);
          setActiveSection('viewer');
          appendLog(`Imported ${ds.metadata.sourceFormat} "${file.name}" (${ds.width}×${ds.height}, ${ds.sizeC}ch, ${ds.metadata.bitDepth}-bit).`);
          executePipeline(clearSnap, ds);
        } else if (lower.endsWith('.png') || lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
          const bmp = await createImageBitmap(file);
          const off = document.createElement('canvas');
          off.width = bmp.width;
          off.height = bmp.height;
          const ctx = off.getContext('2d')!;
          ctx.drawImage(bmp, 0, 0);
          const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
          const n = bmp.width * bmp.height;
          const rArr = new Uint8Array(n);
          const gArr = new Uint8Array(n);
          const bArr = new Uint8Array(n);
          for (let i = 0; i < n; i++) {
            rArr[i] = rgba[i * 4];
            gArr[i] = rgba[i * 4 + 1];
            bArr[i] = rgba[i * 4 + 2];
          }
          const buf = await file.arrayBuffer();
          const sha = sha256Hex(new Uint8Array(buf));
          const isJpeg = lower.endsWith('.jpg') || lower.endsWith('.jpeg');
          const ds: MicroscopyDataset = {
            id: `img_${sha.slice(0, 12)}`,
            name: file.name,
            width: bmp.width,
            height: bmp.height,
            sizeZ: 1,
            sizeT: 1,
            sizeC: 3,
            representationMode: 'single_slice',
            activeZ: 0,
            activeT: 0,
            planes: { '0_0_0': bArr, '0_1_0': gArr, '0_2_0': rArr },
            channels: [
              { id: 'ch_0', index: 0, name: 'Blue (Nucleus)', role: 'nucleus', compartmentLabel: 'Nucleus', markerPreset: 'Hoechst 33342', color: '#3b82f6', displayMin: 0, displayMax: 255, gamma: 1, visible: true, backgroundOffset: 0 },
              { id: 'ch_1', index: 1, name: 'Green (ADC)', role: 'adc', compartmentLabel: 'Labeled ADC', markerPreset: 'ADC', color: '#22c55e', displayMin: 0, displayMax: 255, gamma: 1, visible: true, backgroundOffset: 0 },
              { id: 'ch_2', index: 2, name: 'Red (Organelle)', role: 'organelle', compartmentLabel: 'Acidic Compartments (LysoTracker)', markerPreset: 'LysoTracker', color: '#ef4444', displayMin: 0, displayMax: 255, gamma: 1, visible: true, backgroundOffset: 0 },
            ],
            metadata: {
              plate: 'Imported',
              well: 'A01',
              field: 1,
              pixelSizeUm: null,
              zSpacingUm: null,
              bitDepth: 8,
              sourceFormat: isJpeg ? 'JPEG (8-bit RGB)' : 'PNG (8-bit RGB)',
              isQuantitativelyQualified: !isJpeg,
              qualificationWarning: isJpeg
                ? 'Lossy 8-bit JPEG imported: suitable for non-quantitative review only; use uncompressed 16-bit TIFF/OME-TIFF for quantitative fluorescence.'
                : '8-bit RGB PNG imported: verify bit-depth and absence of display LUT baking before quantitative reporting.',
              sha256: sha,
            },
          };
          setDatasets((prev) => [ds, ...prev]);
          setActiveDatasetId(ds.id);
          setActiveSection('viewer');
          appendLog(`Imported 8-bit ${ds.metadata.sourceFormat} "${file.name}" (qualification warning logged).`);
          executePipeline({ cells: null, nuclei: null, adcPuncta: null, primaryOrganelle: null }, ds);
        }
      } catch (err) {
        appendLog(`Import error for "${file.name}": ${err instanceof Error ? err.message : String(err)}`);
      }
    }
  };

  const handleImportSeparateChannels = async (fileList: FileList | File[]) => {
    try {
      const entries = await Promise.all(
        Array.from(fileList).map(async (f) => ({ name: f.name, buffer: await f.arrayBuffer() }))
      );
      const ds = combineSeparateChannelBuffers(entries, `Combined_${entries.length}ch_Stack.tif`, 0.325);
      setDatasets((prev) => [ds, ...prev]);
      setActiveDatasetId(ds.id);
      setActiveSection('viewer');
      appendLog(`Combined ${entries.length} separate monochrome TIFFs into "${ds.name}".`);
      executePipeline({ cells: null, nuclei: null, adcPuncta: null, primaryOrganelle: null }, ds);
    } catch (err) {
      appendLog(`Channel merge error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleImportExternalTable = async (file: File) => {
    try {
      const txt = await file.text();
      const parsed = parseExternalTabularText(txt, file.name);
      setExternalTable(parsed);
      appendLog(`Imported ${parsed.sourceFormat} table "${file.name}" (${parsed.rows.length} rows, ${parsed.headers.length} columns).`);
    } catch (err) {
      appendLog(`External table import error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // Manual Mask Editing Helper with Undo/Redo
  const commitMaskEdit = (mutator: (current: Int32Array) => Int32Array) => {
    if (!bundle) return;
    const baseMask =
      editTarget === 'cells'
        ? maskOverrides.cells ?? bundle.masks.cellLabels
        : editTarget === 'nuclei'
          ? maskOverrides.nuclei ?? bundle.masks.nucleusLabels
          : editTarget === 'adc_puncta'
            ? maskOverrides.adcPuncta ?? bundle.masks.adcPunctaLabels
            : maskOverrides.primaryOrganelle ?? Object.values(bundle.masks.organelleLabels)[0];
    if (!baseMask) return;

    const updated = mutator(baseMask);
    setUndoStack((s) => [...s.slice(-19), maskOverrides]);
    setRedoStack([]);
    const nextSnap: MaskEditSnapshot = {
      ...maskOverrides,
      [editTarget === 'adc_puncta' ? 'adcPuncta' : editTarget === 'primary_organelle' ? 'primaryOrganelle' : editTarget]: updated,
    };
    setMaskOverrides(nextSnap);
    executePipeline(nextSnap);
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, maskOverrides]);
    setUndoStack((u) => u.slice(0, -1));
    setMaskOverrides(prev);
    executePipeline(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, maskOverrides]);
    setRedoStack((r) => r.slice(0, -1));
    setMaskOverrides(next);
    executePipeline(next);
  };

  // Train Browser-Native Random Forest Pixel Classifier
  const handleTrainAiClassifier = () => {
    setIsTrainingAi(true);
    setTimeout(() => {
      try {
        const planesById: Record<string, Float32Array | Uint16Array | Uint8Array> = {};
        const namesById: Record<string, string> = {};
        for (const ch of dataset.channels) {
          planesById[ch.id] = getActiveChannelPlane(dataset, ch.index);
          namesById[ch.id] = ch.name;
        }
        const bank = extractMultiscaleFeatures(
          planesById,
          namesById,
          aiConfig.inputChannelIds,
          dataset.width,
          dataset.height
        );

        let effectiveScribbles = scribbles.filter((s) => s.imageId === dataset.id);
        // If the user clicks Train before manually scribbling, seed helpful starter scribbles from top/bottom intensity quantiles ONLY if explicitly needed? No — require real user scribbles OR show clear guidance!
        if (new Set(effectiveScribbles.map((s) => s.classId)).size < 2) {
          appendLog('AI Classifier requires scribbles from at least 2 classes (e.g. Background + ADC-positive puncta). Paint scribbles on the viewer canvas first.');
          setIsTrainingAi(false);
          return;
        }

        const samples = collectTrainingSamplesFromScribbles(effectiveScribbles, { [dataset.id]: bank });
        const model = trainPixelRandomForest(samples, bank.featureNames, aiConfig);
        const pred = predictPixelProbabilities(model, bank);
        const fgProb =
          pred.probabilityMapsByClassId[aiConfig.selectedForegroundClassId] ??
          Object.values(pred.probabilityMapsByClassId)[0];

        setTrainedModel(model);
        setAiProbMap(fgProb);
        setOverlays((o) => ({ ...o, aiProbability: true }));
        appendLog(
          `Trained Browser-Native Random Forest (${model.trees.length} trees, ${model.numFeatures} multiscale features, OOB accuracy=${model.oobAccuracy !== null ? (model.oobAccuracy * 100).toFixed(1) + '%' : 'N/A'}).`
        );
      } catch (err) {
        appendLog(`AI Pixel Classifier error: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        setIsTrainingAi(false);
      }
    }, 20);
  };

  const handleApplyAiToPuncta = (target: 'adc' | 'organelle') => {
    if (!aiProbMap) return;
    if (target === 'adc') {
      setAiAdcProbMap(aiProbMap);
      setAdcPunctaParams((p) => ({
        ...p,
        method: 'ai_probability',
        aiProbabilityThreshold: aiConfig.probabilityThreshold,
      }));
      appendLog(`Applied AI probability map (threshold ${aiConfig.probabilityThreshold.toFixed(2)}) to ADC puncta detection.`);
    } else {
      const primOrg = dataset.channels.find((c) => c.role === 'organelle');
      if (primOrg) {
        setAiOrgProbMaps((prev) => ({ ...prev, [primOrg.id]: aiProbMap }));
        setOrganellePunctaParams((p) => ({
          ...p,
          method: 'ai_probability',
          aiProbabilityThreshold: aiConfig.probabilityThreshold,
        }));
        appendLog(`Applied AI probability map to ${primOrg.compartmentLabel} detection.`);
      }
    }
    setTimeout(() => executePipeline(), 30);
  };

  // Local Engine & ONNX Handlers
  const handleProbeLocalEngine = async (url: string) => {
    const status = await probeLocalEngine(url);
    setLocalEngine(status);
    appendLog(
      status.connected
        ? `Connected to Local Python Engine (${url}): Cellpose=${status.cellposeAvailable ? status.cellposeVersion : 'absent'}, ilastik=${status.ilastikAvailable ? 'ready' : 'absent'}.`
        : `Local Python Engine unreachable at ${url}: ${status.error ?? 'offline'}.`
    );
  };

  const handleLoadOnnxFile = async (file: File) => {
    try {
      const buf = await file.arrayBuffer();
      const sha = sha256Hex(new Uint8Array(buf));
      const handle = await loadLocalOnnxModel(buf, file.name, sha);
      setOnnxModel(handle);
      appendLog(`Loaded local ONNX model "${file.name}" (${handle.executionProvider.toUpperCase()}, SHA:${sha.slice(0, 10)}).`);
    } catch (err) {
      appendLog(`ONNX load failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRunLocalCellpose = async (target: 'nuclei' | 'cells') => {
    try {
      const nucCh = dataset.channels.find((c) => c.role === 'nucleus');
      const memCh = dataset.channels.find((c) => c.role === 'membrane');
      const primaryCh = target === 'nuclei' ? nucCh : memCh ?? nucCh;
      if (!primaryCh) throw new Error('Required channel role not assigned');
      const primaryF32 = Float32Array.from(getActiveChannelPlane(dataset, primaryCh.index));
      const nucF32 =
        target === 'cells' && nucCh ? Float32Array.from(getActiveChannelPlane(dataset, nucCh.index)) : undefined;

      const res = await runLocalCellpose(localEngineUrl, {
        image: primaryF32,
        nuclearImage: nucF32,
        width: dataset.width,
        height: dataset.height,
        modelType: target === 'nuclei' ? nuclearParams.cellposeModel : cellParams.cellposeModel,
        diameter: target === 'nuclei' ? nuclearParams.cellposeDiameter : cellParams.cellposeDiameter,
        flowThreshold: cellParams.cellposeFlowThreshold,
        cellprobThreshold: cellParams.cellposeCellprobThreshold,
        minSize: 15,
        useGpu: cellParams.cellposeUseGpu,
      });
      const nextSnap: MaskEditSnapshot = {
        ...maskOverrides,
        [target]: res.labels,
      };
      setMaskOverrides(nextSnap);
      appendLog(`Native Cellpose v${res.cellposeVersion} (${res.modelUsed} on ${res.deviceUsed}) segmented ${target} in ${res.elapsedMs.toFixed(0)} ms.`);
      executePipeline(nextSnap);
    } catch (err) {
      appendLog(`Native Cellpose error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRunLocalIlastik = async (projectPath: string, classIdx: number, threshold: number) => {
    try {
      const channelsF32 = aiConfig.inputChannelIds
        .map((id) => dataset.channels.find((c) => c.id === id))
        .filter((c): c is ChannelConfig => Boolean(c))
        .map((c) => Float32Array.from(getActiveChannelPlane(dataset, c.index)));

      const res = await runLocalIlastik(localEngineUrl, {
        channels: channelsF32,
        width: dataset.width,
        height: dataset.height,
        projectPath,
        selectedClassIndex: classIdx,
        probabilityThreshold: threshold,
        watershedSeparate: true,
      });
      setAiProbMap(res.probabilityMap);
      setOverlays((o) => ({ ...o, aiProbability: true }));
      appendLog(`Native ilastik (${res.ilastikVersion}, .ilp SHA:${res.projectChecksum.slice(0, 10)}) completed in ${res.elapsedMs.toFixed(0)} ms.`);
    } catch (err) {
      appendLog(`Native ilastik error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // Export & Project Persistence Handlers
  const buildCurrentProject = (name: string): SavedAnalysisProject => ({
    id: `proj_${Date.now()}`,
    name,
    softwareVersion: '0.1.0',
    savedAt: new Date().toISOString(),
    datasetChecksum: dataset.metadata.sha256,
    datasetName: dataset.name,
    pixelSizeUm: dataset.metadata.pixelSizeUm,
    channels: dataset.channels,
    preprocessing,
    nuclearParams,
    cellParams,
    adcPunctaParams,
    organellePunctaParams,
    compartmentParams,
    pixelColocConfig,
    plateMap,
    trainedAdcModel: trainedModel,
    trainedOrganelleModel: null,
    qcExcludedCellIds: Array.from(excludedCellIds),
    randomizationSeed,
    randomizationIterations,
  });

  const handleSaveProjectLocal = async (name: string) => {
    const proj = buildCurrentProject(name || 'ADC_Project');
    try {
      await saveProjectToIndexedDb(proj);
      const list = await listSavedProjectsFromIndexedDb();
      setSavedProjects(list);
      appendLog(`Saved project configuration "${proj.name}" to browser IndexedDB.`);
    } catch (err) {
      appendLog(`IndexedDB save warning: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleLoadSavedProject = (proj: SavedAnalysisProject) => {
    setPreprocessing(proj.preprocessing);
    setNuclearParams(proj.nuclearParams);
    setCellParams(proj.cellParams);
    setAdcPunctaParams(proj.adcPunctaParams);
    setOrganellePunctaParams(proj.organellePunctaParams);
    setCompartmentParams(proj.compartmentParams);
    setPixelColocConfig(proj.pixelColocConfig);
    setPlateMap(proj.plateMap);
    setExcludedCellIds(new Set(proj.qcExcludedCellIds));
    setRandomizationSeed(proj.randomizationSeed);
    setRandomizationIterations(proj.randomizationIterations);
    if (proj.trainedAdcModel) setTrainedModel(proj.trainedAdcModel);
    appendLog(`Restored analysis configuration "${proj.name}" (saved ${proj.savedAt}).`);
    setTimeout(() => executePipeline(), 30);
  };

  const handleExportExcelReport = () => {
    if (!bundle) return;
    const doseFits = ['ADC-FastInt-01', 'ADC-ModInt-02', 'mAb-NonInt-03'].map((comp) => {
      const pts = wellSummaries
        .filter((w) => w.metadata.compound === comp && w.metadata.concentration && w.metadata.treatmentDurationMin === 120)
        .map((w) => ({
          concentration: w.metadata.concentration!,
          value: w.meanInternalizationFraction ?? 0,
          replicate: w.metadata.biologicalReplicate,
          compound: comp,
          cellLine: w.metadata.cellLine,
        }));
      return fitDoseResponse(pts, { endpoint: 'Apparent Internalization', groupLabel: comp, model: '4PL' });
    });
    const kinFits = ['ADC-FastInt-01', 'ADC-ModInt-02'].map((comp) => {
      const pts = wellSummaries
        .filter((w) => w.metadata.compound === comp && w.metadata.concentration === 25 && w.metadata.treatmentDurationMin)
        .map((w) => ({
          timeMin: w.metadata.treatmentDurationMin!,
          value: w.meanInternalizationFraction ?? 0,
          replicate: w.metadata.biologicalReplicate,
          compound: comp,
          cellLine: w.metadata.cellLine,
        }));
      return fitTraffickingKinetics(pts, 'continuous_exposure', 'Apparent Internalization', comp);
    });

    const bytes = buildComprehensiveExcelReport({
      dataset,
      bundle,
      plateMap,
      wellSummaries,
      doseResponseFits: doseFits,
      kineticFits: kinFits,
      parametersSummary: {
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
      },
    });
    triggerBrowserDownload(
      new Blob([bytes.slice()], {
        type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      }),
      `ADC_Trafficking_Report_${dataset.metadata.well}.xlsx`
    );
    appendLog('Exported 15-worksheet Excel scientific report (.xlsx).');
  };

  const showViewerInCenter = VIEWER_SECTIONS.has(activeSection);

  // Group nav items cleanly
  const navGroups = useMemo(() => {
    const groups: Array<{ name: string; items: typeof NAV_ITEMS }> = [];
    for (const item of NAV_ITEMS) {
      let g = groups.find((x) => x.name === item.group);
      if (!g) {
        g = { name: item.group, items: [] };
        groups.push(g);
      }
      g.items.push(item);
    }
    return groups;
  }, []);

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      {/* Top Scientific Application Header */}
      <header className="h-11 shrink-0 border-b border-slate-800 bg-slate-900 px-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-lg bg-teal-600/20 border border-teal-500/40 flex items-center justify-center shrink-0">
            <FlaskConical className="w-4 h-4 text-teal-400" />
          </div>
          <div className="leading-tight truncate">
            <div className="flex items-center gap-2">
              <span className="font-bold text-sm text-white tracking-tight">ADC Trafficking Studio</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-teal-300 border border-slate-700">
                v0.1.0
              </span>
              <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-500/40">
                RESEARCH USE ONLY
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {progressMsg && <span className="text-teal-300 animate-pulse text-[11px]">{progressMsg}</span>}
          <select
            value={dataset.id}
            onChange={(e) => {
              const ds = datasets.find((d) => d.id === e.target.value);
              if (ds) {
                setActiveDatasetId(ds.id);
                executePipeline({ cells: null, nuclei: null, adcPuncta: null, primaryOrganelle: null }, ds);
              }
            }}
            className="bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs max-w-[260px] truncate"
            title="Active Microscopy Image"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                [{d.metadata.well}] {d.name}
              </option>
            ))}
          </select>
          <span
            className={`hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] border ${
              localEngine.connected
                ? 'bg-emerald-950/60 border-emerald-500/40 text-emerald-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
            title="Active Computational Mode"
          >
            {localEngine.connected ? 'Mode B: Local Engine' : 'Mode A: Browser Engine'}
          </span>
          <button
            onClick={() => setDarkMode((d) => !d)}
            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
            title="Toggle Light/Dark Theme"
          >
            {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
        </div>
      </header>

      {/* Main 3-Panel Scientific Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Navigation Sidebar (All 20 Workflow Modules) */}
        <nav className="w-52 shrink-0 border-r border-slate-800 bg-slate-900/95 overflow-y-auto p-2 space-y-3">
          {navGroups.map((group) => (
            <div key={group.name} className="space-y-0.5">
              <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                {group.name}
              </div>
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeSection === item.id;
                return (
                  <button
                    key={item.id}
                    id={`nav-${item.id}`}
                    onClick={() => setActiveSection(item.id)}
                    className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                      active
                        ? 'bg-teal-600/20 text-teal-300 border border-teal-500/40'
                        : 'text-slate-300 hover:bg-slate-800/80 hover:text-white border border-transparent'
                    }`}
                  >
                    <Icon className={`w-3.5 h-3.5 shrink-0 ${active ? 'text-teal-400' : 'text-slate-400'}`} />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Center Main Workspace + Collapsible Bottom Data Dock */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
          <main className="flex-1 min-h-0 overflow-hidden">
            {showViewerInCenter ? (
              <MicroscopyViewer
                dataset={dataset}
                bundle={bundle}
                overlays={overlays}
                onToggleOverlay={(k) => setOverlays((o) => ({ ...o, [k]: !o[k] }))}
                activeTool={activeTool}
                onChangeTool={setActiveTool}
                editTarget={editTarget}
                onChangeEditTarget={setEditTarget}
                brushRadius={brushRadius}
                onChangeBrushRadius={setBrushRadius}
                selectedCellId={selectedCellId}
                selectedPunctumId={selectedPunctumId}
                onSelectCell={setSelectedCellId}
                onSelectPunctum={setSelectedPunctumId}
                onApplyBrush={(x, y, erase) =>
                  commitMaskEdit((cur) =>
                    applyMaskBrush(cur, dataset.width, dataset.height, x, y, brushRadius, erase ? 0 : selectedCellId ?? 1)
                  )
                }
                onApplyPolygon={(pts) =>
                  commitMaskEdit((cur) => applyMaskPolygon(cur, dataset.width, dataset.height, pts))
                }
                onApplySplitLine={(p1, p2) =>
                  commitMaskEdit((cur) => splitObjectByLine(cur, dataset.width, dataset.height, p1, p2))
                }
                onApplyMerge={(a, b) => commitMaskEdit((cur) => mergeMaskObjects(cur, a, b))}
                onApplyDelete={(id) => commitMaskEdit((cur) => deleteMaskObject(cur, id))}
                onApplyRelabel={(oldId, newId) => commitMaskEdit((cur) => relabelMaskObject(cur, oldId, newId))}
                canUndo={undoStack.length > 0}
                canRedo={redoStack.length > 0}
                onUndo={handleUndo}
                onRedo={handleRedo}
                aiClasses={aiConfig.classes}
                activeAiClassId={activeAiClassId}
                scribbles={scribbles}
                onAddScribble={(stroke) => setScribbles((prev) => [...prev, stroke])}
                aiProbabilityMap={aiProbMap}
                onChangeZ={(z) => updateActiveDataset((ds) => ({ ...ds, activeZ: z }))}
                onChangeT={(t) => updateActiveDataset((ds) => ({ ...ds, activeT: t }))}
              />
            ) : (
              <CenterAnalyticsView
                section={activeSection}
                dataset={dataset}
                datasets={datasets}
                bundle={bundle}
                plateMap={plateMap}
                wellSummaries={wellSummaries}
                localEngine={localEngine}
                localEngineUrl={localEngineUrl}
                savedProjects={savedProjects}
                externalTable={externalTable}
                darkMode={darkMode}
                onNavigate={setActiveSection}
                onLoadSynthetic={handleLoadSynthetic}
                onImportFiles={handleImportFiles}
                onImportSeparateChannels={handleImportSeparateChannels}
                onImportExternalTable={handleImportExternalTable}
                onChangeRepresentationMode={(mode: RepresentationMode) => {
                  const updated = { ...dataset, representationMode: mode };
                  updateActiveDataset(() => updated);
                  executePipeline(maskOverrides, updated);
                }}
                onChangeCalibration={(pxUm, zUm) => {
                  const updated = {
                    ...dataset,
                    metadata: { ...dataset.metadata, pixelSizeUm: pxUm, zSpacingUm: zUm },
                  };
                  updateActiveDataset(() => updated);
                  executePipeline(maskOverrides, updated);
                }}
                onUpdatePlateMap={setPlateMap}
                onSelectWell={(well) => appendLog(`Selected well ${well} on plate map.`)}
                onExportCsvCells={() => {
                  if (!bundle) return;
                  triggerBrowserDownload(
                    new Blob([exportCellQuantificationCsv(bundle)], { type: 'text/csv;charset=utf-8' }),
                    `single_cell_quantification_${dataset.metadata.well}.csv`
                  );
                  appendLog('Exported single-cell quantification CSV.');
                }}
                onExportCsvAssociations={() => {
                  if (!bundle) return;
                  triggerBrowserDownload(
                    new Blob([exportObjectAssociationsCsv(bundle)], { type: 'text/csv;charset=utf-8' }),
                    `object_associations_${dataset.metadata.well}.csv`
                  );
                  appendLog('Exported object-level colocalization associations CSV.');
                }}
                onExportExcelReport={handleExportExcelReport}
                onExportHtmlReport={() => {
                  if (!bundle) return;
                  const html = buildHtmlScientificReport({
                    dataset,
                    bundle,
                    parametersSummary: {
                      preprocessing,
                      nuclearParams,
                      cellParams,
                      adcPunctaParams,
                      organellePunctaParams,
                      compartmentParams,
                      pixelColocConfig,
                    },
                  });
                  triggerBrowserDownload(
                    new Blob([html], { type: 'text/html;charset=utf-8' }),
                    `ADC_Trafficking_Report_${dataset.metadata.well}.html`
                  );
                  appendLog('Exported self-contained HTML scientific report.');
                }}
                onExportMaskTiff={(kind) => {
                  if (!bundle) return;
                  const mask =
                    kind === 'cells'
                      ? bundle.masks.cellLabels
                      : kind === 'nuclei'
                        ? bundle.masks.nucleusLabels
                        : kind === 'adc_puncta'
                          ? bundle.masks.adcPunctaLabels
                          : Object.values(bundle.masks.organelleLabels)[0];
                  if (!mask) return;
                  const buf = exportLabeledMaskTiff(
                    mask,
                    dataset.width,
                    dataset.height,
                    `ADC Trafficking Studio v0.1.0 ${kind} mask`
                  );
                  triggerBrowserDownload(
                    new Blob([buf], { type: 'image/tiff' }),
                    `${dataset.metadata.well}_${kind}_mask_16bit.tif`
                  );
                  appendLog(`Exported native 16-bit TIFF mask (${kind}).`);
                }}
                onSaveProjectLocal={handleSaveProjectLocal}
                onLoadSavedProject={handleLoadSavedProject}
                onExportProjectJson={() => {
                  const proj = buildCurrentProject('ADC_Trafficking_Project');
                  triggerBrowserDownload(
                    new Blob([serializeProjectPackage(proj)], { type: 'application/json' }),
                    `${proj.name}.adcstudio.json`
                  );
                  appendLog('Exported portable JSON project configuration.');
                }}
                onImportProjectJson={async (file) => {
                  try {
                    const txt = await file.text();
                    const proj = parseProjectPackage(txt);
                    handleLoadSavedProject(proj);
                  } catch (err) {
                    appendLog(`Project import error: ${err instanceof Error ? err.message : String(err)}`);
                  }
                }}
                onProbeLocalEngine={handleProbeLocalEngine}
                onChangeLocalEngineUrl={setLocalEngineUrl}
              />
            )}
          </main>

          <BottomDataDock
            bundle={bundle}
            selectedCellId={selectedCellId}
            selectedPunctumId={selectedPunctumId}
            onSelectCell={(id) => {
              setSelectedCellId(id);
              setSelectedPunctumId(null);
            }}
            onSelectPunctum={(id) => {
              setSelectedPunctumId(id);
              const pt = bundle?.adcPuncta.find((p) => p.id === id);
              if (pt?.cellId) setSelectedCellId(pt.cellId);
            }}
            onToggleExcludeCell={(cid) => {
              const next = new Set(excludedCellIds);
              if (next.has(cid)) next.delete(cid);
              else next.add(cid);
              setExcludedCellIds(next);
              appendLog(`QC audit: Cell #${cid} ${next.has(cid) ? 'marked excluded' : 're-included'}.`);
              setTimeout(() => executePipeline(), 15);
            }}
            logs={logs}
            darkMode={darkMode}
          />
        </div>

        {/* Right Context Parameter & Live Object Inspector Panel */}
        <RightInspectorPanel
          activeSection={activeSection}
          dataset={dataset}
          bundle={bundle}
          preprocessing={preprocessing}
          nuclearParams={nuclearParams}
          cellParams={cellParams}
          adcPunctaParams={adcPunctaParams}
          organellePunctaParams={organellePunctaParams}
          compartmentParams={compartmentParams}
          pixelColocConfig={pixelColocConfig}
          overlapThreshold={overlapThreshold}
          distanceThresholdUm={distanceThresholdUm}
          randomizationIterations={randomizationIterations}
          randomizationSeed={randomizationSeed}
          aiConfig={aiConfig}
          scribbles={scribbles}
          activeAiClassId={activeAiClassId}
          trainedModel={trainedModel}
          isTrainingAi={isTrainingAi}
          localEngine={localEngine}
          onnxModel={onnxModel}
          selectedCellId={selectedCellId}
          selectedPunctumId={selectedPunctumId}
          onUpdateChannel={handleUpdateChannel}
          onAutoContrastChannel={handleAutoContrastChannel}
          onChangePreprocessing={setPreprocessing}
          onChangeNuclearParams={setNuclearParams}
          onChangeCellParams={setCellParams}
          onChangeAdcPunctaParams={setAdcPunctaParams}
          onChangeOrganellePunctaParams={setOrganellePunctaParams}
          onChangeCompartmentParams={setCompartmentParams}
          onChangePixelColocConfig={setPixelColocConfig}
          onChangeOverlapThreshold={setOverlapThreshold}
          onChangeDistanceThresholdUm={setDistanceThresholdUm}
          onChangeRandomization={(iter, seed) => {
            setRandomizationIterations(iter);
            setRandomizationSeed(seed);
          }}
          onChangeAiConfig={handleAiConfigChange}
          onChangeActiveAiClassId={setActiveAiClassId}
          onClearScribbles={() => {
            setScribbles((prev) => prev.filter((s) => s.imageId !== dataset.id));
            setAiProbMap(null);
          }}
          onTrainAiClassifier={handleTrainAiClassifier}
          onApplyAiToPuncta={handleApplyAiToPuncta}
          onExportAiModel={() => {
            if (!trainedModel) return;
            triggerBrowserDownload(
              new Blob([serializePixelClassifierModel(trainedModel)], { type: 'application/json' }),
              `pixel_classifier_${trainedModel.config.targetRole}.json`
            );
            appendLog('Saved trained browser pixel classifier model JSON.');
          }}
          onImportAiModel={async (file) => {
            try {
              const txt = await file.text();
              const model = deserializePixelClassifierModel(txt);
              setTrainedModel(model);
              setAiConfig(model.config);
              appendLog(`Loaded pixel classifier model "${file.name}" (${model.trees.length} trees, SHA:${model.checksum.slice(0, 10)}).`);
            } catch (err) {
              appendLog(`Failed to load model JSON: ${err instanceof Error ? err.message : String(err)}`);
            }
          }}
          onActivateScribbleTool={() => {
            setActiveTool('ai_scribble');
            if (!VIEWER_SECTIONS.has(activeSection)) setActiveSection('pixel-classifier');
          }}
          onLoadOnnxFile={handleLoadOnnxFile}
          onRunLocalCellpose={handleRunLocalCellpose}
          onRunLocalIlastik={handleRunLocalIlastik}
          onRunAnalysis={() => executePipeline()}
          isRunning={isRunning}
        />
      </div>
    </div>
  );
}
