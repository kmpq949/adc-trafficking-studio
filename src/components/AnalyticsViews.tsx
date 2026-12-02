import React, { useMemo, useRef, useState } from 'react';
import {
  Upload,
  FlaskConical,
  Download,
  FileSpreadsheet,
  FileText,
  Save,
  FolderOpen,
  RefreshCw,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Database,
  Layers,
  BookOpen,
  Sparkles,
} from 'lucide-react';
import type {
  AnalysisResultsBundle,
  DoseResponseFitResult,
  KineticFitResult,
  LocalEngineStatus,
  MicroscopyDataset,
  NavSectionId,
  PlateMapConfig,
  PlateWellMetadata,
  RepresentationMode,
  WellSummaryRow,
} from '../types';
import { PlotlyChart } from './PlotlyChart';
import { formatNumber, formatPercent } from '../utils/math';
import { fitTraffickingKinetics } from '../kinetics/kineticsEngine';
import { fitDoseResponse } from '../pharmacology/doseResponse';
import { SCIENTIFIC_LIMITATIONS_DISCLOSURES } from '../quantification/qcEngine';
import type { SavedAnalysisProject } from '../storage/projectStorage';
import type { ParsedExternalTable } from '../importers/datasetImporter';
import { parsePlateMapCsv } from '../plate-analysis/plateAnalyzer';

export interface CenterWorkspaceProps {
  section: NavSectionId;
  dataset: MicroscopyDataset;
  datasets: MicroscopyDataset[];
  bundle: AnalysisResultsBundle | null;
  plateMap: PlateMapConfig;
  wellSummaries: WellSummaryRow[];
  localEngine: LocalEngineStatus;
  localEngineUrl: string;
  savedProjects: SavedAnalysisProject[];
  externalTable: ParsedExternalTable | null;
  darkMode: boolean;
  onNavigate: (sec: NavSectionId) => void;
  onLoadSynthetic: (scenario: 'internalized_adc' | 'membrane_bound_4c' | 'multi_organelle_5ch' | 'zstack_projection_trap') => void;
  onImportFiles: (files: FileList | File[]) => void;
  onImportSeparateChannels: (files: FileList | File[]) => void;
  onImportExternalTable: (file: File) => void;
  onChangeRepresentationMode: (mode: RepresentationMode) => void;
  onChangeCalibration: (pxUm: number | null, zUm: number | null) => void;
  onUpdatePlateMap: (pm: PlateMapConfig) => void;
  onSelectWell: (well: string) => void;
  onExportCsvCells: () => void;
  onExportCsvAssociations: () => void;
  onExportExcelReport: () => void;
  onExportHtmlReport: () => void;
  onExportMaskTiff: (kind: 'cells' | 'nuclei' | 'adc_puncta' | 'primary_organelle') => void;
  onSaveProjectLocal: (name: string) => void;
  onLoadSavedProject: (proj: SavedAnalysisProject) => void;
  onExportProjectJson: () => void;
  onImportProjectJson: (file: File) => void;
  onProbeLocalEngine: (url: string) => void;
  onChangeLocalEngineUrl: (url: string) => void;
}

export const CenterAnalyticsView: React.FC<CenterWorkspaceProps> = (props) => {
  const { section, dataset, bundle, plateMap, wellSummaries, localEngine, darkMode } = props;

  const [selectedWellId, setSelectedWellId] = useState<string>('A01');
  const [heatmapEndpoint, setHeatmapEndpoint] = useState<keyof WellSummaryRow>('meanInternalizationFraction');
  const [kineticDesign, setKineticDesign] = useState<'continuous_exposure' | 'pulse_chase'>('continuous_exposure');
  const [kineticEndpoint, setKineticEndpoint] = useState<keyof WellSummaryRow>('meanInternalizationFraction');
  const [pharmModel, setPharmModel] = useState<'3PL' | '4PL'>('4PL');
  const [pharmEndpoint, setPharmEndpoint] = useState<keyof WellSummaryRow>('meanInternalizationFraction');
  const [absThreshold, setAbsThreshold] = useState<string>('0.5');
  const [figureType, setFigureType] = useState<
    'stacked_compartments' | 'cytofluorogram' | 'enrichment_occupancy' | 'dose_response' | 'kinetics' | 'multi_organelle'
  >('stacked_compartments');
  const [figureTitle, setFigureTitle] = useState('ADC Subcellular Compartment Distribution');
  const [projectName, setProjectName] = useState('ADC_Trafficking_Session');

  const tiffInputRef = useRef<HTMLInputElement | null>(null);
  const sepChInputRef = useRef<HTMLInputElement | null>(null);
  const extTableInputRef = useRef<HTMLInputElement | null>(null);
  const plateCsvInputRef = useRef<HTMLInputElement | null>(null);
  const projJsonInputRef = useRef<HTMLInputElement | null>(null);

  const primaryPixel = bundle ? Object.values(bundle.pixelColocByOrganelle)[0] ?? null : null;
  const primaryObj = bundle ? Object.values(bundle.objectColocByOrganelle)[0] ?? null : null;

  // Compute kinetic fits grouped by compound from wellSummaries
  const kineticFits: KineticFitResult[] = useMemo(() => {
    const timed = wellSummaries.filter(
      (w) => w.metadata.controlType === 'sample' && w.metadata.treatmentDurationMin !== null && w.metadata.concentration === 25
    );
    const compounds = Array.from(new Set(timed.map((w) => w.metadata.compound))).filter(Boolean);
    return compounds.map((comp) => {
      const pts = timed
        .filter((w) => w.metadata.compound === comp)
        .map((w) => {
          const val = w[kineticEndpoint];
          return {
            timeMin: w.metadata.treatmentDurationMin!,
            value: typeof val === 'number' ? val : NaN,
            replicate: w.metadata.biologicalReplicate,
            compound: comp,
            cellLine: w.metadata.cellLine,
          };
        })
        .filter((p) => Number.isFinite(p.value));
      return fitTraffickingKinetics(pts, kineticDesign, String(kineticEndpoint), comp);
    });
  }, [wellSummaries, kineticDesign, kineticEndpoint]);

  // Compute pharmacology dose-response fits grouped by compound
  const doseResponseFits: DoseResponseFitResult[] = useMemo(() => {
    const dosed = wellSummaries.filter(
      (w) =>
        w.metadata.controlType === 'sample' &&
        w.metadata.concentration !== null &&
        w.metadata.concentration > 0 &&
        w.metadata.treatmentDurationMin === 120
    );
    const compounds = Array.from(new Set(dosed.map((w) => w.metadata.compound))).filter(Boolean);
    const parsedAbs = absThreshold.trim() !== '' && Number.isFinite(Number(absThreshold)) ? Number(absThreshold) : null;
    return compounds.map((comp) => {
      const pts = dosed
        .filter((w) => w.metadata.compound === comp)
        .map((w) => {
          const val = w[pharmEndpoint];
          return {
            concentration: w.metadata.concentration!,
            value: typeof val === 'number' ? val : NaN,
            replicate: w.metadata.biologicalReplicate,
            compound: comp,
            cellLine: w.metadata.cellLine,
          };
        })
        .filter((p) => Number.isFinite(p.value));
      return fitDoseResponse(pts, {
        endpoint: String(pharmEndpoint),
        groupLabel: comp,
        model: pharmModel,
        direction: 'auto',
        absoluteThreshold: parsedAbs,
      });
    });
  }, [wellSummaries, pharmModel, pharmEndpoint, absThreshold]);

  const meanCellMetric = (fn: (c: AnalysisResultsBundle['cellRows'][number]) => number | null): number | null => {
    if (!bundle) return null;
    const vals = bundle.cellRows
      .filter((c) => !c.excludedByQc)
      .map(fn)
      .filter((v): v is number => v !== null && Number.isFinite(v));
    return vals.length > 0 ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  };

  // ------------------------- DASHBOARD -------------------------
  if (section === 'dashboard') {
    const meanInt = meanCellMetric((c) => c.apparentInternalizationFraction.value);
    const meanDeliv = meanCellMetric((c) => c.organelleDeliveryFraction.value);
    const meanEff = meanCellMetric((c) => c.traffickingEfficiency.value);
    const meanEnrich = meanCellMetric((c) => c.occupancyAdjustedEnrichment.value);

    return (
      <div className="h-full overflow-y-auto p-5 space-y-5 bg-slate-950 text-slate-100">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-widest text-teal-400">
              ADC Trafficking Studio v0.1.0 — Colocalization Foundation
            </div>
            <h1 className="text-xl font-bold text-white mt-0.5">
              AI-Powered Colocalization, Internalization &amp; Subcellular Quantification
            </h1>
            <p className="text-xs text-slate-400 mt-1 max-w-2xl">
              100% client-side microscopy quantification preserving native 12/16/32-bit fluorescence intensities, dual-track preprocessing, trainable pixel classification, calibrated compartment ratios, spatial randomization, and 96/384-well pharmacology.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-1 rounded-full bg-amber-950/60 border border-amber-500/40 text-amber-300 text-[11px] font-semibold">
              RESEARCH USE ONLY
            </span>
            <button
              onClick={() => props.onNavigate('viewer')}
              className="px-3 py-1.5 rounded bg-teal-600 hover:bg-teal-500 text-white text-xs font-semibold"
            >
              Open Microscopy Viewer
            </button>
          </div>
        </div>

        {/* KPI Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <KpiCard
            label="Apparent Internalization"
            value={formatPercent(meanInt)}
            sub={`n = ${bundle?.cells.length ?? 0} cells • Intracellular / Total ADC`}
            accent="text-teal-300"
          />
          <KpiCard
            label="Organelle Delivery Fraction"
            value={formatPercent(meanDeliv)}
            sub={`Trafficking Efficiency: ${formatPercent(meanEff)}`}
            accent="text-emerald-300"
          />
          <KpiCard
            label="Pixel Colocalization (r / M1)"
            value={`${formatNumber(primaryPixel?.pearsonR, 3)} / ${formatNumber(primaryPixel?.mandersM1.value, 3)}`}
            sub={`M2: ${formatNumber(primaryPixel?.mandersM2.value, 3)} • ${primaryPixel?.thresholdMethod ?? '—'}`}
            accent="text-sky-300"
          />
          <KpiCard
            label="Object Overlap & Enrichment"
            value={`${primaryObj?.pctAdcPunctaAssociated.value !== null && primaryObj?.pctAdcPunctaAssociated.value !== undefined ? primaryObj.pctAdcPunctaAssociated.value.toFixed(1) + '%' : 'N/A'}`}
            sub={`Occupancy Enrichment: ${formatNumber(meanEnrich, 2)}×`}
            accent="text-amber-300"
          />
        </div>

        {/* Synthetic Validation & Demo Scenarios */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-teal-400" />
              Synthetic 16-Bit Ground-Truth Demonstration &amp; Validation Datasets
            </h2>
            <span className="text-[11px] text-slate-400">Zero proprietary data • Instant local execution</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
            {(
              [
                ['internalized_adc', 'Internalized ADC (37°C, 4ch)', 'Hoechst, CellBrite, ADC-AF488, LysoTracker (acidic compartments). High internalization & overlap.'],
                ['membrane_bound_4c', 'Surface-Bound Control (4°C, 4ch)', 'Predominantly plasma membrane-associated ADC with minimal internalization.'],
                ['multi_organelle_5ch', 'Multi-Organelle Panel (5ch)', 'Simultaneous LysoTracker acidic compartments + EEA1 early endosomes (independent fractions).'],
                ['zstack_projection_trap', '3D Z-Stack Projection Trap', 'ADC at Z=1, Acidic compartments at Z=4: illustrates MIP false colocalization vs Full 3D.'],
              ] as const
            ).map(([id, title, desc]) => (
              <button
                key={id}
                onClick={() => props.onLoadSynthetic(id)}
                className="text-left p-3 rounded-lg border border-slate-800 bg-slate-950/70 hover:border-teal-500/60 hover:bg-slate-900 transition-all space-y-1"
              >
                <div className="font-semibold text-teal-300">{title}</div>
                <div className="text-[11px] text-slate-400 leading-snug">{desc}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Active Execution Mode & Multi-Organelle Summary */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2 text-xs">
            <h3 className="font-semibold text-white">Active Computational Environment</h3>
            <div className="space-y-1.5 text-slate-300">
              <div className="flex justify-between">
                <span>Mode A (Browser Engine):</span>
                <span className="text-emerald-400 font-medium">Active (Local TypedArrays + Random Forest)</span>
              </div>
              <div className="flex justify-between">
                <span>Mode B (Local Python Engine):</span>
                <span className={localEngine.connected ? 'text-emerald-400 font-medium' : 'text-slate-400'}>
                  {localEngine.connected ? `Connected (${localEngine.device?.toUpperCase()})` : 'Not Connected (Optional)'}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Native Cellpose:</span>
                <span className={localEngine.cellposeAvailable ? 'text-emerald-400' : 'text-slate-500'}>
                  {localEngine.cellposeAvailable ? `v${localEngine.cellposeVersion}` : 'Unavailable (Local Engine Required)'}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Native ilastik CLI:</span>
                <span className={localEngine.ilastikAvailable ? 'text-emerald-400' : 'text-slate-500'}>
                  {localEngine.ilastikAvailable ? localEngine.ilastikVersion : 'Unavailable (Local Engine Required)'}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-4 space-y-2 text-xs">
            <h3 className="font-semibold text-amber-300 flex items-center gap-1.5">
              <AlertTriangle className="w-4 h-4" /> Mandatory Scientific Limitations
            </h3>
            <ul className="list-disc pl-4 space-y-1 text-[11px] text-amber-100/85">
              {SCIENTIFIC_LIMITATIONS_DISCLOSURES.slice(1, 5).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    );
  }

  // ------------------------- IMAGE IMPORT -------------------------
  if (section === 'import') {
    return (
      <div className="h-full overflow-y-auto p-5 space-y-5 bg-slate-950 text-slate-100 text-xs">
        <div>
          <h2 className="text-lg font-bold text-white">Image &amp; External Data Import</h2>
          <p className="text-slate-400">
            All files stay 100% local in browser memory. Native 12-bit, 16-bit, and 32-bit float intensities are preserved without 8-bit conversion.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (e.dataTransfer.files.length > 0) props.onImportFiles(e.dataTransfer.files);
            }}
            className="rounded-xl border-2 border-dashed border-slate-700 hover:border-teal-500 bg-slate-900/60 p-5 flex flex-col items-center text-center gap-2.5"
          >
            <Upload className="w-7 h-7 text-teal-400" />
            <div className="font-semibold text-white">Multichannel TIFF / OME-TIFF / PNG / JPEG</div>
            <p className="text-[11px] text-slate-400">
              Drag &amp; drop multi-page TIFF stacks, OME-TIFF (with XML calibration), or 8-bit review images.
            </p>
            <button
              onClick={() => tiffInputRef.current?.click()}
              className="px-3 py-1.5 rounded bg-teal-600 hover:bg-teal-500 text-white font-semibold"
            >
              Select Image Files
            </button>
            <input
              ref={tiffInputRef}
              type="file"
              multiple
              accept=".tif,.tiff,.ome.tif,.png,.jpg,.jpeg"
              className="hidden"
              onChange={(e) => e.target.files && props.onImportFiles(e.target.files)}
            />
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-col items-center text-center gap-2.5">
            <Layers className="w-7 h-7 text-sky-400" />
            <div className="font-semibold text-white">Combine Separate Monochrome Channels</div>
            <p className="text-[11px] text-slate-400">
              Select 2–8 monochrome TIFF files from Operetta/ImageXpress/Nikon exports to merge into one multichannel field.
            </p>
            <button
              onClick={() => sepChInputRef.current?.click()}
              className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-100 font-semibold"
            >
              Merge Monochrome TIFFs
            </button>
            <input
              ref={sepChInputRef}
              type="file"
              multiple
              accept=".tif,.tiff"
              className="hidden"
              onChange={(e) => e.target.files && props.onImportSeparateChannels(e.target.files)}
            />
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-col items-center text-center gap-2.5">
            <Database className="w-7 h-7 text-amber-400" />
            <div className="font-semibold text-white">Harmony TXT / CSV / TSV Data-Only Mode</div>
            <p className="text-[11px] text-slate-400">
              Import pre-segmented object-level tables for compartment ratios, plate summaries, kinetics &amp; pharmacology.
            </p>
            <button
              onClick={() => extTableInputRef.current?.click()}
              className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-100 font-semibold"
            >
              Import Tabular Export
            </button>
            <input
              ref={extTableInputRef}
              type="file"
              accept=".txt,.csv,.tsv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) props.onImportExternalTable(f);
              }}
            />
          </div>
        </div>

        {/* Active Dataset Acquisition Metadata & Representation Mode */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="font-semibold text-white">Active Dataset Calibration &amp; Dimensionality</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div>
              <span className="text-slate-400 block">Dataset</span>
              <span className="font-mono text-slate-100">{dataset.name}</span>
            </div>
            <div>
              <span className="text-slate-400 block">Dimensions (W×H×Z×T×C)</span>
              <span className="font-mono text-slate-100">
                {dataset.width}×{dataset.height}×{dataset.sizeZ}×{dataset.sizeT}×{dataset.sizeC}
              </span>
            </div>
            <label className="block">
              <span className="text-slate-400 block">Pixel Size (µm/px)</span>
              <input
                type="number"
                step={0.005}
                value={dataset.metadata.pixelSizeUm ?? ''}
                placeholder="Uncalibrated"
                onChange={(e) =>
                  props.onChangeCalibration(
                    e.target.value ? Number(e.target.value) : null,
                    dataset.metadata.zSpacingUm
                  )
                }
                className="w-full mt-0.5 bg-slate-950 border border-slate-700 rounded px-2 py-1 font-mono"
              />
            </label>
            <label className="block">
              <span className="text-slate-400 block">Optical Representation Mode</span>
              <select
                value={dataset.representationMode}
                onChange={(e) => props.onChangeRepresentationMode(e.target.value as RepresentationMode)}
                className="w-full mt-0.5 bg-slate-950 border border-slate-700 rounded px-2 py-1"
              >
                <option value="single_slice">Single Optical Section</option>
                <option value="mip">Maximum-Intensity Projection (MIP)</option>
                <option value="mean_ip">Mean-Intensity Projection</option>
                <option value="full_3d">Full 3D Volumetric Stack</option>
              </select>
            </label>
          </div>
          <div className="text-[11px] font-mono text-slate-400">
            SHA-256: {dataset.metadata.sha256} • Format: {dataset.metadata.sourceFormat} • Bit Depth: {dataset.metadata.bitDepth}-bit
          </div>
        </div>

        {/* External Harmony / Tabular Import Preview */}
        {props.externalTable && (
          <div className="rounded-xl border border-amber-500/40 bg-slate-900/70 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="font-semibold text-amber-300">
                Loaded External Table ({props.externalTable.sourceFormat} — {props.externalTable.rows.length} rows)
              </h3>
              <span className="text-[10px] text-amber-200 bg-amber-950/60 px-2 py-0.5 rounded">
                Pixel-level Pearson/Manders require original images or masks
              </span>
            </div>
            <div className="overflow-x-auto max-h-48">
              <table className="w-full text-left border-collapse text-[11px]">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    {props.externalTable.headers.slice(0, 10).map((h) => (
                      <th key={h} className="p-1.5">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {props.externalTable.rows.slice(0, 8).map((row, idx) => (
                    <tr key={idx} className="border-b border-slate-800/50">
                      {props.externalTable!.headers.slice(0, 10).map((h) => (
                        <td key={h} className="p-1.5 font-mono">{String(row[h] ?? '')}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  // ------------------------- PLATE MAP & PLATE RESULTS -------------------------
  if (section === 'plate-map' || section === 'plate-results') {
    const numRows = plateMap.format === 96 ? 8 : 16;
    const numCols = plateMap.format === 96 ? 12 : 24;
    const summaryByWell = new Map(wellSummaries.map((w) => [w.well, w]));
    const selectedWellMeta = plateMap.wells[selectedWellId];
    const selectedWellSummary = summaryByWell.get(selectedWellId);

    // Value range for plate heatmap coloring
    const metricVals = wellSummaries
      .map((w) => w[heatmapEndpoint])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const minVal = metricVals.length > 0 ? Math.min(...metricVals) : 0;
    const maxVal = metricVals.length > 0 ? Math.max(...metricVals) : 1;

    const heatColor = (val: number | null) => {
      if (val === null || !Number.isFinite(val)) return 'rgba(30,41,59,0.5)';
      const t = maxVal > minVal ? (val - minVal) / (maxVal - minVal) : 0.5;
      const r = Math.round(15 + t * 15);
      const g = Math.round(45 + t * 185);
      const b = Math.round(70 + t * 120);
      return `rgb(${r}, ${g}, ${b})`;
    };

    return (
      <div className="h-full overflow-y-auto p-5 space-y-4 bg-slate-950 text-slate-100 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-white">
              {section === 'plate-map' ? 'High-Content Plate Map Editor' : '96 / 384-Well Plate Heatmap & Summaries'}
            </h2>
            <p className="text-slate-400">
              {plateMap.plateId} ({plateMap.format}-well) • Default cell-weighted aggregation across fields • Click any well to inspect.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={String(heatmapEndpoint)}
              onChange={(e) => setHeatmapEndpoint(e.target.value as keyof WellSummaryRow)}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="meanInternalizationFraction">Apparent Internalization Fraction</option>
              <option value="meanOrganelleDeliveryFraction">Organelle Delivery Fraction</option>
              <option value="meanTraffickingEfficiency">Intracellular Trafficking Efficiency</option>
              <option value="meanIntensityEnrichment">Intensity Enrichment (×)</option>
              <option value="meanPearsonR">Pearson Correlation (r)</option>
              <option value="meanMandersM1">Thresholded Manders M1</option>
              <option value="meanPctPunctaAssociated">% ADC Puncta Associated</option>
              <option value="meanPunctaPerCell">ADC Puncta / Cell</option>
            </select>
            <button
              onClick={() => plateCsvInputRef.current?.click()}
              className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
            >
              Import Plate CSV
            </button>
            <input
              ref={plateCsvInputRef}
              type="file"
              accept=".csv,.tsv,.txt"
              className="hidden"
              onChange={async (e) => {
                const f = e.target.files?.[0];
                if (!f) return;
                const txt = await f.text();
                props.onUpdatePlateMap(parsePlateMapCsv(txt, plateMap.format));
              }}
            />
          </div>
        </div>

        {/* Interactive Plate Grid */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 overflow-x-auto">
          <div
            className="grid gap-1"
            style={{ gridTemplateColumns: `28px repeat(${numCols}, minmax(44px, 1fr))` }}
          >
            <div />
            {Array.from({ length: numCols }, (_, c) => (
              <div key={c} className="text-center text-[10px] font-mono text-slate-400">
                {String(c + 1).padStart(2, '0')}
              </div>
            ))}
            {Array.from({ length: numRows }, (_, r) => {
              const rowLetter = String.fromCharCode(65 + r);
              return (
                <React.Fragment key={rowLetter}>
                  <div className="flex items-center justify-center font-mono text-[11px] font-semibold text-slate-400">
                    {rowLetter}
                  </div>
                  {Array.from({ length: numCols }, (_, c) => {
                    const well = `${rowLetter}${String(c + 1).padStart(2, '0')}`;
                    const meta = plateMap.wells[well];
                    const sum = summaryByWell.get(well);
                    const rawVal = sum ? sum[heatmapEndpoint] : null;
                    const numVal = typeof rawVal === 'number' ? rawVal : null;
                    const isSel = selectedWellId === well;
                    return (
                      <button
                        key={well}
                        onClick={() => {
                          setSelectedWellId(well);
                          props.onSelectWell(well);
                        }}
                        style={{
                          backgroundColor:
                            section === 'plate-results'
                              ? heatColor(numVal)
                              : meta?.controlType === 'empty'
                                ? 'rgba(15,23,42,0.7)'
                                : meta?.controlType === 'sample'
                                  ? 'rgba(13,148,136,0.35)'
                                  : 'rgba(217,119,6,0.35)',
                        }}
                        className={`h-11 rounded border text-[9px] p-1 flex flex-col justify-between transition-all ${
                          isSel ? 'border-white ring-2 ring-teal-400' : 'border-slate-700/70 hover:border-teal-400'
                        }`}
                        title={`${well}: ${meta?.compound || 'Empty'} ${meta?.concentration ?? ''}${meta?.concentration ? meta.concentrationUnit : ''}`}
                      >
                        <span className="font-mono font-bold text-slate-100 leading-none">{well}</span>
                        <span className="truncate text-slate-200/90 leading-none">
                          {section === 'plate-results'
                            ? numVal !== null
                              ? numVal.toFixed(2)
                              : '—'
                            : meta?.compound?.slice(0, 7) || '—'}
                        </span>
                      </button>
                    );
                  })}
                </React.Fragment>
              );
            })}
          </div>
        </div>

        {/* Selected Well Editor & Quantitative Summary */}
        {selectedWellMeta && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
              <div className="font-semibold text-teal-300">Well {selectedWellId} Metadata Editor</div>
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ['Compound / ADC', 'compound'],
                    ['Cell Line', 'cellLine'],
                  ] as const
                ).map(([lbl, field]) => (
                  <label key={field} className="block">
                    <span className="text-slate-400 text-[10px]">{lbl}</span>
                    <input
                      type="text"
                      value={selectedWellMeta[field]}
                      onChange={(e) =>
                        props.onUpdatePlateMap({
                          ...plateMap,
                          wells: {
                            ...plateMap.wells,
                            [selectedWellId]: { ...selectedWellMeta, [field]: e.target.value },
                          },
                        })
                      }
                      className="w-full mt-0.5 bg-slate-950 border border-slate-700 rounded px-2 py-1"
                    />
                  </label>
                ))}
                <label className="block">
                  <span className="text-slate-400 text-[10px]">Concentration ({selectedWellMeta.concentrationUnit})</span>
                  <input
                    type="number"
                    value={selectedWellMeta.concentration ?? ''}
                    onChange={(e) =>
                      props.onUpdatePlateMap({
                        ...plateMap,
                        wells: {
                          ...plateMap.wells,
                          [selectedWellId]: {
                            ...selectedWellMeta,
                            concentration: e.target.value ? Number(e.target.value) : null,
                          },
                        },
                      })
                    }
                    className="w-full mt-0.5 bg-slate-950 border border-slate-700 rounded px-2 py-1"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-400 text-[10px]">Control Type</span>
                  <select
                    value={selectedWellMeta.controlType}
                    onChange={(e) =>
                      props.onUpdatePlateMap({
                        ...plateMap,
                        wells: {
                          ...plateMap.wells,
                          [selectedWellId]: {
                            ...selectedWellMeta,
                            controlType: e.target.value as PlateWellMetadata['controlType'],
                          },
                        },
                      })
                    }
                    className="w-full mt-0.5 bg-slate-950 border border-slate-700 rounded px-2 py-1"
                  >
                    <option value="sample">Sample</option>
                    <option value="no_adc">No ADC</option>
                    <option value="nonbinding_ab">Nonbinding Antibody</option>
                    <option value="surface_ref">Surface-Binding Ref (4°C)</option>
                    <option value="internalization_ref">Internalization Ref (37°C)</option>
                    <option value="unstained">Unstained</option>
                    <option value="empty">Empty</option>
                  </select>
                </label>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-white">Well {selectedWellId} Quantitative Summary</span>
                <button
                  onClick={() => props.onNavigate('viewer')}
                  className="text-[11px] px-2 py-0.5 rounded bg-teal-600/80 hover:bg-teal-500 text-white"
                >
                  Open Images &amp; Masks
                </button>
              </div>
              {selectedWellSummary ? (
                <div className="grid grid-cols-2 gap-1.5 tabular-nums text-[11px]">
                  <span className="text-slate-400">Eligible Cells (Fields):</span>
                  <span className="text-right font-mono">{selectedWellSummary.cellCount} ({selectedWellSummary.fieldCount} fields)</span>
                  <span className="text-slate-400">Apparent Internalization:</span>
                  <span className="text-right font-mono text-teal-300">{formatPercent(selectedWellSummary.meanInternalizationFraction)}</span>
                  <span className="text-slate-400">Organelle Delivery:</span>
                  <span className="text-right font-mono">{formatPercent(selectedWellSummary.meanOrganelleDeliveryFraction)}</span>
                  <span className="text-slate-400">Trafficking Efficiency:</span>
                  <span className="text-right font-mono">{formatPercent(selectedWellSummary.meanTraffickingEfficiency)}</span>
                  <span className="text-slate-400">Pearson r / Manders M1:</span>
                  <span className="text-right font-mono">{formatNumber(selectedWellSummary.meanPearsonR, 3)} / {formatNumber(selectedWellSummary.meanMandersM1, 3)}</span>
                  <span className="text-slate-400">Intensity / Occ. Enrichment:</span>
                  <span className="text-right font-mono">{formatNumber(selectedWellSummary.meanIntensityEnrichment, 2)}× / {formatNumber(selectedWellSummary.meanOccupancyEnrichment, 2)}×</span>
                </div>
              ) : (
                <p className="text-slate-500">No analyzed fields mapped to well {selectedWellId}.</p>
              )}
            </div>
          </div>
        )}
      </div>
    );
  }

  // ------------------------- PIXEL / OBJECT / SPATIAL / QUANTIFICATION -------------------------
  if (section === 'pixel-coloc' || section === 'object-coloc' || section === 'spatial' || section === 'quantification') {
    if (!bundle) {
      return <div className="p-6 text-slate-400 text-xs">Run the analysis pipeline to inspect quantitative results.</div>;
    }

    return (
      <div className="h-full overflow-y-auto p-5 space-y-5 bg-slate-950 text-slate-100 text-xs">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-bold text-white">
              {section === 'pixel-coloc'
                ? 'Pixel-Based Colocalization Engine'
                : section === 'object-coloc'
                  ? 'Object-Based Puncta-Organelle Colocalization'
                  : section === 'spatial'
                    ? 'Spatial Distribution & Seeded Randomization Statistics'
                    : 'Compartment Quantification & Multi-Organelle Matrix'}
            </h2>
            <p className="text-slate-400">
              Dataset: {dataset.name} • Representation: {bundle.representationMode} • n = {bundle.cells.length} cells
            </p>
          </div>
          <button
            onClick={() => props.onNavigate('viewer')}
            className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-teal-300"
          >
            Back to Microscopy Viewer
          </button>
        </div>

        {/* Pixel Colocalization View */}
        {section === 'pixel-coloc' && primaryPixel && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <KpiCard label="Pearson r" value={formatNumber(primaryPixel.pearsonR, 4)} sub={`Spearman ρ: ${formatNumber(primaryPixel.spearmanRho, 4)}`} accent="text-teal-300" />
              <KpiCard label="Thresholded Manders M1" value={formatNumber(primaryPixel.mandersM1.value, 4)} sub="ADC overlapping organelle" accent="text-emerald-300" />
              <KpiCard label="Thresholded Manders M2" value={formatNumber(primaryPixel.mandersM2.value, 4)} sub="Organelle overlapping ADC" accent="text-sky-300" />
              <KpiCard label="MOC / Li ICQ / Dice" value={`${formatNumber(primaryPixel.mandersOverlapCoeff, 3)} / ${formatNumber(primaryPixel.liIcq, 3)} / ${formatNumber(primaryPixel.diceCoefficient, 3)}`} sub={`Jaccard: ${formatNumber(primaryPixel.jaccardIndex, 3)}`} accent="text-amber-300" />
            </div>
            <div className="text-[11px] font-mono bg-slate-900 border border-slate-800 rounded p-2.5 text-slate-300">
              <strong>Convention:</strong> {primaryPixel.thresholdConvention}
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <PlotlyChart
                height={330}
                darkMode={darkMode}
                exportFilename="cytofluorogram"
                data={[
                  {
                    type: 'scattergl',
                    mode: 'markers',
                    x: primaryPixel.scatterSample.a,
                    y: primaryPixel.scatterSample.b,
                    marker: { size: 4, color: '#14b8a6', opacity: 0.45 },
                    name: 'ROI Pixels',
                  },
                ]}
                layout={{
                  title: { text: `Intensity Cytofluorogram — ${primaryPixel.channelAName} vs ${primaryPixel.channelBName}` },
                  xaxis: { title: { text: `${primaryPixel.channelAName} (Quantitative Intensity)` } },
                  yaxis: { title: { text: `${primaryPixel.channelBName} (Quantitative Intensity)` } },
                  shapes: [
                    { type: 'line', x0: primaryPixel.thresholdA, x1: primaryPixel.thresholdA, y0: 0, y1: 1, yref: 'paper', line: { color: '#f59e0b', dash: 'dash', width: 1.5 } },
                    { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: primaryPixel.thresholdB, y1: primaryPixel.thresholdB, line: { color: '#ef4444', dash: 'dash', width: 1.5 } },
                  ],
                }}
              />
            </div>
          </>
        )}

        {/* Object Colocalization View */}
        {section === 'object-coloc' && primaryObj && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <KpiCard label="ADC Puncta Associated" value={`${primaryObj.pctAdcPunctaAssociated.value?.toFixed(1) ?? 'N/A'}%`} sub={`${primaryObj.associatedAdcPunctaCount} / ${primaryObj.totalAdcPuncta} puncta`} accent="text-emerald-300" />
              <KpiCard label="Organelles Containing ADC" value={`${primaryObj.pctOrganellesWithAdc.value?.toFixed(1) ?? 'N/A'}%`} sub={`${primaryObj.adcPositiveOrganelleCount} / ${primaryObj.totalOrganelles} organelles`} accent="text-teal-300" />
              <KpiCard label="Median Boundary Dist" value={`${formatNumber(primaryObj.medianNearestBoundaryDistUm, 2)} µm`} sub={`Mean: ${formatNumber(primaryObj.meanNearestBoundaryDistUm, 2)} µm`} accent="text-sky-300" />
              <KpiCard label="Puncta per Organelle" value={formatNumber(primaryObj.adcPunctaPerOrganelle.value, 2)} sub={`Mean ADC/org: ${formatNumber(primaryObj.meanAdcIntensityPerOrganelle, 0)}`} accent="text-amber-300" />
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <PlotlyChart
                height={300}
                darkMode={darkMode}
                data={[
                  {
                    type: 'histogram',
                    x: primaryObj.associations.map((a) => a.adcOverlapFraction * 100),
                    marker: { color: '#14b8a6' },
                    name: 'ADC Punctum Overlap %',
                  },
                ]}
                layout={{
                  title: { text: 'Distribution of ADC Punctum Overlap with Primary Organelle (%)' },
                  xaxis: { title: { text: 'Punctum Area Overlap (%)' } },
                  yaxis: { title: { text: 'Puncta Count' } },
                }}
              />
            </div>
          </>
        )}

        {/* Spatial Analysis & Randomization View */}
        {section === 'spatial' && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <KpiCard label="Mean Dist to Membrane" value={`${formatNumber(bundle.spatialAnalysis.meanDistToMembraneUm, 2)} µm`} sub="Cell-shape-aware EDT" accent="text-cyan-300" />
              <KpiCard label="Mean Dist to Nucleus" value={`${formatNumber(bundle.spatialAnalysis.meanDistToNucleusUm, 2)} µm`} sub="Calibrated nuclear surface" accent="text-blue-300" />
              <KpiCard label="Perinuclear Enrichment" value={`${formatNumber(bundle.spatialAnalysis.perinuclearEnrichment.value, 2)}×`} sub={`Peripheral: ${formatNumber(bundle.spatialAnalysis.peripheralEnrichment.value, 2)}×`} accent="text-teal-300" />
              <KpiCard label="Organelle Clustering (R)" value={formatNumber(bundle.spatialAnalysis.organelleClusteringIndex, 2)} sub="<1 clustered • ~1 random • >1 dispersed" accent="text-amber-300" />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
                <PlotlyChart
                  height={280}
                  darkMode={darkMode}
                  data={[
                    {
                      type: 'bar',
                      name: 'ADC Puncta',
                      x: bundle.spatialAnalysis.radialHistogramBins.map((b) => b.binCenter.toFixed(2)),
                      y: bundle.spatialAnalysis.radialHistogramBins.map((b) => b.adcCount),
                      marker: { color: '#22c55e' },
                    },
                    {
                      type: 'bar',
                      name: 'Organelles',
                      x: bundle.spatialAnalysis.radialHistogramBins.map((b) => b.binCenter.toFixed(2)),
                      y: bundle.spatialAnalysis.radialHistogramBins.map((b) => b.organelleCount),
                      marker: { color: '#ef4444' },
                    },
                  ]}
                  layout={{
                    title: { text: 'Normalized Radial Distribution (0 = Perinuclear, 1 = Peripheral)' },
                    barmode: 'group',
                    xaxis: { title: { text: 'Normalized Radial Position' } },
                    yaxis: { title: { text: 'Object Count' } },
                  }}
                />
              </div>

              {bundle.spatialAnalysis.randomizationTests.map((rt) => (
                <div key={rt.model} className="rounded-xl border border-slate-800 bg-slate-900 p-3 space-y-2">
                  <div className="flex justify-between items-center">
                    <span className="font-semibold text-teal-300">{rt.metricName}</span>
                    <span className="font-mono text-[11px] text-emerald-300">
                      obs={rt.observed.toFixed(3)} • null={rt.nullMean.toFixed(3)}±{rt.nullStd.toFixed(3)} • z={formatNumber(rt.zScore, 2)} • p={rt.empiricalPValue.toFixed(4)}
                    </span>
                  </div>
                  <p className="text-[10px] text-slate-400">{rt.nullModelDescription}</p>
                  <PlotlyChart
                    height={210}
                    darkMode={darkMode}
                    data={[
                      { type: 'histogram', x: rt.nullDistribution, name: 'Null Distribution', marker: { color: '#64748b' } },
                    ]}
                    layout={{
                      margin: { l: 42, r: 14, t: 16, b: 36 },
                      xaxis: { title: { text: 'Null Statistic' } },
                      shapes: [
                        { type: 'line', x0: rt.observed, x1: rt.observed, y0: 0, y1: 1, yref: 'paper', line: { color: '#14b8a6', width: 2.5 } },
                      ],
                    }}
                  />
                </div>
              ))}
            </div>
          </>
        )}

        {/* Multi-Organelle Quantification View */}
        {section === 'quantification' && (
          <>
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-2">
              <h3 className="font-semibold text-white">Multi-Organelle Colocalization Matrix &amp; Trafficking Fingerprint</h3>
              <p className="text-[11px] text-slate-400">
                When multiple organelle channels are assigned, organelle masks may overlap and individual delivery fractions are reported independently (never forced to sum to 100%).
              </p>
              <table className="w-full text-left border-collapse tabular-nums mt-2">
                <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 px-2">Organelle Compartment</th>
                    <th className="py-2 px-2">Pearson r</th>
                    <th className="py-2 px-2">Manders M1</th>
                    <th className="py-2 px-2">Manders M2</th>
                    <th className="py-2 px-2">Puncta Assoc %</th>
                    <th className="py-2 px-2">Delivery %</th>
                    <th className="py-2 px-2">Trafficking Eff %</th>
                    <th className="py-2 px-2">Int. Enrich.</th>
                    <th className="py-2 px-2">Occ. Enrich.</th>
                    <th className="py-2 px-2">Mean Dist (µm)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {bundle.multiOrganelleMatrix.rows.map((r) => (
                    <tr key={r.organelleChannelId}>
                      <td className="py-2 px-2 font-semibold text-teal-300">{r.organelleLabel}</td>
                      <td className="py-2 px-2">{formatNumber(r.pearsonR, 3)}</td>
                      <td className="py-2 px-2">{formatNumber(r.mandersM1, 3)}</td>
                      <td className="py-2 px-2">{formatNumber(r.mandersM2, 3)}</td>
                      <td className="py-2 px-2">{r.objectAssociationPct !== null ? `${r.objectAssociationPct.toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-2">{r.organelleDeliveryPct !== null ? `${r.organelleDeliveryPct.toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-2">{r.traffickingEfficiencyPct !== null ? `${r.traffickingEfficiencyPct.toFixed(1)}%` : 'N/A'}</td>
                      <td className="py-2 px-2">{formatNumber(r.intensityEnrichment, 2)}×</td>
                      <td className="py-2 px-2">{formatNumber(r.occupancyEnrichment, 2)}×</td>
                      <td className="py-2 px-2">{formatNumber(r.meanBoundaryDistUm, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <PlotlyChart
                height={300}
                darkMode={darkMode}
                data={[
                  { type: 'bar', name: 'Membrane %', x: bundle.cellRows.map((c) => `C${c.cellId}`), y: bundle.cellRows.map((c) => (c.membraneToTotalRatio.value ?? 0) * 100), marker: { color: '#06b6d4' } },
                  { type: 'bar', name: 'Organelle-Assoc %', x: bundle.cellRows.map((c) => `C${c.cellId}`), y: bundle.cellRows.map((c) => (c.organelleDeliveryFraction.value ?? 0) * 100), marker: { color: '#ef4444' } },
                  { type: 'bar', name: 'Non-Organelle Intra %', x: bundle.cellRows.map((c) => `C${c.cellId}`), y: bundle.cellRows.map((c) => Math.max(0, ((c.apparentInternalizationFraction.value ?? 0) - (c.organelleDeliveryFraction.value ?? 0)) * 100)), marker: { color: '#22c55e' } },
                ]}
                layout={{
                  title: { text: 'Mutually Exclusive Per-Cell ADC Compartment Distribution (%)' },
                  barmode: 'stack',
                  yaxis: { title: { text: '% of Total Cell-Associated ADC' }, range: [0, 105] },
                }}
              />
            </div>
          </>
        )}
      </div>
    );
  }

  // ------------------------- TRAFFICKING KINETICS -------------------------
  if (section === 'kinetics') {
    const colors = ['#14b8a6', '#f59e0b', '#f43f5e', '#38bdf8'];
    return (
      <div className="h-full overflow-y-auto p-5 space-y-4 bg-slate-950 text-slate-100 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-white">Trafficking Kinetics Modeling</h2>
            <p className="text-slate-400">
              Continuous-exposure and pulse-chase designs are analyzed distinctly via damped Levenberg-Marquardt exponential fitting.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={kineticDesign}
              onChange={(e) => setKineticDesign(e.target.value as 'continuous_exposure' | 'pulse_chase')}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="continuous_exposure">Continuous Exposure</option>
              <option value="pulse_chase">Pulse-Chase</option>
            </select>
            <select
              value={String(kineticEndpoint)}
              onChange={(e) => setKineticEndpoint(e.target.value as keyof WellSummaryRow)}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="meanInternalizationFraction">Apparent Internalization Fraction</option>
              <option value="meanOrganelleDeliveryFraction">Organelle Delivery Fraction</option>
              <option value="meanTraffickingEfficiency">Trafficking Efficiency</option>
              <option value="meanIntensityEnrichment">Intensity Enrichment</option>
            </select>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
          <PlotlyChart
            height={340}
            darkMode={darkMode}
            exportFilename="trafficking_kinetics"
            data={kineticFits.flatMap((fit, idx) => [
              {
                type: 'scatter',
                mode: 'markers',
                name: `${fit.groupLabel} (obs)`,
                x: fit.residuals.map((r) => r.x),
                y: fit.residuals.map((r) => r.y),
                marker: { color: colors[idx % colors.length], size: 7 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: `${fit.groupLabel} (t½=${formatNumber(fit.apparentHalfTimeMin, 1)}m)`,
                x: fit.curveX,
                y: fit.curveY,
                line: { color: colors[idx % colors.length], width: 2.5 },
              },
            ])}
            layout={{
              title: { text: `Trafficking Kinetics (${kineticDesign.replace('_', ' ')})` },
              xaxis: { title: { text: 'Treatment Duration (min)' } },
              yaxis: { title: { text: String(kineticEndpoint) } },
            }}
          />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 overflow-x-auto">
          <table className="w-full text-left border-collapse tabular-nums">
            <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
              <tr>
                <th className="py-2 px-2">Compound</th>
                <th className="py-2 px-2">Apparent k (min⁻¹)</th>
                <th className="py-2 px-2">Apparent t½ (min)</th>
                <th className="py-2 px-2">Tmax (min)</th>
                <th className="py-2 px-2">Max Observed</th>
                <th className="py-2 px-2">Trafficking AUC</th>
                <th className="py-2 px-2">R²</th>
                <th className="py-2 px-2">RMSE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {kineticFits.map((f) => (
                <tr key={f.groupLabel}>
                  <td className="py-2 px-2 font-semibold text-teal-300">{f.groupLabel}</td>
                  <td className="py-2 px-2">{formatNumber(f.rateConstantPerMin, 4)}</td>
                  <td className="py-2 px-2 font-medium">{formatNumber(f.apparentHalfTimeMin, 1)}</td>
                  <td className="py-2 px-2">{f.tMaxObservedMin ?? '—'}</td>
                  <td className="py-2 px-2">{formatNumber(f.maxObservedValue, 3)}</td>
                  <td className="py-2 px-2">{formatNumber(f.traffickingAuc, 1)}</td>
                  <td className="py-2 px-2">{formatNumber(f.rSquared, 4)}</td>
                  <td className="py-2 px-2">{formatNumber(f.rmse, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  // ------------------------- PHARMACOLOGY -------------------------
  if (section === 'pharmacology') {
    const colors = ['#14b8a6', '#f59e0b', '#f43f5e', '#38bdf8'];
    return (
      <div className="h-full overflow-y-auto p-5 space-y-4 bg-slate-950 text-slate-100 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-white">Dose-Response Pharmacology (3PL / 4PL)</h2>
            <p className="text-slate-400">
              Biological replicates preserved • Jacobian 95% confidence intervals • Explicit extrapolation labeling for absolute potency.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={pharmModel}
              onChange={(e) => setPharmModel(e.target.value as '3PL' | '4PL')}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="4PL">4-Parameter Logistic (4PL)</option>
              <option value="3PL">3-Parameter Logistic (3PL, Hill=±1)</option>
            </select>
            <select
              value={String(pharmEndpoint)}
              onChange={(e) => setPharmEndpoint(e.target.value as keyof WellSummaryRow)}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="meanInternalizationFraction">Apparent Internalization Fraction</option>
              <option value="meanOrganelleDeliveryFraction">Organelle Delivery Fraction</option>
              <option value="meanMandersM1">Manders M1</option>
              <option value="meanPunctaPerCell">ADC Puncta / Cell</option>
            </select>
            <label className="flex items-center gap-1 text-slate-300">
              Abs Thresh:
              <input
                type="text"
                value={absThreshold}
                onChange={(e) => setAbsThreshold(e.target.value)}
                className="w-16 bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono"
              />
            </label>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
          <PlotlyChart
            height={340}
            darkMode={darkMode}
            exportFilename="dose_response_curves"
            data={doseResponseFits.flatMap((fit, idx) => [
              {
                type: 'scatter',
                mode: 'markers',
                name: `${fit.groupLabel} (replicates)`,
                x: fit.residuals.map((r) => r.concentration),
                y: fit.residuals.map((r) => r.observed),
                marker: { color: colors[idx % colors.length], size: 7 },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: `${fit.groupLabel} (EC50=${formatNumber(fit.relativeEc50, 2)} nM)`,
                x: fit.curveX,
                y: fit.curveY,
                line: { color: colors[idx % colors.length], width: 2.5 },
              },
            ])}
            layout={{
              title: { text: `${pharmModel} Dose-Response Comparison` },
              xaxis: { title: { text: 'Concentration (nM, log scale)' }, type: 'log' },
              yaxis: { title: { text: String(pharmEndpoint) } },
            }}
          />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 overflow-x-auto">
          <table className="w-full text-left border-collapse tabular-nums">
            <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
              <tr>
                <th className="py-2 px-2">Compound</th>
                <th className="py-2 px-2">Rel. EC50/IC50 (nM)</th>
                <th className="py-2 px-2">95% CI</th>
                <th className="py-2 px-2">Hill Slope</th>
                <th className="py-2 px-2">Emax / Max Obs</th>
                <th className="py-2 px-2">Abs. Potency</th>
                <th className="py-2 px-2">AUC (logC)</th>
                <th className="py-2 px-2">R² / RMSE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {doseResponseFits.map((f) => (
                <tr key={f.groupLabel}>
                  <td className="py-2 px-2 font-semibold text-teal-300">{f.groupLabel}</td>
                  <td className="py-2 px-2 font-medium">{formatNumber(f.relativeEc50, 2)}</td>
                  <td className="py-2 px-2 text-slate-400">
                    {f.ec50Ci95 ? `[${formatNumber(f.ec50Ci95[0], 2)}, ${formatNumber(f.ec50Ci95[1], 2)}]` : '—'}
                  </td>
                  <td className="py-2 px-2">{f.hillSlope.toFixed(2)}</td>
                  <td className="py-2 px-2">{f.emax.toFixed(3)} / {f.maxObservedEffect.toFixed(3)}</td>
                  <td className="py-2 px-2">
                    {formatNumber(f.absolutePotency, 2)}
                    {f.absolutePotencyExtrapolated && (
                      <span className="ml-1 px-1 py-0.5 rounded bg-amber-950 text-amber-300 text-[9px]">EXTRAP</span>
                    )}
                  </td>
                  <td className="py-2 px-2">{formatNumber(f.aucLogConc, 3)}</td>
                  <td className="py-2 px-2">{formatNumber(f.rSquared, 4)} / {formatNumber(f.rmse, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  // ------------------------- SCIENTIFIC FIGURES -------------------------
  if (section === 'figures') {
    const plotData: Plotly.Data[] = (() => {
      if (figureType === 'stacked_compartments' && bundle) {
        return [
          { type: 'bar', name: 'Membrane', x: bundle.cellRows.map((c) => `Cell ${c.cellId}`), y: bundle.cellRows.map((c) => (c.membraneToTotalRatio.value ?? 0) * 100), marker: { color: '#06b6d4' } },
          { type: 'bar', name: 'Organelle-Assoc', x: bundle.cellRows.map((c) => `Cell ${c.cellId}`), y: bundle.cellRows.map((c) => (c.organelleDeliveryFraction.value ?? 0) * 100), marker: { color: '#ef4444' } },
          { type: 'bar', name: 'Other Intracellular', x: bundle.cellRows.map((c) => `Cell ${c.cellId}`), y: bundle.cellRows.map((c) => Math.max(0, ((c.apparentInternalizationFraction.value ?? 0) - (c.organelleDeliveryFraction.value ?? 0)) * 100)), marker: { color: '#14b8a6' } },
        ];
      }
      if (figureType === 'enrichment_occupancy' && bundle) {
        return [
          {
            type: 'scatter',
            mode: 'markers',
            name: 'Single Cells',
            x: bundle.cellRows.map((c) => (c.organelleAreaFraction.value ?? 0) * 100),
            y: bundle.cellRows.map((c) => c.occupancyAdjustedEnrichment.value ?? 0),
            text: bundle.cellRows.map((c) => `Cell #${c.cellId}`),
            marker: { size: 11, color: '#14b8a6' },
          },
        ];
      }
      if (figureType === 'cytofluorogram' && primaryPixel) {
        return [
          {
            type: 'scattergl',
            mode: 'markers',
            x: primaryPixel.scatterSample.a,
            y: primaryPixel.scatterSample.b,
            marker: { size: 4, color: '#2dd4bf', opacity: 0.45 },
          },
        ];
      }
      if (figureType === 'dose_response') {
        return doseResponseFits.map((f) => ({
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: f.groupLabel,
          x: f.curveX,
          y: f.curveY,
        }));
      }
      if (figureType === 'kinetics') {
        return kineticFits.map((f) => ({
          type: 'scatter' as const,
          mode: 'lines' as const,
          name: f.groupLabel,
          x: f.curveX,
          y: f.curveY,
        }));
      }
      if (figureType === 'multi_organelle' && bundle) {
        return [
          {
            type: 'heatmap',
            x: ['Pearson r', 'Manders M1', 'Manders M2', 'Occ. Enrich (norm)'],
            y: bundle.multiOrganelleMatrix.rows.map((r) => r.organelleLabel),
            z: bundle.multiOrganelleMatrix.rows.map((r) => [
              r.pearsonR ?? 0,
              r.mandersM1 ?? 0,
              r.mandersM2 ?? 0,
              Math.min(1, (r.occupancyEnrichment ?? 0) / 5),
            ]),
            colorscale: 'Teal',
          },
        ];
      }
      return [];
    })();

    return (
      <div className="h-full overflow-y-auto p-5 space-y-4 bg-slate-950 text-slate-100 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-white">Publication-Quality Scientific Figure Studio</h2>
            <p className="text-slate-400">Use the Plotly modebar camera icon to export publication-grade SVG or high-DPI PNG directly.</p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={figureType}
              onChange={(e) => setFigureType(e.target.value as typeof figureType)}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1"
            >
              <option value="stacked_compartments">Stacked Compartment Distribution</option>
              <option value="enrichment_occupancy">Enrichment vs Organelle Occupancy</option>
              <option value="cytofluorogram">Intensity Cytofluorogram</option>
              <option value="dose_response">Dose-Response Comparison</option>
              <option value="kinetics">Trafficking Time-Course</option>
              <option value="multi_organelle">Multi-Organelle Trafficking Fingerprint</option>
            </select>
            <input
              type="text"
              value={figureTitle}
              onChange={(e) => setFigureTitle(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1 w-64"
              placeholder="Custom Figure Title"
            />
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <PlotlyChart
            height={420}
            darkMode={darkMode}
            exportFilename={figureType}
            data={plotData}
            layout={{
              title: { text: `${figureTitle} (n=${bundle?.cells.length ?? 0} cells • Research Use Only)` },
              barmode: figureType === 'stacked_compartments' ? 'stack' : undefined,
              xaxis: figureType === 'dose_response' ? { type: 'log', title: { text: 'Concentration (nM)' } } : undefined,
            }}
          />
        </div>
      </div>
    );
  }

  // ------------------------- EXPORT CENTER & PROJECT REPRODUCIBILITY -------------------------
  if (section === 'export') {
    return (
      <div className="h-full overflow-y-auto p-5 space-y-5 bg-slate-950 text-slate-100 text-xs">
        <div>
          <h2 className="text-lg font-bold text-white">Export Center &amp; Reproducible Project Packages</h2>
          <p className="text-slate-400">
            All exports are generated locally in the browser with SHA-256 dataset checksums, recorded parameters, QC logs, and scientific limitations.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
          <button
            id="btn-export-xlsx"
            onClick={props.onExportExcelReport}
            className="p-4 rounded-xl border border-teal-500/40 bg-teal-950/25 hover:bg-teal-950/45 text-left space-y-1.5"
          >
            <FileSpreadsheet className="w-6 h-6 text-teal-400" />
            <div className="font-semibold text-white">Comprehensive 15-Sheet Excel (.xlsx)</div>
            <div className="text-[11px] text-slate-400">All 15 structured worksheets (Summary, Plate, Single-Cell, Puncta, Organelles, Associations, Coloc, Spatial, Pharmacology, Kinetics, QC, Limitations).</div>
          </button>

          <button
            id="btn-export-csv"
            onClick={props.onExportCsvCells}
            className="p-4 rounded-xl border border-slate-800 bg-slate-900/70 hover:border-teal-500/50 text-left space-y-1.5"
          >
            <Download className="w-6 h-6 text-emerald-400" />
            <div className="font-semibold text-white">Single-Cell Quantification CSV</div>
            <div className="text-[11px] text-slate-400">All compartment intensities, ratios, enrichment, and QC exclusion flags for R/Python/Prism.</div>
          </button>

          <button
            onClick={props.onExportCsvAssociations}
            className="p-4 rounded-xl border border-slate-800 bg-slate-900/70 hover:border-teal-500/50 text-left space-y-1.5"
          >
            <Download className="w-6 h-6 text-sky-400" />
            <div className="font-semibold text-white">Object Associations CSV</div>
            <div className="text-[11px] text-slate-400">Per-punctum overlap fractions, IoU, Dice, calibrated boundary distances, and classification rationale.</div>
          </button>

          <button
            onClick={props.onExportHtmlReport}
            className="p-4 rounded-xl border border-slate-800 bg-slate-900/70 hover:border-teal-500/50 text-left space-y-1.5"
          >
            <FileText className="w-6 h-6 text-amber-400" />
            <div className="font-semibold text-white">Self-Contained HTML Report</div>
            <div className="text-[11px] text-slate-400">Standalone archivable scientific summary with parameters, QC audit, and caveats.</div>
          </button>
        </div>

        {/* 16-bit Labeled Mask TIFF Exports */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2.5">
          <div className="font-semibold text-white">Native 16-Bit Labeled Mask TIFF Exports</div>
          <div className="flex flex-wrap gap-2">
            {(
              [
                ['cells', 'Whole-Cell Mask (.tif)'],
                ['nuclei', 'Nuclear Mask (.tif)'],
                ['adc_puncta', 'ADC Puncta Mask (.tif)'],
                ['primary_organelle', 'Primary Organelle Mask (.tif)'],
              ] as const
            ).map(([kind, label]) => (
              <button
                key={kind}
                onClick={() => props.onExportMaskTiff(kind)}
                className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5 text-teal-400" /> {label}
              </button>
            ))}
          </div>
        </div>

        {/* Project Save / Reopen (IndexedDB + Portable JSON) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="font-semibold text-white">Save &amp; Reopen Analysis Configuration (IndexedDB + Portable JSON)</div>
          <p className="text-[11px] text-slate-400">
            Browser IndexedDB is local and subject to browser storage eviction; export portable `.json` project packages for permanent archival. Original imported images are never overwritten.
          </p>
          <div className="flex flex-wrap gap-2 items-center">
            <input
              type="text"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 w-60"
              placeholder="Project snapshot name..."
            />
            <button
              id="btn-save-project"
              onClick={() => props.onSaveProjectLocal(projectName)}
              className="px-3 py-1.5 rounded bg-teal-600 hover:bg-teal-500 text-white font-semibold flex items-center gap-1.5"
            >
              <Save className="w-3.5 h-3.5" /> Save to Browser IndexedDB
            </button>
            <button
              onClick={props.onExportProjectJson}
              className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Export Portable JSON
            </button>
            <button
              onClick={() => projJsonInputRef.current?.click()}
              className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 flex items-center gap-1.5"
            >
              <FolderOpen className="w-3.5 h-3.5" /> Load Project JSON
            </button>
            <input
              ref={projJsonInputRef}
              type="file"
              accept=".json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) props.onImportProjectJson(f);
              }}
            />
          </div>

          {props.savedProjects.length > 0 && (
            <div className="space-y-1.5 pt-2 border-t border-slate-800">
              <div className="text-[11px] font-semibold text-slate-300">Saved Browser Snapshots ({props.savedProjects.length})</div>
              {props.savedProjects.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between p-2 rounded bg-slate-950 border border-slate-800"
                >
                  <div>
                    <div className="font-semibold text-slate-100">{p.name}</div>
                    <div className="text-[10px] text-slate-400 font-mono">
                      {p.savedAt.slice(0, 19).replace('T', ' ')} • v{p.softwareVersion} • SHA:{p.datasetChecksum.slice(0, 10)}
                    </div>
                  </div>
                  <button
                    onClick={() => props.onLoadSavedProject(p)}
                    className="px-2.5 py-1 rounded bg-teal-700 hover:bg-teal-600 text-white text-[11px]"
                  >
                    Reopen Config
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  }

  // ------------------------- SETTINGS & DOCUMENTATION -------------------------
  if (section === 'settings' || section === 'documentation') {
    return (
      <div className="h-full overflow-y-auto p-5 space-y-5 bg-slate-950 text-slate-100 text-xs">
        {section === 'settings' ? (
          <>
            <div>
              <h2 className="text-lg font-bold text-white">Local Computational Engine &amp; Security Settings</h2>
              <p className="text-slate-400">
                Connect to the optional workstation-local Python FastAPI service for native Cellpose, native ilastik, and large-scale 3D volumetric processing.
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="font-semibold text-white">Mode B — Optional Local Python Companion Engine</div>
                <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${localEngine.connected ? 'bg-emerald-950 text-emerald-300' : 'bg-slate-800 text-slate-400'}`}>
                  {localEngine.connected ? 'Connected' : 'Disconnected'}
                </span>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={props.localEngineUrl}
                  onChange={(e) => props.onChangeLocalEngineUrl(e.target.value)}
                  className="flex-1 bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 font-mono"
                />
                <button
                  onClick={() => props.onProbeLocalEngine(props.localEngineUrl)}
                  className="px-3 py-1.5 rounded bg-teal-600 hover:bg-teal-500 text-white font-semibold flex items-center gap-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" /> Test Connection
                </button>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px]">
                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Native Cellpose</div>
                  <div className="font-semibold mt-0.5 flex items-center gap-1">
                    {localEngine.cellposeAvailable ? (
                      <><CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> v{localEngine.cellposeVersion}</>
                    ) : (
                      <><XCircle className="w-3.5 h-3.5 text-slate-500" /> Not Available</>
                    )}
                  </div>
                </div>
                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Native ilastik CLI</div>
                  <div className="font-semibold mt-0.5 flex items-center gap-1">
                    {localEngine.ilastikAvailable ? (
                      <><CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> Ready</>
                    ) : (
                      <><XCircle className="w-3.5 h-3.5 text-slate-500" /> Not Available</>
                    )}
                  </div>
                </div>
                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Compute Device</div>
                  <div className="font-semibold mt-0.5">{localEngine.device?.toUpperCase() ?? 'Browser CPU/WebGPU'}</div>
                </div>
                <div className="p-2 rounded bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Data Privacy</div>
                  <div className="font-semibold text-emerald-400 mt-0.5">100% Local Only</div>
                </div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded p-3 font-mono text-[11px] text-slate-300 space-y-1">
                <div className="text-teal-400 font-sans font-semibold">Quick Workstation Launch (Same-Origin Localhost — No Browser Security Workarounds Needed):</div>
                <div># Windows PowerShell:</div>
                <div>.\scripts\setup-local-engine.ps1 -WithCellpose</div>
                <div>.\scripts\start-local-engine.ps1</div>
                <div className="pt-1"># Then open http://127.0.0.1:8765 directly in your browser.</div>
              </div>
            </div>
          </>
        ) : (
          <div className="space-y-4 max-w-3xl">
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <BookOpen className="w-5 h-5 text-teal-400" /> Scientific Methods, Caveats &amp; ilastik Training Guide
            </h2>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
              <h3 className="font-semibold text-teal-300">Core Trafficking Endpoints</h3>
              <ul className="list-disc pl-4 space-y-1 text-slate-300">
                <li><strong>Apparent Internalization Fraction</strong> = Intracellular ADC Integrated Intensity / Total Cell-Associated ADC Integrated Intensity.</li>
                <li><strong>Organelle Delivery Fraction</strong> = Organelle-Associated Intracellular ADC / Total Cell-Associated ADC.</li>
                <li><strong>Intracellular Trafficking Efficiency</strong> = Organelle-Associated Intracellular ADC / Total Intracellular ADC.</li>
                <li><strong>Intensity Enrichment</strong> = Mean ADC Intensity Inside Organelle Mask / Mean ADC Intensity Outside Organelle Mask (within cytoplasm).</li>
                <li><strong>Occupancy-Adjusted Enrichment</strong> = (Organelle Cytoplasmic ADC Fraction) / (Organelle Cytoplasmic Area or Volume Fraction).</li>
              </ul>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
              <h3 className="font-semibold text-teal-300 flex items-center gap-1.5">
                <Sparkles className="w-4 h-4" /> Creating an External Native ilastik Project (.ilp)
              </h3>
              <ol className="list-decimal pl-4 space-y-1 text-slate-300">
                <li>Open desktop <strong>ilastik</strong> and create a new <em>Pixel Classification</em> project.</li>
                <li>Load representative single-channel or multi-channel TIFFs (exclude ADC channel when training an organelle classifier to prevent circularity).</li>
                <li>Select multiscale intensity, edge, and texture features and draw class labels (Class 0 = Background, Class 1 = Target Puncta/Organelle).</li>
                <li>Save the trained <code>.ilp</code> project locally, set <code>ILASTIK_PATH</code>, start the optional Local Engine, and run headless inference from the <strong>AI Pixel Classifier</strong> panel.</li>
              </ol>
            </div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 space-y-2">
              <h3 className="font-semibold text-amber-300">Scientific Limitations &amp; Interpretation Boundaries</h3>
              <ul className="list-disc pl-4 space-y-1 text-amber-100/90">
                {SCIENTIFIC_LIMITATIONS_DISCLOSURES.map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    );
  }

  return null;
};

const KpiCard: React.FC<{ label: string; value: string; sub: string; accent?: string }> = ({
  label,
  value,
  sub,
  accent = 'text-white',
}) => (
  <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5 space-y-1">
    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">{label}</div>
    <div className={`text-xl font-bold tabular-nums ${accent}`}>{value}</div>
    <div className="text-[11px] text-slate-400 truncate">{sub}</div>
  </div>
);
