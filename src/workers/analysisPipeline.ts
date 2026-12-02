import type {
  AnalysisResultsBundle,
  CellSegmentationParams,
  CompartmentParams,
  DetectedObject,
  MicroscopyDataset,
  NuclearSegmentationParams,
  ObjectColocalizationSummary,
  PixelColocalizationConfig,
  PixelColocalizationResult,
  PreprocessingConfig,
  PunctaDetectionParams,
} from '../types';
import { runDualTrackPreprocessing } from '../segmentation/preprocessing';
import {
  alignNucleiToCells,
  extractObjectsFromLabels,
  segmentCellsClassical,
  segmentNucleiClassical,
} from '../segmentation/classicalSegmentation';
import { detectPuncta2D } from '../spot-detection/punctaDetector';
import { generateCompartmentMasks } from '../quantification/compartments';
import { computePixelColocalization } from '../colocalization/pixelColocalization';
import { buildMultiOrganelleMatrix, computeObjectColocalization } from '../colocalization/objectColocalization';
import { quantifyCells } from '../quantification/cellQuantification';
import { computeSpatialAnalysis } from '../spatial-analysis/spatialAnalysis';
import { runAutomaticQcChecks } from '../quantification/qcEngine';

export interface PipelineRunOptions {
  dataset: MicroscopyDataset;
  preprocessing: PreprocessingConfig;
  nuclearParams: NuclearSegmentationParams;
  cellParams: CellSegmentationParams;
  adcPunctaParams: PunctaDetectionParams;
  organellePunctaParams: PunctaDetectionParams;
  compartmentParams: CompartmentParams;
  pixelColocConfig: PixelColocalizationConfig;
  overlapThreshold?: number;
  distanceThresholdUm?: number;
  randomizationIterations?: number;
  randomizationSeed?: number;
  /** Optional pre-edited or AI/Cellpose/ilastik override masks */
  overrideNucleusLabels?: Int32Array | null;
  overrideCellLabels?: Int32Array | null;
  overrideAdcPunctaLabels?: Int32Array | null;
  overrideOrganelleLabels?: Record<string, Int32Array> | null;
  aiAdcProbMap?: Float32Array | null;
  aiOrganelleProbMaps?: Record<string, Float32Array> | null;
  excludedCellIds?: Set<number>;
  onProgress?: (pct: number, stage: string) => void;
}

export function runFullAnalysisPipeline(options: PipelineRunOptions): AnalysisResultsBundle {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const {
    dataset,
    preprocessing,
    nuclearParams,
    cellParams,
    adcPunctaParams,
    organellePunctaParams,
    compartmentParams,
    pixelColocConfig,
    overlapThreshold = 0.15,
    distanceThresholdUm = 0.75,
    randomizationIterations = 80,
    randomizationSeed = 42,
    onProgress,
  } = options;

  const { width, height, channels } = dataset;
  const pixelSizeUm = dataset.metadata.pixelSizeUm;

  onProgress?.(10, 'Dual-track preprocessing (quantitative & segmentation tracks)');
  const preproc = runDualTrackPreprocessing(dataset, preprocessing);

  const nucCh = channels.find((c) => c.role === 'nucleus') ?? null;
  const memCh = channels.find((c) => c.role === 'membrane') ?? null;
  const adcCh = channels.find((c) => c.role === 'adc') ?? null;
  const orgChannels = channels.filter((c) => c.role === 'organelle');
  const primaryOrgCh = orgChannels[0] ?? null;

  // 1. Nuclear & Whole-Cell Segmentation
  onProgress?.(25, 'Segmenting nuclei & whole cells');
  const rawNucleusLabels =
    options.overrideNucleusLabels && options.overrideNucleusLabels.length === width * height
      ? new Int32Array(options.overrideNucleusLabels)
      : nucCh
        ? segmentNucleiClassical(preproc.segmentationPlanes[nucCh.id], width, height, pixelSizeUm, nuclearParams)
        : new Int32Array(width * height);

  const cellLabels =
    options.overrideCellLabels && options.overrideCellLabels.length === width * height
      ? new Int32Array(options.overrideCellLabels)
      : segmentCellsClassical(
          rawNucleusLabels,
          memCh ? preproc.segmentationPlanes[memCh.id] : null,
          adcCh ? preproc.segmentationPlanes[adcCh.id] : null,
          width,
          height,
          pixelSizeUm,
          cellParams
        );

  const alignedNucleusLabels = alignNucleiToCells(rawNucleusLabels, cellLabels);

  const nuclei = nucCh
    ? extractObjectsFromLabels(
        alignedNucleusLabels,
        preproc.quantitativePlanes[nucCh.id],
        width,
        height,
        'nucleus',
        nucCh.id,
        pixelSizeUm,
        nucCh.compartmentLabel
      )
    : [];

  const cells = extractObjectsFromLabels(
    cellLabels,
    adcCh ? preproc.quantitativePlanes[adcCh.id] : new Float32Array(width * height),
    width,
    height,
    'cell',
    memCh?.id ?? adcCh?.id ?? 'cell',
    pixelSizeUm,
    'Whole Cell'
  );

  // 2. Independent ADC Puncta & Organelle Detection
  onProgress?.(45, 'Detecting ADC puncta & organelle structures independently');
  let adcPunctaLabels: Int32Array;
  let adcPuncta: DetectedObject[];
  if (options.overrideAdcPunctaLabels && options.overrideAdcPunctaLabels.length === width * height) {
    adcPunctaLabels = new Int32Array(options.overrideAdcPunctaLabels);
    adcPuncta = adcCh
      ? extractObjectsFromLabels(
          adcPunctaLabels,
          preproc.quantitativePlanes[adcCh.id],
          width,
          height,
          'adc_punctum',
          adcCh.id,
          pixelSizeUm,
          'ADC Punctum',
          cellLabels
        )
      : [];
  } else if (adcCh) {
    const det = detectPuncta2D(
      preproc.quantitativePlanes[adcCh.id],
      width,
      height,
      adcCh.id,
      'adc_punctum',
      pixelSizeUm,
      adcPunctaParams,
      {
        compartmentLabel: 'ADC Punctum',
        parentCellLabels: cellLabels,
        aiProbabilityMap: options.aiAdcProbMap ?? null,
      }
    );
    adcPunctaLabels = det.labels;
    adcPuncta = det.objects;
  } else {
    adcPunctaLabels = new Int32Array(width * height);
    adcPuncta = [];
  }

  const organelleLabels: Record<string, Int32Array> = {};
  const organellesByChannel: Record<string, DetectedObject[]> = {};
  for (const orgCh of orgChannels) {
    const override = options.overrideOrganelleLabels?.[orgCh.id];
    if (override && override.length === width * height) {
      organelleLabels[orgCh.id] = new Int32Array(override);
      organellesByChannel[orgCh.id] = extractObjectsFromLabels(
        organelleLabels[orgCh.id],
        preproc.quantitativePlanes[orgCh.id],
        width,
        height,
        'organelle',
        orgCh.id,
        pixelSizeUm,
        orgCh.compartmentLabel,
        cellLabels
      );
    } else {
      const det = detectPuncta2D(
        preproc.quantitativePlanes[orgCh.id],
        width,
        height,
        orgCh.id,
        'organelle',
        pixelSizeUm,
        organellePunctaParams,
        {
          compartmentLabel: orgCh.compartmentLabel,
          parentCellLabels: cellLabels,
          aiProbabilityMap: options.aiOrganelleProbMaps?.[orgCh.id] ?? null,
        }
      );
      organelleLabels[orgCh.id] = det.labels;
      organellesByChannel[orgCh.id] = det.objects;
    }
  }

  // 3. Per-cell Compartment Mask Generation
  onProgress?.(60, 'Generating calibrated compartment masks');
  const masks = generateCompartmentMasks(
    cellLabels,
    alignedNucleusLabels,
    adcPunctaLabels,
    organelleLabels,
    primaryOrgCh?.id ?? null,
    width,
    height,
    pixelSizeUm,
    compartmentParams
  );

  // Tag each ADC punctum with its spatial compartment
  for (const pt of adcPuncta) {
    const cx = Math.min(width - 1, Math.max(0, Math.round(pt.centroidX)));
    const cy = Math.min(height - 1, Math.max(0, Math.round(pt.centroidY)));
    const p = cy * width + cx;
    if (masks.membraneLabels[p] > 0) pt.compartment = 'membrane';
    else if (masks.nucleusLabels[p] > 0) pt.compartment = 'nuclear';
    else if (masks.intracellularLabels[p] > 0) pt.compartment = 'intracellular';
    else pt.compartment = 'unassigned';
  }

  // 4. Pixel-Based & Object-Based Colocalization for every Organelle Channel
  onProgress?.(75, 'Computing pixel & object colocalization across organelle markers');
  const pixelColocByOrganelle: Record<string, PixelColocalizationResult> = {};
  const objectColocByOrganelle: Record<string, ObjectColocalizationSummary> = {};

  if (adcCh) {
    const adcPlane = preproc.quantitativePlanes[adcCh.id];
    for (const orgCh of orgChannels) {
      const orgPlane = preproc.quantitativePlanes[orgCh.id];
      pixelColocByOrganelle[orgCh.id] = computePixelColocalization({
        planeA: adcPlane,
        planeB: orgPlane,
        channelAName: adcCh.name,
        channelBName: orgCh.compartmentLabel,
        width,
        height,
        pixelSizeUm,
        config: {
          ...pixelColocConfig,
          channelAId: adcCh.id,
          channelBId: orgCh.id,
        },
        masks,
        aiProbA: options.aiAdcProbMap ?? null,
        aiProbB: options.aiOrganelleProbMaps?.[orgCh.id] ?? null,
      });

      objectColocByOrganelle[orgCh.id] = computeObjectColocalization({
        adcPuncta,
        adcPunctaLabels,
        organelles: organellesByChannel[orgCh.id] ?? [],
        organelleLabels: organelleLabels[orgCh.id],
        organelleChannelId: orgCh.id,
        organelleLabel: orgCh.compartmentLabel,
        adcQuantPlane: adcPlane,
        width,
        height,
        pixelSizeUm,
        overlapThreshold,
        distanceThresholdUm,
      });
    }
  }

  // 5. Comprehensive Single-Cell Quantification & Enrichment
  onProgress?.(85, 'Quantifying single-cell compartments, ratios, and enrichment');
  const cellRows = quantifyCells({
    datasetId: dataset.id,
    well: dataset.metadata.well,
    field: dataset.metadata.field,
    channels,
    adcChannelId: adcCh?.id ?? null,
    primaryOrganelleChannelId: primaryOrgCh?.id ?? null,
    organelleChannelIds: orgChannels.map((c) => c.id),
    rawPlanes: preproc.rawPlanes,
    quantPlanes: preproc.quantitativePlanes,
    masks,
    cells,
    adcPuncta,
    organellesByChannel,
    objectColocByOrganelle,
    pixelSizeUm,
    compartmentParams,
    excludedCellIds: options.excludedCellIds,
  });

  // 6. Spatial Distribution & Seeded Null-Model Randomization
  onProgress?.(92, 'Running spatial distribution & randomization significance tests');
  const spatialAnalysis = computeSpatialAnalysis({
    masks,
    cells,
    nuclei,
    adcPuncta,
    organelles: primaryOrgCh ? organellesByChannel[primaryOrgCh.id] ?? [] : [],
    primaryOrganelleChannelId: primaryOrgCh?.id ?? null,
    adcQuantPlane: adcCh ? preproc.quantitativePlanes[adcCh.id] : new Float32Array(width * height),
    organelleQuantPlane: primaryOrgCh ? preproc.quantitativePlanes[primaryOrgCh.id] : null,
    pixelSizeUm,
    randomizationIterations,
    randomSeed: randomizationSeed,
  });

  const organelleLabelsByChannel: Record<string, string> = {};
  for (const oc of orgChannels) organelleLabelsByChannel[oc.id] = oc.compartmentLabel;

  const multiOrganelleMatrix = buildMultiOrganelleMatrix({
    organelleChannelIds: orgChannels.map((c) => c.id),
    organelleLabelsByChannel,
    pixelColocByOrganelle,
    objectColocByOrganelle,
    cellRows,
  });

  // 7. Automatic Scientific QC Checks
  const qcWarnings = runAutomaticQcChecks({
    dataset,
    rawPlanes: preproc.rawPlanes,
    estimatedBackgrounds: preproc.estimatedBackgrounds,
    cells,
    adcPuncta,
    organellesByChannel,
    cellRows,
    pixelColocByOrganelle,
  });

  const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  onProgress?.(100, 'Complete');

  return {
    timestamp: new Date().toISOString(),
    softwareVersion: '0.1.0',
    datasetId: dataset.id,
    representationMode: dataset.representationMode,
    masks,
    nuclei,
    cells,
    adcPuncta,
    organellesByChannel,
    cellRows,
    pixelColocByOrganelle,
    objectColocByOrganelle,
    spatialAnalysis,
    multiOrganelleMatrix,
    qcWarnings,
    elapsedMs,
  };
}
