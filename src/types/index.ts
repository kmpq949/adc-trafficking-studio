export type TypedPixelArray = Uint8Array | Uint16Array | Float32Array;

export type ChannelRole = 'nucleus' | 'membrane' | 'adc' | 'organelle' | 'custom';

export type RepresentationMode = 'single_slice' | 'mip' | 'mean_ip' | 'full_3d';

export type SegmentationProviderId =
  | 'classical'
  | 'browser-pixel-classifier'
  | 'onnx'
  | 'local-cellpose'
  | 'local-ilastik'
  | 'imported-mask';

export type ThresholdMethod =
  | 'manual'
  | 'otsu'
  | 'adaptive'
  | 'negative_control'
  | 'background_sigma'
  | 'costes'
  | 'ai_probability';

export type ColocRoiType =
  | 'whole_image'
  | 'whole_cell'
  | 'intracellular'
  | 'cytoplasm'
  | 'nucleus'
  | 'user_roi'
  | 'organelle';

export type NavSectionId =
  | 'dashboard'
  | 'import'
  | 'viewer'
  | 'plate-map'
  | 'preprocessing'
  | 'cell-segmentation'
  | 'pixel-classifier'
  | 'puncta-detection'
  | 'compartments'
  | 'pixel-coloc'
  | 'object-coloc'
  | 'spatial'
  | 'quantification'
  | 'plate-results'
  | 'kinetics'
  | 'pharmacology'
  | 'figures'
  | 'export'
  | 'settings'
  | 'documentation';

export interface ChannelConfig {
  id: string;
  index: number;
  name: string;
  role: ChannelRole;
  compartmentLabel: string;
  markerPreset: string;
  color: string; // Hex LUT color for display only
  displayMin: number;
  displayMax: number;
  gamma: number; // Display only, never modifies raw data
  visible: boolean;
  backgroundOffset: number;
}

export interface AcquisitionMetadata {
  plate: string;
  well: string;
  field: number;
  timePointLabel?: string;
  timeMinutes?: number;
  pixelSizeUm: number | null;
  zSpacingUm: number | null;
  acquisitionDate?: string;
  objective?: string;
  exposureTimesMs?: Record<number, number>;
  bitDepth: 8 | 12 | 16 | 32;
  sourceFormat: string;
  isQuantitativelyQualified: boolean;
  qualificationWarning?: string;
  sha256: string;
}

export interface MicroscopyDataset {
  id: string;
  name: string;
  width: number;
  height: number;
  sizeZ: number;
  sizeT: number;
  sizeC: number;
  channels: ChannelConfig[];
  /** Key format: `${t}_${c}_${z}` */
  planes: Record<string, TypedPixelArray>;
  metadata: AcquisitionMetadata;
  representationMode: RepresentationMode;
  activeZ: number;
  activeT: number;
  groundTruthSummary?: Record<string, number | string>;
}

export interface QuantPreprocessingConfig {
  darkCurrentOffset: number;
  flatFieldEnabled: boolean;
  backgroundMethod: 'none' | 'constant' | 'percentile' | 'rolling_ball';
  backgroundConstant: number;
  backgroundPercentile: number;
  rollingBallRadiusPx: number;
  chromaticShifts: Record<string, { dx: number; dy: number }>;
  bleedThroughMatrix: Record<string, Record<string, number>>; // targetChannelId -> sourceChannelId -> fraction
}

export interface SegPreprocessingConfig {
  gaussianSigma: number;
  medianRadius: number;
  hotPixelRemoval: boolean;
  hotPixelThresholdSigma: number;
  dogSigmaLow: number;
  dogSigmaHigh: number;
  useDog: boolean;
  useLog: boolean;
  logSigma: number;
  rollingBallRadiusPx: number;
}

export interface PreprocessingConfig {
  quantitative: QuantPreprocessingConfig;
  segmentation: SegPreprocessingConfig;
}

export interface NuclearSegmentationParams {
  provider: SegmentationProviderId;
  thresholdMethod: 'otsu' | 'adaptive' | 'manual';
  manualThreshold: number;
  adaptiveBlockSize: number;
  adaptiveOffset: number;
  minAreaUm2: number;
  maxAreaUm2: number;
  openingRadiusPx: number;
  closingRadiusPx: number;
  watershedMinPeakDistPx: number;
  gaussianSigma: number;
  // Local Cellpose parameters (only used when provider === 'local-cellpose')
  cellposeModel: string;
  cellposeDiameter: number | null;
  cellposeFlowThreshold: number;
  cellposeCellprobThreshold: number;
  cellposeUseGpu: boolean;
}

export interface CellSegmentationParams {
  provider: SegmentationProviderId;
  method: 'membrane_watershed' | 'distance_voronoi' | 'otsu_seeded';
  membraneWeight: number;
  maxCellRadiusUm: number;
  minCellAreaUm2: number;
  maxCellAreaUm2: number;
  cytoplasmThresholdFactor: number;
  excludeBorderCells: boolean;
  cellposeModel: string;
  cellposeDiameter: number | null;
  cellposeFlowThreshold: number;
  cellposeCellprobThreshold: number;
  cellposeUseGpu: boolean;
}

export interface PunctaDetectionParams {
  method: 'log' | 'dog' | 'tophat' | 'adaptive' | 'ai_probability';
  expectedDiameterUm: number;
  minDiameterUm: number;
  maxDiameterUm: number;
  sensitivity: number; // z-score / sigma multiplier above local background
  minSbr: number;
  localContrastThreshold: number;
  minIntensity: number;
  minAreaPx: number;
  maxAreaPx: number;
  minSeparationUm: number;
  aiProbabilityThreshold: number;
  backgroundRadiusPx: number;
  clusterAreaFactor: number; // objects > factor * expected spot area flagged as unresolved clusters
  watershedSplit: boolean;
}

export interface CompartmentParams {
  innerMembraneBandUm: number;
  outerMembraneBandUm: number;
  cytoplasmicExclusionUm: number;
  excludeNucleusFromCytoplasm: boolean;
  minCellAreaUm2: number;
  ratioDetectionLimit: number;
}

export interface RatioValue {
  value: number | null;
  numerator: number;
  denominator: number;
  warning?: string;
}

export interface IntensityStats {
  count: number;
  areaUm2: number | null;
  volumeUm3: number | null;
  mean: number;
  median: number;
  integrated: number;
  min: number;
  max: number;
  std: number;
  p10: number;
  p25: number;
  p75: number;
  p90: number;
  positiveFraction: number;
}

export interface DetectedObject {
  id: number;
  cellId: number | null;
  kind: 'nucleus' | 'cell' | 'adc_punctum' | 'organelle';
  channelId: string;
  compartmentLabel?: string;
  centroidX: number;
  centroidY: number;
  centroidZ: number;
  areaPx: number;
  areaUm2: number | null;
  volumeUm3: number | null;
  perimeterPx: number;
  circularity: number;
  eccentricity: number;
  meanIntensity: number;
  medianIntensity: number;
  integratedIntensity: number;
  maxIntensity: number;
  localBackground: number;
  sbr: number;
  compartment?: 'membrane' | 'intracellular' | 'nuclear' | 'unassigned';
  isUnresolvedCluster: boolean;
  touchesBorder: boolean;
  bbox: { minX: number; minY: number; maxX: number; maxY: number };
}

export interface CompartmentMasks {
  width: number;
  height: number;
  cellLabels: Int32Array;
  nucleusLabels: Int32Array;
  /** Per-pixel cellId if pixel belongs to membrane band, else 0 */
  membraneLabels: Int32Array;
  /** Per-pixel cellId if pixel belongs to intracellular (cell \ membrane), else 0 */
  intracellularLabels: Int32Array;
  /** Per-pixel cellId if pixel belongs to cytoplasm (intracellular \ nucleus), else 0 */
  cytoplasmLabels: Int32Array;
  /** Per organelle channelId -> Int32Array label mask */
  organelleLabels: Record<string, Int32Array>;
  /** ADC puncta label mask */
  adcPunctaLabels: Int32Array;
  /** Binary overlap mask for primary organelle (1 where ADC puncta & organelle overlap) */
  adcOrganelleOverlapMask: Uint8Array;
}

export interface CellQuantificationRow {
  cellId: number;
  datasetId: string;
  well: string;
  field: number;
  touchesBorder: boolean;
  excludedByQc: boolean;
  exclusionReason?: string;
  cellAreaPx: number;
  cellAreaUm2: number | null;
  nucleusAreaPx: number;
  membraneAreaPx: number;
  intracellularAreaPx: number;
  cytoplasmAreaPx: number;
  // Raw & background-corrected ADC integrated intensities
  adcWholeCellRaw: number;
  adcWholeCellIntegrated: number;
  adcWholeCellMean: number;
  adcMembraneIntegrated: number;
  adcMembraneMean: number;
  adcIntracellularIntegrated: number;
  adcIntracellularMean: number;
  adcCytoplasmIntegrated: number;
  adcNuclearIntegrated: number;
  adcPunctateIntegrated: number;
  adcDiffuseIntegrated: number;
  // Primary organelle-associated ADC intensities (plus per-organelle map)
  adcOrganelleIntegrated: number;
  adcNonOrganelleIntracellularIntegrated: number;
  adcMeanInsideOrganelle: number | null;
  adcMeanOutsideOrganelle: number | null;
  // Core trafficking ratios (numerator & denominator preserved)
  apparentInternalizationFraction: RatioValue;
  organelleDeliveryFraction: RatioValue;
  traffickingEfficiency: RatioValue;
  membraneToTotalRatio: RatioValue;
  intracellularToMembraneRatio: RatioValue;
  cytoplasmToTotalRatio: RatioValue;
  nuclearToTotalRatio: RatioValue;
  organelleToCytoplasmRatio: RatioValue;
  organelleToMembraneRatio: RatioValue;
  organelleToNonOrganelleRatio: RatioValue;
  punctateToTotalRatio: RatioValue;
  diffuseToTotalRatio: RatioValue;
  // Object counts & organelle abundance
  adcPunctaCount: number;
  organelleCount: number;
  organelleAreaPx: number;
  organelleAreaFraction: RatioValue;
  intensityEnrichment: RatioValue;
  occupancyAdjustedEnrichment: RatioValue;
  // Per-organelle breakdown for multi-organelle panels
  perOrganelle: Record<
    string,
    {
      compartmentLabel: string;
      organelleIntegratedAdc: number;
      organelleDeliveryFraction: RatioValue;
      traffickingEfficiency: RatioValue;
      organelleAreaFraction: RatioValue;
      intensityEnrichment: RatioValue;
      occupancyAdjustedEnrichment: RatioValue;
      organelleCount: number;
      associatedAdcPunctaCount: number;
      adcPositiveOrganelleCount: number;
    }
  >;
  // Per-channel stats
  channelStats: Record<string, IntensityStats>;
}

export interface PixelColocalizationConfig {
  channelAId: string;
  channelBId: string;
  roiType: ColocRoiType;
  thresholdMethod: ThresholdMethod;
  manualThresholdA: number;
  manualThresholdB: number;
  backgroundSigmaK: number;
  negativeControlThresholdA: number;
  negativeControlThresholdB: number;
  aiProbabilityThresholdA: number;
  aiProbabilityThresholdB: number;
  userRoi?: { x: number; y: number; width: number; height: number };
}

export interface PixelColocalizationResult {
  channelAId: string;
  channelBId: string;
  channelAName: string;
  channelBName: string;
  roiType: ColocRoiType;
  thresholdMethod: ThresholdMethod;
  thresholdA: number;
  thresholdB: number;
  roiPixelCount: number;
  eligibleAPixels: number;
  eligibleBPixels: number;
  pearsonR: number | null;
  pearsonWarning?: string;
  spearmanRho: number | null;
  mandersOverlapCoeff: number | null;
  mandersM1: RatioValue;
  mandersM2: RatioValue;
  liIcq: number | null;
  jaccardIndex: number | null;
  diceCoefficient: number | null;
  overlapCoefficient: number | null;
  intersectionAreaPx: number;
  intersectionAreaUm2: number | null;
  unionAreaPx: number;
  pctAdcPixelsOverlappingOrganelle: RatioValue;
  pctOrganellePixelsOverlappingAdc: RatioValue;
  thresholdConvention: string;
  costesSlope?: number;
  costesIntercept?: number;
  scatterSample: { a: number[]; b: number[] };
}

export interface ObjectAssociationRecord {
  adcPunctumId: number;
  cellId: number | null;
  organelleChannelId: string;
  organelleLabel: string;
  associatedOrganelleIds: number[];
  primaryOrganelleId: number | null;
  centroidInOrganelle: boolean;
  intersectionAreaPx: number;
  adcOverlapFraction: number;
  organelleOverlapFraction: number;
  iou: number;
  dice: number;
  centroidToCentroidDistUm: number | null;
  centroidToSurfaceDistUm: number | null;
  minBoundaryDistUm: number | null;
  isAssociatedByCentroid: boolean;
  isAssociatedByOverlap: boolean;
  isAssociatedByDistance: boolean;
  isAssociatedOverall: boolean;
  explanation: string;
}

export interface ObjectColocalizationSummary {
  organelleChannelId: string;
  organelleLabel: string;
  overlapThreshold: number;
  distanceThresholdUm: number;
  totalAdcPuncta: number;
  totalOrganelles: number;
  associatedAdcPunctaCount: number;
  unassociatedAdcPunctaCount: number;
  adcPositiveOrganelleCount: number;
  adcNegativeOrganelleCount: number;
  pctAdcPunctaAssociated: RatioValue;
  pctOrganellesWithAdc: RatioValue;
  adcPunctaPerOrganelle: RatioValue;
  meanAdcIntensityPerOrganelle: number | null;
  meanAdcPunctumAreaUm2: number | null;
  meanOrganelleAreaUm2: number | null;
  meanNearestBoundaryDistUm: number | null;
  medianNearestBoundaryDistUm: number | null;
  associations: ObjectAssociationRecord[];
}

export interface SpatialRandomizationResult {
  model: 'cell_constrained_object_permutation' | 'costes_psf_block_shuffle';
  metricName: string;
  observed: number;
  nullMean: number;
  nullStd: number;
  zScore: number | null;
  empiricalPValue: number;
  iterations: number;
  seed: number;
  psfBlockSizePx?: number;
  nullDistribution: number[];
  nullModelDescription: string;
}

export interface SpatialAnalysisResult {
  punctaDistances: Array<{
    punctumId: number;
    cellId: number | null;
    distToMembraneUm: number | null;
    distToNucleusUm: number | null;
    distToNuclearCentroidUm: number | null;
    distToCellCentroidUm: number | null;
    distToNearestOrganelleUm: number | null;
    distToNearestAdcPunctumUm: number | null;
    normalizedRadialPos: number | null; // 0 = perinuclear, 1 = peripheral
  }>;
  perinuclearFraction: RatioValue;
  peripheralFraction: RatioValue;
  perinuclearEnrichment: RatioValue;
  peripheralEnrichment: RatioValue;
  meanDistToMembraneUm: number | null;
  meanDistToNucleusUm: number | null;
  meanNearestOrganelleDistUm: number | null;
  organelleClusteringIndex: number | null; // Clark-Evans R (<1 clustered, ~1 random, >1 dispersed)
  radialHistogramBins: { binCenter: number; adcCount: number; organelleCount: number }[];
  randomizationTests: SpatialRandomizationResult[];
}

export interface MultiOrganelleMatrix {
  organelleChannelIds: string[];
  organelleLabels: string[];
  rows: Array<{
    organelleChannelId: string;
    organelleLabel: string;
    pearsonR: number | null;
    mandersM1: number | null;
    mandersM2: number | null;
    objectAssociationPct: number | null;
    organelleDeliveryPct: number | null;
    traffickingEfficiencyPct: number | null;
    intensityEnrichment: number | null;
    occupancyEnrichment: number | null;
    meanBoundaryDistUm: number | null;
  }>;
}

export interface PixelClassifierClass {
  id: number;
  name: string;
  color: string;
}

export interface PixelScribbleStroke {
  id: string;
  imageId: string;
  classId: number;
  radiusPx: number;
  points: Array<{ x: number; y: number }>;
}

export interface PixelClassifierConfig {
  targetRole: 'adc_puncta' | 'organelle' | 'cell_membrane' | 'general';
  inputChannelIds: string[];
  enforceAntiCircularity: boolean;
  excludedChannelIds: string[];
  nTrees: number;
  maxDepth: number;
  minSamplesLeaf: number;
  balanceClasses: boolean;
  seed: number;
  classes: PixelClassifierClass[];
  selectedForegroundClassId: number;
  probabilityThreshold: number;
}

export interface TrainedRandomForestModel {
  version: string;
  createdAt: string;
  config: PixelClassifierConfig;
  featureNames: string[];
  numFeatures: number;
  classCounts: Record<number, number>;
  oobAccuracy: number | null;
  featureImportances: Record<string, number>;
  checksum: string;
  trees: SerializedDecisionTree[];
}

export interface SerializedDecisionTree {
  nodes: Array<{
    isLeaf: boolean;
    featureIndex?: number;
    threshold?: number;
    left?: number;
    right?: number;
    classProbs?: number[];
  }>;
}

export interface PlateWellMetadata {
  well: string; // e.g., A01
  row: number;
  col: number;
  cellLine: string;
  compound: string;
  adcId: string;
  concentration: number | null;
  concentrationUnit: 'pM' | 'nM' | 'uM' | 'ng/mL' | 'ug/mL';
  treatmentDurationMin: number | null;
  timePointLabel: string;
  biologicalReplicate: number;
  technicalReplicate: number;
  controlType:
    | 'sample'
    | 'unstained'
    | 'single_channel'
    | 'no_adc'
    | 'nonbinding_ab'
    | 'surface_ref'
    | 'internalization_ref'
    | 'organelle_pos_ref'
    | 'organelle_neg_ref'
    | 'empty';
}

export interface PlateMapConfig {
  plateId: string;
  format: 96 | 384;
  wells: Record<string, PlateWellMetadata>;
}

export interface WellSummaryRow {
  well: string;
  metadata: PlateWellMetadata;
  fieldCount: number;
  cellCount: number;
  qcExcludedCellCount: number;
  qcFailureRate: number;
  weightingMode: 'cell_weighted' | 'field_unweighted';
  totalAdcPuncta: number;
  totalOrganelles: number;
  meanWholeCellAdc: number | null;
  medianWholeCellAdc: number | null;
  sdWholeCellAdc: number | null;
  meanInternalizationFraction: number | null;
  medianInternalizationFraction: number | null;
  sdInternalizationFraction: number | null;
  p25InternalizationFraction: number | null;
  p75InternalizationFraction: number | null;
  meanOrganelleDeliveryFraction: number | null;
  meanTraffickingEfficiency: number | null;
  meanIntensityEnrichment: number | null;
  meanOccupancyEnrichment: number | null;
  meanPunctaPerCell: number | null;
  meanPearsonR: number | null;
  meanMandersM1: number | null;
  meanMandersM2: number | null;
  meanPctPunctaAssociated: number | null;
}

export interface KineticDataPoint {
  timeMin: number;
  value: number;
  replicate: number;
  compound: string;
  cellLine: string;
}

export interface KineticFitResult {
  experimentDesign: 'continuous_exposure' | 'pulse_chase';
  endpoint: string;
  groupLabel: string;
  modelType: 'exponential_association' | 'exponential_decay';
  converged: boolean;
  y0: number;
  yPlateau: number;
  rateConstantPerMin: number | null;
  apparentHalfTimeMin: number | null;
  tMaxObservedMin: number | null;
  maxObservedValue: number | null;
  traffickingAuc: number | null;
  apparentRetentionFraction: number | null;
  rSquared: number | null;
  rmse: number | null;
  curveX: number[];
  curveY: number[];
  residuals: Array<{ x: number; y: number; fitted: number; residual: number }>;
  warnings: string[];
}

export interface DoseResponsePoint {
  concentration: number;
  value: number;
  replicate: number;
  compound: string;
  cellLine: string;
}

export interface DoseResponseFitResult {
  endpoint: string;
  groupLabel: string;
  model: '3PL' | '4PL';
  direction: 'increasing' | 'decreasing';
  converged: boolean;
  bottom: number;
  top: number;
  emax: number;
  maxObservedEffect: number;
  relativeEc50: number | null;
  ec50Ci95: [number, number] | null;
  hillSlope: number;
  hillSlopeCi95: [number, number] | null;
  absoluteThreshold: number | null;
  absolutePotency: number | null;
  absolutePotencyExtrapolated: boolean;
  aucLogConc: number | null;
  rSquared: number | null;
  rmse: number | null;
  measuredMinConc: number;
  measuredMaxConc: number;
  curveX: number[];
  curveY: number[];
  residuals: Array<{ concentration: number; observed: number; fitted: number; residual: number }>;
  warnings: string[];
}

export interface QcWarning {
  id: string;
  severity: 'info' | 'warning' | 'error';
  category:
    | 'saturation'
    | 'low_signal'
    | 'high_background'
    | 'bleedthrough'
    | 'alignment'
    | 'low_count'
    | 'object_size'
    | 'segmentation'
    | 'unassigned_puncta'
    | 'border_cells'
    | 'excessive_occupancy'
    | 'missing_channel'
    | 'missing_calibration'
    | 'undefined_metric'
    | 'unresolved_clusters'
    | 'scientific_caveat';
  message: string;
  datasetId?: string;
  well?: string;
  affectedCount?: number;
  timestamp: string;
}

export interface LocalEngineStatus {
  connected: boolean;
  url: string;
  version?: string;
  device?: string;
  gpuAvailable?: boolean;
  cellposeAvailable: boolean;
  cellposeVersion?: string;
  ilastikAvailable: boolean;
  ilastikVersion?: string;
  packages?: Record<string, string | null>;
  error?: string;
}

export interface AnalysisResultsBundle {
  timestamp: string;
  softwareVersion: string;
  datasetId: string;
  representationMode: RepresentationMode;
  masks: CompartmentMasks;
  nuclei: DetectedObject[];
  cells: DetectedObject[];
  adcPuncta: DetectedObject[];
  organellesByChannel: Record<string, DetectedObject[]>;
  cellRows: CellQuantificationRow[];
  pixelColocByOrganelle: Record<string, PixelColocalizationResult>;
  objectColocByOrganelle: Record<string, ObjectColocalizationSummary>;
  spatialAnalysis: SpatialAnalysisResult;
  multiOrganelleMatrix: MultiOrganelleMatrix;
  qcWarnings: QcWarning[];
  elapsedMs: number;
}
