import type { MicroscopyDataset, PreprocessingConfig, TypedPixelArray } from '../types';
import { getActiveChannelPlane } from '../importers/datasetImporter';
import { computePercentile } from '../utils/math';
import {
  differenceOfGaussians2D,
  gaussianBlur2D,
  laplacianOfGaussian2D,
  medianFilter2D,
  removeHotPixels2D,
  rollingBallBackground2D,
  shiftImage2D,
  toFloat32,
} from './imageOps';

export const DEFAULT_PREPROCESSING_CONFIG: PreprocessingConfig = {
  quantitative: {
    darkCurrentOffset: 0,
    flatFieldEnabled: false,
    backgroundMethod: 'percentile',
    backgroundConstant: 0,
    backgroundPercentile: 10,
    rollingBallRadiusPx: 25,
    chromaticShifts: {},
    bleedThroughMatrix: {},
  },
  segmentation: {
    gaussianSigma: 1.0,
    medianRadius: 0,
    hotPixelRemoval: false,
    hotPixelThresholdSigma: 5.0,
    dogSigmaLow: 1.2,
    dogSigmaHigh: 3.5,
    useDog: false,
    useLog: false,
    logSigma: 1.8,
    rollingBallRadiusPx: 0,
  },
};

export interface PreprocessedChannelSet {
  rawPlanes: Record<string, TypedPixelArray>;
  quantitativePlanes: Record<string, Float32Array>;
  segmentationPlanes: Record<string, Float32Array>;
  estimatedBackgrounds: Record<string, number>;
}

/**
 * Dual-track preprocessing pipeline:
 * - Track 1 (Quantitative): Dark-current, optional flat-field, chromatic registration,
 *   spectral bleed-through linear unmixing, and explicit background correction.
 *   Never applies AI restoration or destructive smoothing.
 * - Track 2 (Segmentation): Optional smoothing, median, hot-pixel removal, rolling-ball,
 *   DoG or LoG enhancement solely for mask & spot boundary localization.
 */
export function runDualTrackPreprocessing(
  dataset: MicroscopyDataset,
  config: PreprocessingConfig
): PreprocessedChannelSet {
  const { width, height, channels } = dataset;
  const n = width * height;
  const rawPlanes: Record<string, TypedPixelArray> = {};
  const quantitativePlanes: Record<string, Float32Array> = {};
  const segmentationPlanes: Record<string, Float32Array> = {};
  const estimatedBackgrounds: Record<string, number> = {};

  // Step 1: Extract raw active planes and apply dark-current + chromatic shift
  const shiftedPlanes: Record<string, Float32Array> = {};
  for (const ch of channels) {
    const raw = getActiveChannelPlane(dataset, ch.index);
    rawPlanes[ch.id] = raw;

    let quant = toFloat32(raw);
    const dark = config.quantitative.darkCurrentOffset + (ch.backgroundOffset || 0);
    if (dark !== 0) {
      for (let i = 0; i < n; i++) quant[i] = Math.max(0, quant[i] - dark);
    }

    if (config.quantitative.flatFieldEnabled) {
      // Smooth low-frequency illumination envelope normalized to median 1.0
      const illum = gaussianBlur2D(quant, width, height, Math.max(12, Math.min(width, height) * 0.15));
      const sample: number[] = [];
      const step = Math.max(1, Math.floor(n / 10000));
      for (let i = 0; i < n; i += step) sample.push(illum[i]);
      sample.sort((a, b) => a - b);
      const medIllum = Math.max(1, computePercentile(sample, 50));
      for (let i = 0; i < n; i++) {
        const gain = Math.max(0.25, illum[i] / medIllum);
        quant[i] = quant[i] / gain;
      }
    }

    const shift = config.quantitative.chromaticShifts[ch.id];
    if (shift && (shift.dx !== 0 || shift.dy !== 0)) {
      quant = shiftImage2D(quant, width, height, shift.dx, shift.dy);
    }
    shiftedPlanes[ch.id] = quant;
  }

  // Step 2: Optional spectral bleed-through subtraction (using control-calibrated fractions)
  for (const ch of channels) {
    const quant = new Float32Array(shiftedPlanes[ch.id]);
    const bleedRow = config.quantitative.bleedThroughMatrix[ch.id];
    if (bleedRow) {
      for (const [srcId, frac] of Object.entries(bleedRow)) {
        if (srcId === ch.id || !shiftedPlanes[srcId] || !frac) continue;
        const srcArr = shiftedPlanes[srcId];
        for (let i = 0; i < n; i++) {
          quant[i] = Math.max(0, quant[i] - frac * srcArr[i]);
        }
      }
    }

    // Step 3: Quantitative background correction
    let bgVal = 0;
    if (config.quantitative.backgroundMethod === 'constant') {
      bgVal = config.quantitative.backgroundConstant;
      for (let i = 0; i < n; i++) quant[i] = Math.max(0, quant[i] - bgVal);
    } else if (config.quantitative.backgroundMethod === 'percentile') {
      const sample: number[] = [];
      const step = Math.max(1, Math.floor(n / 20000));
      for (let i = 0; i < n; i += step) sample.push(quant[i]);
      sample.sort((a, b) => a - b);
      bgVal = computePercentile(sample, config.quantitative.backgroundPercentile);
      for (let i = 0; i < n; i++) quant[i] = Math.max(0, quant[i] - bgVal);
    } else if (config.quantitative.backgroundMethod === 'rolling_ball') {
      const bgMap = rollingBallBackground2D(quant, width, height, config.quantitative.rollingBallRadiusPx);
      let sumBg = 0;
      for (let i = 0; i < n; i++) {
        sumBg += bgMap[i];
        quant[i] = Math.max(0, quant[i] - bgMap[i]);
      }
      bgVal = sumBg / n;
    }

    estimatedBackgrounds[ch.id] = bgVal;
    quantitativePlanes[ch.id] = quant;

    // Step 4: Independent Segmentation Track
    let seg: Float32Array = new Float32Array(quant);
    if (config.segmentation.hotPixelRemoval) {
      seg = removeHotPixels2D(seg, width, height, config.segmentation.hotPixelThresholdSigma);
    }
    if (config.segmentation.medianRadius > 0) {
      seg = medianFilter2D(seg, width, height, config.segmentation.medianRadius);
    }
    if (config.segmentation.rollingBallRadiusPx > 0) {
      const bg = rollingBallBackground2D(seg, width, height, config.segmentation.rollingBallRadiusPx);
      for (let i = 0; i < n; i++) seg[i] = Math.max(0, seg[i] - bg[i]);
    }
    if (config.segmentation.gaussianSigma > 0.1) {
      seg = gaussianBlur2D(seg, width, height, config.segmentation.gaussianSigma);
    }
    if (config.segmentation.useDog) {
      seg = differenceOfGaussians2D(
        seg,
        width,
        height,
        config.segmentation.dogSigmaLow,
        config.segmentation.dogSigmaHigh
      );
      for (let i = 0; i < n; i++) seg[i] = Math.max(0, seg[i]);
    } else if (config.segmentation.useLog) {
      seg = laplacianOfGaussian2D(seg, width, height, config.segmentation.logSigma);
      for (let i = 0; i < n; i++) seg[i] = Math.max(0, seg[i]);
    }

    segmentationPlanes[ch.id] = seg;
  }

  return { rawPlanes, quantitativePlanes, segmentationPlanes, estimatedBackgrounds };
}
