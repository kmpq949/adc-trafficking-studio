import type { DetectedObject, PunctaDetectionParams, TypedPixelArray } from '../types';
import { computePercentile } from '../utils/math';
import {
  computeOtsuThreshold,
  connectedComponents2D,
  connectedComponents3D,
  differenceOfGaussians2D,
  euclideanDistanceTransform2D,
  gaussianBlur2D,
  laplacianOfGaussian2D,
  localMeanAndStd2D,
  seededWatershed2D,
  whiteTopHat2D,
} from '../segmentation/imageOps';
import { extractObjectsFromLabels, filterAndRelabelMask } from '../segmentation/classicalSegmentation';

export const DEFAULT_ADC_PUNCTA_PARAMS: PunctaDetectionParams = {
  method: 'log',
  expectedDiameterUm: 1.2,
  minDiameterUm: 0.45,
  maxDiameterUm: 3.5,
  sensitivity: 3.0,
  minSbr: 1.5,
  localContrastThreshold: 250,
  minIntensity: 400,
  minAreaPx: 4,
  maxAreaPx: 450,
  minSeparationUm: 0.85,
  aiProbabilityThreshold: 0.55,
  backgroundRadiusPx: 7,
  clusterAreaFactor: 2.8,
  watershedSplit: true,
};

export const DEFAULT_ORGANELLE_PUNCTA_PARAMS: PunctaDetectionParams = {
  method: 'log',
  expectedDiameterUm: 1.4,
  minDiameterUm: 0.5,
  maxDiameterUm: 4.5,
  sensitivity: 2.8,
  minSbr: 1.45,
  localContrastThreshold: 220,
  minIntensity: 350,
  minAreaPx: 5,
  maxAreaPx: 600,
  minSeparationUm: 0.95,
  aiProbabilityThreshold: 0.55,
  backgroundRadiusPx: 8,
  clusterAreaFactor: 2.8,
  watershedSplit: true,
};

export interface PunctaDetectionResult {
  labels: Int32Array;
  objects: DetectedObject[];
  responseMap: Float32Array;
  unresolvedClusterCount: number;
}

/**
 * Dedicated subcellular puncta & organelle spot detection engine (Section 11).
 * Supports multiscale LoG, DoG, White Top-Hat, Local Adaptive, and AI probability maps,
 * followed by SBR/contrast filtering, distance-transform watershed splitting, and
 * unresolved-cluster flagging when objects exceed optical resolution expectations.
 */
export function detectPuncta2D(
  quantPlane: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  channelId: string,
  kind: 'adc_punctum' | 'organelle',
  pixelSizeUm: number | null,
  params: PunctaDetectionParams,
  options?: {
    compartmentLabel?: string;
    parentCellLabels?: Int32Array;
    restrictToMask?: Int32Array | Uint8Array;
    aiProbabilityMap?: Float32Array | null;
  }
): PunctaDetectionResult {
  const n = width * height;
  const pxSize = pixelSizeUm ?? 0.325;

  // Convert expected physical diameter to Gaussian sigma: for a circular blob of diameter d, optimal LoG sigma ≈ d / (2 * sqrt(2))
  const expectedDiamPx = Math.max(1.5, params.expectedDiameterUm / pxSize);
  const minDiamPx = Math.max(1.0, params.minDiameterUm / pxSize);
  const maxDiamPx = Math.max(minDiamPx + 1, params.maxDiameterUm / pxSize);
  const sigmaMin = Math.max(0.7, minDiamPx / (2 * Math.SQRT2));
  const sigmaMid = Math.max(0.9, expectedDiamPx / (2 * Math.SQRT2));
  const sigmaMax = Math.max(sigmaMid + 0.3, maxDiamPx / (2 * Math.SQRT2));

  // Local background estimation for SBR & local contrast verification
  const { mean: localBgMean, std: localBgStd } = localMeanAndStd2D(
    quantPlane,
    width,
    height,
    Math.max(4, params.backgroundRadiusPx)
  );

  let responseMap: Float32Array = new Float32Array(n);
  const binary = new Uint8Array(n);

  if (params.method === 'ai_probability' && options?.aiProbabilityMap) {
    responseMap = new Float32Array(options.aiProbabilityMap);
    for (let i = 0; i < n; i++) {
      if (options.restrictToMask && options.restrictToMask[i] === 0) continue;
      if (responseMap[i] >= params.aiProbabilityThreshold && quantPlane[i] >= params.minIntensity) {
        binary[i] = 1;
      }
    }
  } else {
    if (params.method === 'log') {
      // Multiscale LoG max-response across 3 scales
      const r1 = laplacianOfGaussian2D(quantPlane, width, height, sigmaMin);
      const r2 = laplacianOfGaussian2D(quantPlane, width, height, sigmaMid);
      const r3 = laplacianOfGaussian2D(quantPlane, width, height, Math.min(sigmaMax, sigmaMid * 1.6));
      for (let i = 0; i < n; i++) {
        responseMap[i] = Math.max(0, r1[i], r2[i], r3[i]);
      }
    } else if (params.method === 'dog') {
      const dog = differenceOfGaussians2D(quantPlane, width, height, sigmaMid * 0.75, sigmaMid * 1.9);
      for (let i = 0; i < n; i++) responseMap[i] = Math.max(0, dog[i]);
    } else if (params.method === 'tophat') {
      const radius = Math.max(2, Math.round(expectedDiamPx * 0.9));
      responseMap = whiteTopHat2D(quantPlane, width, height, radius);
    } else {
      // Adaptive local contrast response
      const smooth = gaussianBlur2D(quantPlane, width, height, Math.max(0.8, sigmaMid * 0.6));
      for (let i = 0; i < n; i++) responseMap[i] = Math.max(0, smooth[i] - localBgMean[i]);
    }

    // Robust threshold combining positive-response MAD and Otsu response floor
    // (Prevents zero-inflated dark background from collapsing MAD to ~0)
    const sample: number[] = [];
    const posMask = new Uint8Array(n);
    const step = Math.max(1, Math.floor(n / 20000));
    for (let i = 0; i < n; i++) {
      if (options?.restrictToMask && options.restrictToMask[i] === 0) continue;
      if (responseMap[i] > 1e-3) {
        posMask[i] = 1;
        if (i % step === 0) sample.push(responseMap[i]);
      }
    }
    sample.sort((a, b) => a - b);
    const medResp = sample.length > 0 ? computePercentile(sample, 50) : 0;
    const absDevs = sample.map((v) => Math.abs(v - medResp)).sort((a, b) => a - b);
    const mad = absDevs.length > 0 ? computePercentile(absDevs, 50) : 0;
    const robustSigma = Math.max(1e-3, 1.4826 * mad);
    const otsuResp = computeOtsuThreshold(responseMap, posMask);
    const madThresh = medResp + params.sensitivity * robustSigma;
    const otsuScaled = otsuResp * Math.max(0.2, Math.min(1.5, 0.25 + 0.15 * params.sensitivity));
    const respThreshold = Math.max(madThresh, otsuScaled);

    for (let i = 0; i < n; i++) {
      if (options?.restrictToMask && options.restrictToMask[i] === 0) continue;
      const val = quantPlane[i];
      const bg = Math.max(1, localBgMean[i]);
      const contrast = val - localBgMean[i];
      const sbr = val / bg;
      if (
        responseMap[i] > respThreshold &&
        val >= params.minIntensity &&
        contrast >= Math.max(params.localContrastThreshold, 0.5 * localBgStd[i]) &&
        sbr >= params.minSbr * 0.7 // strict peak SBR checked per-object below
      ) {
        binary[i] = 1;
      }
    }
  }

  let labels: Int32Array;
  if (params.watershedSplit) {
    // Separate touching puncta via local peak seeds inside responseMap/EDT
    const edt = euclideanDistanceTransform2D(binary, width, height);
    const minSepPx = Math.max(2, params.minSeparationUm / pxSize);
    const r = Math.max(1, Math.round(minSepPx * 0.6));

    const peaks: Array<{ idx: number; x: number; y: number; score: number }> = [];
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const idx = row + x;
        if (binary[idx] === 0) continue;
        const score = responseMap[idx] * (0.5 + edt[idx]);
        let isMax = true;
        for (let dy = -r; dy <= r && isMax; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= height) continue;
          const rOff = yy * width;
          for (let dx = -r; dx <= r; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= width) continue;
            if (binary[rOff + xx] === 0) continue;
            const other = responseMap[rOff + xx] * (0.5 + edt[rOff + xx]);
            if (other > score) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) peaks.push({ idx, x, y, score });
      }
    }

    peaks.sort((a, b) => b.score - a.score);
    const kept: Array<{ idx: number; x: number; y: number }> = [];
    const minSep2 = minSepPx * minSepPx;
    for (const pk of peaks) {
      let close = false;
      for (const k of kept) {
        if ((pk.x - k.x) ** 2 + (pk.y - k.y) ** 2 < minSep2) {
          close = true;
          break;
        }
      }
      if (!close) kept.push(pk);
    }

    if (kept.length > 0) {
      const seeds = new Int32Array(n);
      for (let i = 0; i < kept.length; i++) seeds[kept[i].idx] = i + 1;
      const negResp = new Float32Array(n);
      for (let i = 0; i < n; i++) negResp[i] = -(responseMap[i] + 0.01 * quantPlane[i]);
      labels = seededWatershed2D(negResp, seeds, binary, width, height);
    } else {
      labels = connectedComponents2D(binary, width, height, 8).labels;
    }
  } else {
    labels = connectedComponents2D(binary, width, height, 8).labels;
  }

  // Area filter
  const minArea = Math.max(params.minAreaPx, Math.round(Math.PI * (minDiamPx / 2) ** 2 * 0.5));
  const maxArea = Math.max(params.maxAreaPx, Math.round(Math.PI * (maxDiamPx / 2) ** 2 * 4.0));
  labels = filterAndRelabelMask(labels, minArea, maxArea).labels;

  // Extract objects & apply per-object peak SBR filter + unresolved cluster flagging
  const rawObjects = extractObjectsFromLabels(
    labels,
    quantPlane,
    width,
    height,
    kind,
    channelId,
    pixelSizeUm,
    options?.compartmentLabel,
    options?.parentCellLabels
  );

  const expectedAreaPx = Math.PI * (expectedDiamPx / 2) ** 2;
  const clusterAreaThreshold = expectedAreaPx * params.clusterAreaFactor;
  const keepIds = new Set<number>();
  const finalObjects: DetectedObject[] = [];

  for (const obj of rawObjects) {
    const cx = Math.min(width - 1, Math.max(0, Math.round(obj.centroidX)));
    const cy = Math.min(height - 1, Math.max(0, Math.round(obj.centroidY)));
    const bg = Math.max(1, localBgMean[cy * width + cx]);
    const sbr = obj.maxIntensity / bg;
    if (sbr < params.minSbr && params.method !== 'ai_probability') continue;

    obj.localBackground = bg;
    obj.sbr = sbr;
    // Flag unresolved clusters when object area exceeds expected single-spot area or is strongly elongated/irregular
    obj.isUnresolvedCluster =
      obj.areaPx > clusterAreaThreshold || (obj.areaPx > expectedAreaPx * 1.8 && obj.circularity < 0.55);

    keepIds.add(obj.id);
    finalObjects.push(obj);
  }

  // Compact labels for kept objects
  const idRemap = new Map<number, number>();
  finalObjects.forEach((obj, idx) => {
    idRemap.set(obj.id, idx + 1);
    obj.id = idx + 1;
  });

  const finalLabels = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const mapped = idRemap.get(labels[i]);
    if (mapped) finalLabels[i] = mapped;
  }

  const unresolvedClusterCount = finalObjects.filter((o) => o.isUnresolvedCluster).length;

  return {
    labels: finalLabels,
    objects: finalObjects,
    responseMap,
    unresolvedClusterCount,
  };
}

/** 3D Volumetric spot detection across a Z-stack using 2D LoG per slice + 3D connected components */
export function detectPuncta3D(
  zPlanes: TypedPixelArray[],
  width: number,
  height: number,
  pixelSizeUm: number | null,
  zSpacingUm: number | null,
  params: PunctaDetectionParams
): { labels3D: Int32Array; objectCount: number; voxelVolumesUm3: number[] } {
  const depth = zPlanes.length;
  const planeSize = width * height;
  const bin3D = new Uint8Array(planeSize * depth);
  const pxSize = pixelSizeUm ?? 0.325;
  const zStep = zSpacingUm ?? 0.5;
  const sigma = Math.max(0.9, params.expectedDiameterUm / pxSize / (2 * Math.SQRT2));

  for (let z = 0; z < depth; z++) {
    const resp = laplacianOfGaussian2D(zPlanes[z], width, height, sigma);
    const sample: number[] = [];
    for (let i = 0; i < planeSize; i += Math.max(1, Math.floor(planeSize / 4000))) {
      sample.push(resp[i]);
    }
    sample.sort((a, b) => a - b);
    const med = computePercentile(sample, 50);
    const mad = computePercentile(
      sample.map((v) => Math.abs(v - med)).sort((a, b) => a - b),
      50
    );
    const thresh = med + params.sensitivity * Math.max(1e-3, 1.4826 * mad);
    const offset = z * planeSize;
    for (let i = 0; i < planeSize; i++) {
      if (resp[i] > thresh && zPlanes[z][i] >= params.minIntensity) {
        bin3D[offset + i] = 1;
      }
    }
  }

  const cc = connectedComponents3D(bin3D, width, height, depth);
  const voxelCount = new Int32Array(cc.count + 1);
  for (let i = 0; i < cc.labels.length; i++) {
    if (cc.labels[i] > 0) voxelCount[cc.labels[i]]++;
  }

  const voxelVol = pxSize * pxSize * zStep;
  const volumes: number[] = [];
  for (let id = 1; id <= cc.count; id++) {
    if (voxelCount[id] >= params.minAreaPx) {
      volumes.push(voxelCount[id] * voxelVol);
    }
  }
  return { labels3D: cc.labels, objectCount: volumes.length, voxelVolumesUm3: volumes };
}
