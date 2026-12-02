import type { ChannelConfig, PixelClassifierClass, PixelClassifierConfig, TypedPixelArray } from '../types';
import {
  differenceOfGaussians2D,
  gaussianBlur2D,
  gradientMagnitude2D,
  hessianEigenvalues2D,
  laplacianOfGaussian2D,
  localMeanAndStd2D,
} from '../segmentation/imageOps';

export const DEFAULT_PIXEL_CLASSIFIER_CLASSES: PixelClassifierClass[] = [
  { id: 0, name: 'Background', color: '#475569' },
  { id: 1, name: 'ADC-positive puncta', color: '#22c55e' },
  { id: 2, name: 'Diffuse ADC signal', color: '#86efac' },
  { id: 3, name: 'Organelle-positive structures', color: '#ef4444' },
  { id: 4, name: 'Plasma membrane', color: '#06b6d4' },
  { id: 5, name: 'Cell body', color: '#a855f7' },
  { id: 6, name: 'Nucleus', color: '#3b82f6' },
  { id: 7, name: 'Artifacts', color: '#f59e0b' },
];

export function createDefaultPixelClassifierConfig(
  targetRole: PixelClassifierConfig['targetRole'],
  channels: ChannelConfig[]
): PixelClassifierConfig {
  const { allowedIds, excludedIds } = resolveAllowedClassifierChannels(targetRole, channels, true);
  const fgClassId =
    targetRole === 'adc_puncta'
      ? 1
      : targetRole === 'organelle'
        ? 3
        : targetRole === 'cell_membrane'
          ? 4
          : 1;

  return {
    targetRole,
    inputChannelIds: allowedIds,
    enforceAntiCircularity: true,
    excludedChannelIds: excludedIds,
    nTrees: 24,
    maxDepth: 10,
    minSamplesLeaf: 4,
    balanceClasses: true,
    seed: 1337,
    classes: DEFAULT_PIXEL_CLASSIFIER_CLASSES.map((c) => ({ ...c })),
    selectedForegroundClassId: fgClassId,
    probabilityThreshold: 0.55,
  };
}

/**
 * Enforce anti-circularity channel selection (Section 9):
 * - When segmenting ADC puncta, exclude organelle channels by default.
 * - When segmenting organelles, exclude ADC channel by default.
 */
export function resolveAllowedClassifierChannels(
  targetRole: PixelClassifierConfig['targetRole'],
  channels: ChannelConfig[],
  enforceAntiCircularity: boolean
): { allowedIds: string[]; excludedIds: string[] } {
  const allowedIds: string[] = [];
  const excludedIds: string[] = [];

  for (const ch of channels) {
    if (enforceAntiCircularity) {
      if (targetRole === 'adc_puncta' && ch.role === 'organelle') {
        excludedIds.push(ch.id);
        continue;
      }
      if (targetRole === 'organelle' && ch.role === 'adc') {
        excludedIds.push(ch.id);
        continue;
      }
    }

    if (targetRole === 'adc_puncta' && (ch.role === 'adc' || ch.role === 'membrane')) {
      allowedIds.push(ch.id);
    } else if (targetRole === 'organelle' && ch.role === 'organelle') {
      allowedIds.push(ch.id);
    } else if (targetRole === 'cell_membrane' && (ch.role === 'nucleus' || ch.role === 'membrane')) {
      allowedIds.push(ch.id);
    } else if (targetRole === 'general') {
      allowedIds.push(ch.id);
    }
  }

  // Fallback if no channels matched the role filter
  if (allowedIds.length === 0 && channels.length > 0) {
    allowedIds.push(channels[0].id);
  }
  return { allowedIds, excludedIds };
}

export interface MultiscaleFeatureBank {
  width: number;
  height: number;
  numFeatures: number;
  featureNames: string[];
  /** Each Float32Array has length width * height */
  features: Float32Array[];
}

function normalizeRobust(arr: Float32Array | TypedPixelArray): Float32Array {
  const n = arr.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += arr[i];
  const m = sum / Math.max(1, n);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - m;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / Math.max(1, n)) || 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (arr[i] - m) / sd;
  }
  return out;
}

/**
 * Compute ilastik-inspired multiscale pixel feature bank for the selected input channels:
 * - Normalized intensity
 * - Gaussian smoothed (sigma = 1.0, 2.5)
 * - Gradient magnitude / edge strength (sigma = 1.0, 2.5)
 * - Difference of Gaussians (sigma 1.0 - 2.5)
 * - Laplacian of Gaussian (sigma = 1.5, 3.0)
 * - Hessian eigenvalues lambda1 & lambda2 (sigma = 1.5)
 * - Local texture standard deviation (radius = 3)
 */
export function extractMultiscaleFeatures(
  planesByChannelId: Record<string, Float32Array | TypedPixelArray>,
  channelNamesById: Record<string, string>,
  inputChannelIds: string[],
  width: number,
  height: number
): MultiscaleFeatureBank {
  const features: Float32Array[] = [];
  const featureNames: string[] = [];

  for (const chId of inputChannelIds) {
    const raw = planesByChannelId[chId];
    if (!raw) continue;
    const chTag = (channelNamesById[chId] ?? chId).replace(/\s+/g, '_');
    const norm = normalizeRobust(raw);

    features.push(norm);
    featureNames.push(`${chTag}:raw_norm`);

    const g1 = gaussianBlur2D(norm, width, height, 1.0);
    const g2 = gaussianBlur2D(norm, width, height, 2.5);
    features.push(g1, g2);
    featureNames.push(`${chTag}:gauss_s1`, `${chTag}:gauss_s2.5`);

    const grad1 = gradientMagnitude2D(norm, width, height, 1.0);
    const grad2 = gradientMagnitude2D(norm, width, height, 2.5);
    features.push(grad1, grad2);
    featureNames.push(`${chTag}:grad_s1`, `${chTag}:grad_s2.5`);

    const dog = differenceOfGaussians2D(norm, width, height, 1.0, 2.5);
    features.push(dog);
    featureNames.push(`${chTag}:dog_1_2.5`);

    const log1 = laplacianOfGaussian2D(norm, width, height, 1.5);
    const log2 = laplacianOfGaussian2D(norm, width, height, 3.0);
    features.push(log1, log2);
    featureNames.push(`${chTag}:log_s1.5`, `${chTag}:log_s3`);

    const hess = hessianEigenvalues2D(norm, width, height, 1.5);
    features.push(hess.lambda1, hess.lambda2);
    featureNames.push(`${chTag}:hess_l1_s1.5`, `${chTag}:hess_l2_s1.5`);

    const { std: localStd } = localMeanAndStd2D(norm, width, height, 3);
    features.push(localStd);
    featureNames.push(`${chTag}:local_std_r3`);
  }

  return {
    width,
    height,
    numFeatures: features.length,
    featureNames,
    features,
  };
}
