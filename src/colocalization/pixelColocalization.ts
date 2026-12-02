import type {
  CompartmentMasks,
  PixelColocalizationConfig,
  PixelColocalizationResult,
  TypedPixelArray,
} from '../types';
import { computeMidRanks, computePercentile, safeRatio } from '../utils/math';
import { computeOtsuThreshold } from '../segmentation/imageOps';

/** Exact Pearson correlation coefficient over index list; returns null when either variable is constant */
export function computePearsonOverIndices(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  indices: Int32Array
): { r: number | null; warning?: string } {
  const n = indices.length;
  if (n < 2) return { r: null, warning: 'Fewer than 2 pixels in ROI' };
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    sumA += a[p];
    sumB += b[p];
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    const da = a[p] - meanA;
    const db = b[p] - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  if (varA <= 1e-18 || varB <= 1e-18) {
    return {
      r: null,
      warning: 'Pearson correlation is undefined for constant-intensity channel(s) within ROI',
    };
  }
  const r = cov / Math.sqrt(varA * varB);
  return { r: Math.max(-1, Math.min(1, r)) };
}

/**
 * Costes (2004) automatic threshold estimation via orthogonal / total least squares regression
 * (I_B = a * I_A + b, a > 0), stepping thresholds downward until Pearson r <= 0 for pixels
 * below threshold (A < T_A OR B < T_B).
 */
export function computeCostesThresholds(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  indices: Int32Array
): { thresholdA: number; thresholdB: number; slope: number; intercept: number } {
  const n = indices.length;
  if (n < 4) return { thresholdA: 0, thresholdB: 0, slope: 1, intercept: 0 };

  let sumA = 0;
  let sumB = 0;
  let maxA = -Infinity;
  let minA = Infinity;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    const va = a[p];
    const vb = b[p];
    sumA += va;
    sumB += vb;
    if (va > maxA) maxA = va;
    if (va < minA) minA = va;
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    const da = a[p] - meanA;
    const db = b[p] - meanB;
    sxx += da * da;
    syy += db * db;
    sxy += da * db;
  }

  // Orthogonal / Deming regression slope (variance ratio = 1)
  let slope = 1;
  if (Math.abs(sxy) > 1e-12) {
    slope = (syy - sxx + Math.sqrt((syy - sxx) ** 2 + 4 * sxy * sxy)) / (2 * sxy);
  }
  if (!Number.isFinite(slope) || slope <= 0) {
    slope = syy > 0 && sxx > 0 ? Math.sqrt(syy / sxx) : 1;
  }
  const intercept = meanB - slope * meanA;

  // Binary/linear descent over 64 quantile steps from maxA down to minA
  const steps = 64;
  let bestTA = minA;
  let bestTB = Math.max(0, slope * minA + intercept);

  for (let s = 1; s <= steps; s++) {
    const tA = maxA - ((maxA - minA) * s) / steps;
    const tB = slope * tA + intercept;

    // Pearson on below-threshold population (A < tA || B < tB)
    let cnt = 0;
    let sA = 0;
    let sB = 0;
    for (let i = 0; i < n; i++) {
      const p = indices[i];
      if (a[p] < tA || b[p] < tB) {
        sA += a[p];
        sB += b[p];
        cnt++;
      }
    }
    if (cnt < 3) continue;
    const mA = sA / cnt;
    const mB = sB / cnt;
    let cAB = 0;
    let vA = 0;
    let vB = 0;
    for (let i = 0; i < n; i++) {
      const p = indices[i];
      if (a[p] < tA || b[p] < tB) {
        const da = a[p] - mA;
        const db = b[p] - mB;
        cAB += da * db;
        vA += da * da;
        vB += db * db;
      }
    }
    const rBelow = vA > 1e-15 && vB > 1e-15 ? cAB / Math.sqrt(vA * vB) : 0;
    bestTA = Math.max(0, tA);
    bestTB = Math.max(0, tB);
    if (rBelow <= 0) {
      break;
    }
  }

  return { thresholdA: bestTA, thresholdB: bestTB, slope, intercept };
}

/** Build flat pixel index list for the chosen analysis ROI */
export function selectRoiIndices(
  roiType: PixelColocalizationConfig['roiType'],
  width: number,
  height: number,
  masks?: CompartmentMasks,
  organelleChannelId?: string,
  userRoi?: { x: number; y: number; width: number; height: number }
): Int32Array {
  const n = width * height;
  const list: number[] = [];

  if (roiType === 'whole_image' || !masks) {
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  if (roiType === 'user_roi' && userRoi) {
    const x0 = Math.max(0, Math.floor(userRoi.x));
    const y0 = Math.max(0, Math.floor(userRoi.y));
    const x1 = Math.min(width - 1, Math.floor(userRoi.x + userRoi.width));
    const y1 = Math.min(height - 1, Math.floor(userRoi.y + userRoi.height));
    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      for (let x = x0; x <= x1; x++) list.push(row + x);
    }
    return Int32Array.from(list);
  }

  let maskArr: Int32Array | undefined;
  if (roiType === 'whole_cell') maskArr = masks.cellLabels;
  else if (roiType === 'intracellular') maskArr = masks.intracellularLabels;
  else if (roiType === 'cytoplasm') maskArr = masks.cytoplasmLabels;
  else if (roiType === 'nucleus') maskArr = masks.nucleusLabels;
  else if (roiType === 'organelle' && organelleChannelId) maskArr = masks.organelleLabels[organelleChannelId];

  if (!maskArr) {
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  for (let i = 0; i < n; i++) {
    if (maskArr[i] > 0) list.push(i);
  }
  return Int32Array.from(list);
}

/**
 * Full Pixel-Based Colocalization Engine (Section 14).
 * Computes Pearson r, Spearman rho, Manders Overlap Coefficient (MOC), Thresholded Manders M1 & M2,
 * Li's ICQ, Jaccard, Dice, Overlap Coefficient, and cytofluorogram scatterplot sample.
 */
export function computePixelColocalization(options: {
  planeA: Float32Array | TypedPixelArray;
  planeB: Float32Array | TypedPixelArray;
  channelAName: string;
  channelBName: string;
  width: number;
  height: number;
  pixelSizeUm: number | null;
  config: PixelColocalizationConfig;
  masks?: CompartmentMasks;
  aiProbA?: Float32Array | null;
  aiProbB?: Float32Array | null;
  customIndices?: Int32Array;
}): PixelColocalizationResult {
  const {
    planeA,
    planeB,
    channelAName,
    channelBName,
    width,
    height,
    pixelSizeUm,
    config,
    masks,
    aiProbA,
    aiProbB,
    customIndices,
  } = options;

  const indices =
    customIndices ??
    selectRoiIndices(config.roiType, width, height, masks, config.channelBId, config.userRoi);
  const n = indices.length;

  // Determine thresholds T_A, T_B
  let thresholdA = 0;
  let thresholdB = 0;
  let costesSlope: number | undefined;
  let costesIntercept: number | undefined;
  let convention = '';

  const roiMask = new Uint8Array(width * height);
  for (let i = 0; i < n; i++) roiMask[indices[i]] = 1;

  if (config.thresholdMethod === 'manual') {
    thresholdA = config.manualThresholdA;
    thresholdB = config.manualThresholdB;
    convention = `Manual thresholds (A > ${thresholdA.toFixed(1)}, B > ${thresholdB.toFixed(1)})`;
  } else if (config.thresholdMethod === 'negative_control') {
    thresholdA = config.negativeControlThresholdA;
    thresholdB = config.negativeControlThresholdB;
    convention = `Negative-control thresholds (A > ${thresholdA.toFixed(1)}, B > ${thresholdB.toFixed(1)})`;
  } else if (config.thresholdMethod === 'costes') {
    const c = computeCostesThresholds(planeA, planeB, indices);
    thresholdA = c.thresholdA;
    thresholdB = c.thresholdB;
    costesSlope = c.slope;
    costesIntercept = c.intercept;
    convention = `Costes automatic regression (slope=${c.slope.toFixed(3)}, T_A=${thresholdA.toFixed(1)}, T_B=${thresholdB.toFixed(1)})`;
  } else if (config.thresholdMethod === 'background_sigma') {
    const valsA = Array.from(indices, (p) => planeA[p]).sort((u, v) => u - v);
    const valsB = Array.from(indices, (p) => planeB[p]).sort((u, v) => u - v);
    const medA = computePercentile(valsA, 50);
    const medB = computePercentile(valsB, 50);
    const madA = computePercentile(valsA.map((v) => Math.abs(v - medA)).sort((u, v) => u - v), 50) * 1.4826;
    const madB = computePercentile(valsB.map((v) => Math.abs(v - medB)).sort((u, v) => u - v), 50) * 1.4826;
    thresholdA = medA + config.backgroundSigmaK * madA;
    thresholdB = medB + config.backgroundSigmaK * madB;
    convention = `Background median + ${config.backgroundSigmaK}σ_MAD (T_A=${thresholdA.toFixed(1)}, T_B=${thresholdB.toFixed(1)})`;
  } else if (config.thresholdMethod === 'ai_probability' && aiProbA && aiProbB) {
    thresholdA = config.aiProbabilityThresholdA;
    thresholdB = config.aiProbabilityThresholdB;
    convention = `AI probability threshold (P_A >= ${thresholdA.toFixed(2)}, P_B >= ${thresholdB.toFixed(2)})`;
  } else {
    // Otsu or adaptive fallback
    thresholdA = computeOtsuThreshold(planeA, roiMask);
    thresholdB = computeOtsuThreshold(planeB, roiMask);
    convention = `${config.thresholdMethod === 'adaptive' ? 'ROI Adaptive/Otsu' : 'Otsu'} threshold (T_A=${thresholdA.toFixed(1)}, T_B=${thresholdB.toFixed(1)})`;
  }

  // Pearson correlation
  const { r: pearsonR, warning: pearsonWarning } = computePearsonOverIndices(planeA, planeB, indices);

  // Spearman rank correlation (exact mid-ranks; subsample cleanly only if ROI > 100k pixels)
  let spearmanRho: number | null = null;
  if (n >= 2) {
    const step = n > 100000 ? Math.ceil(n / 100000) : 1;
    const subA: number[] = [];
    const subB: number[] = [];
    for (let i = 0; i < n; i += step) {
      subA.push(planeA[indices[i]]);
      subB.push(planeB[indices[i]]);
    }
    const rA = computeMidRanks(subA);
    const rB = computeMidRanks(subB);
    const subIdx = new Int32Array(rA.length);
    for (let i = 0; i < rA.length; i++) subIdx[i] = i;
    spearmanRho = computePearsonOverIndices(rA, rB, subIdx).r;
  }

  // Manders Overlap Coefficient (unthresholded MOC), Thresholded Manders M1/M2, Li's ICQ, Binary overlap
  let sumA = 0;
  let sumB = 0;
  let sumAB = 0;
  let sumA2 = 0;
  let sumB2 = 0;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    const va = planeA[p];
    const vb = planeB[p];
    sumA += va;
    sumB += vb;
    sumAB += va * vb;
    sumA2 += va * va;
    sumB2 += vb * vb;
  }
  const meanA = n > 0 ? sumA / n : 0;
  const meanB = n > 0 ? sumB / n : 0;
  const mandersOverlapCoeff = sumA2 > 1e-18 && sumB2 > 1e-18 ? sumAB / Math.sqrt(sumA2 * sumB2) : null;

  let liPosCount = 0;
  let m1Num = 0;
  let m1Den = 0;
  let m2Num = 0;
  let m2Den = 0;
  let posA = 0;
  let posB = 0;
  let interPx = 0;
  let unionPx = 0;

  const useAi = config.thresholdMethod === 'ai_probability' && aiProbA && aiProbB;
  for (let i = 0; i < n; i++) {
    const p = indices[i];
    const va = planeA[p];
    const vb = planeB[p];

    if ((va - meanA) * (vb - meanB) > 0) liPosCount++;

    const isA = useAi ? aiProbA[p] >= thresholdA : va > thresholdA;
    const isB = useAi ? aiProbB[p] >= thresholdB : vb > thresholdB;

    if (isA) {
      posA++;
      m1Den += va;
      if (isB) m1Num += va;
    }
    if (isB) {
      posB++;
      m2Den += vb;
      if (isA) m2Num += vb;
    }
    if (isA && isB) interPx++;
    if (isA || isB) unionPx++;
  }

  const liIcq = n > 0 ? liPosCount / n - 0.5 : null;
  const mandersM1 = safeRatio(m1Num, m1Den, 0, 'Thresholded Manders M1');
  const mandersM2 = safeRatio(m2Num, m2Den, 0, 'Thresholded Manders M2');
  const jaccardIndex = unionPx > 0 ? interPx / unionPx : null;
  const diceCoefficient = posA + posB > 0 ? (2 * interPx) / (posA + posB) : null;
  const minPos = Math.min(posA, posB);
  const overlapCoefficient = minPos > 0 ? interPx / minPos : null;

  // Cytofluorogram scatterplot sample (up to 3,000 points for smooth Plotly rendering)
  const scatterA: number[] = [];
  const scatterB: number[] = [];
  const scatterStep = Math.max(1, Math.floor(n / 3000));
  for (let i = 0; i < n; i += scatterStep) {
    const p = indices[i];
    scatterA.push(planeA[p]);
    scatterB.push(planeB[p]);
  }

  const pxAreaUm2 = pixelSizeUm ? pixelSizeUm * pixelSizeUm : null;

  return {
    channelAId: config.channelAId,
    channelBId: config.channelBId,
    channelAName,
    channelBName,
    roiType: config.roiType,
    thresholdMethod: config.thresholdMethod,
    thresholdA,
    thresholdB,
    roiPixelCount: n,
    eligibleAPixels: posA,
    eligibleBPixels: posB,
    pearsonR,
    pearsonWarning,
    spearmanRho,
    mandersOverlapCoeff,
    mandersM1,
    mandersM2,
    liIcq,
    jaccardIndex,
    diceCoefficient,
    overlapCoefficient,
    intersectionAreaPx: interPx,
    intersectionAreaUm2: pxAreaUm2 ? interPx * pxAreaUm2 : null,
    unionAreaPx: unionPx,
    pctAdcPixelsOverlappingOrganelle: safeRatio(interPx, posA, 0, '% ADC+ pixels overlapping organelle+'),
    pctOrganellePixelsOverlappingAdc: safeRatio(interPx, posB, 0, '% Organelle+ pixels overlapping ADC+'),
    thresholdConvention: `${convention}; M1 = Σ(A_i | A_i>T_A & B_i>T_B)/Σ(A_i | A_i>T_A); M2 = Σ(B_i | B_i>T_B & A_i>T_A)/Σ(B_i | B_i>T_B)`,
    costesSlope,
    costesIntercept,
    scatterSample: { a: scatterA, b: scatterB },
  };
}

/** True 3D Volumetric pixel colocalization across all Z-slices (avoids MIP projection-induced false colocalization!) */
export function computeVolumetricPixelColocalization3D(
  stackA: TypedPixelArray[],
  stackB: TypedPixelArray[],
  thresholdA: number,
  thresholdB: number
): {
  pearsonR: number | null;
  mandersM1: number | null;
  mandersM2: number | null;
  intersectionVoxels: number;
  unionVoxels: number;
  jaccard3D: number | null;
  dice3D: number | null;
} {
  const depth = Math.min(stackA.length, stackB.length);
  if (depth === 0) {
    return { pearsonR: null, mandersM1: null, mandersM2: null, intersectionVoxels: 0, unionVoxels: 0, jaccard3D: null, dice3D: null };
  }
  const planeSize = stackA[0].length;
  const total = depth * planeSize;

  let sumA = 0;
  let sumB = 0;
  for (let z = 0; z < depth; z++) {
    const a = stackA[z];
    const b = stackB[z];
    for (let i = 0; i < planeSize; i++) {
      sumA += a[i];
      sumB += b[i];
    }
  }
  const meanA = sumA / total;
  const meanB = sumB / total;

  let cov = 0;
  let varA = 0;
  let varB = 0;
  let m1Num = 0;
  let m1Den = 0;
  let m2Num = 0;
  let m2Den = 0;
  let posA = 0;
  let posB = 0;
  let inter = 0;
  let uni = 0;

  for (let z = 0; z < depth; z++) {
    const a = stackA[z];
    const b = stackB[z];
    for (let i = 0; i < planeSize; i++) {
      const va = a[i];
      const vb = b[i];
      const da = va - meanA;
      const db = vb - meanB;
      cov += da * db;
      varA += da * da;
      varB += db * db;

      const isA = va > thresholdA;
      const isB = vb > thresholdB;
      if (isA) {
        posA++;
        m1Den += va;
        if (isB) m1Num += va;
      }
      if (isB) {
        posB++;
        m2Den += vb;
        if (isA) m2Num += vb;
      }
      if (isA && isB) inter++;
      if (isA || isB) uni++;
    }
  }

  return {
    pearsonR: varA > 1e-18 && varB > 1e-18 ? cov / Math.sqrt(varA * varB) : null,
    mandersM1: m1Den > 0 ? m1Num / m1Den : null,
    mandersM2: m2Den > 0 ? m2Num / m2Den : null,
    intersectionVoxels: inter,
    unionVoxels: uni,
    jaccard3D: uni > 0 ? inter / uni : null,
    dice3D: posA + posB > 0 ? (2 * inter) / (posA + posB) : null,
  };
}
