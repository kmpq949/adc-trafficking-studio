import type {
  CellSegmentationParams,
  DetectedObject,
  NuclearSegmentationParams,
  TypedPixelArray,
} from '../types';
import { computePercentile } from '../utils/math';
import {
  binaryClose2D,
  binaryOpen2D,
  computeOtsuThreshold,
  connectedComponents2D,
  distanceToForeground2D,
  euclideanDistanceTransform2D,
  fillBinaryHoles2D,
  gaussianBlur2D,
  localMeanAndStd2D,
  seededWatershed2D,
} from './imageOps';

export const DEFAULT_NUCLEAR_PARAMS: NuclearSegmentationParams = {
  provider: 'classical',
  thresholdMethod: 'otsu',
  manualThreshold: 1500,
  adaptiveBlockSize: 31,
  adaptiveOffset: 300,
  minAreaUm2: 12,
  maxAreaUm2: 650,
  openingRadiusPx: 1,
  closingRadiusPx: 2,
  watershedMinPeakDistPx: 7,
  gaussianSigma: 1.2,
  cellposeModel: 'nuclei',
  cellposeDiameter: 30,
  cellposeFlowThreshold: 0.4,
  cellposeCellprobThreshold: 0.0,
  cellposeUseGpu: true,
};

export const DEFAULT_CELL_PARAMS: CellSegmentationParams = {
  provider: 'classical',
  method: 'membrane_watershed',
  membraneWeight: 0.75,
  maxCellRadiusUm: 28,
  minCellAreaUm2: 40,
  maxCellAreaUm2: 3500,
  cytoplasmThresholdFactor: 0.55,
  excludeBorderCells: false,
  cellposeModel: 'cyto3',
  cellposeDiameter: 65,
  cellposeFlowThreshold: 0.4,
  cellposeCellprobThreshold: 0.0,
  cellposeUseGpu: true,
};

/** Find local maxima of distance map spaced by at least minDistPx */
function findDistancePeaks(
  edt: Float32Array,
  mask: Uint8Array,
  width: number,
  height: number,
  minDistPx: number
): Int32Array {
  const candidates: Array<{ idx: number; x: number; y: number; val: number }> = [];
  const r = Math.max(2, Math.round(minDistPx * 0.6));

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      if (mask[idx] === 0) continue;
      const v = edt[idx];
      if (v < 2.0) continue;
      let isMax = true;
      for (let dy = -r; dy <= r && isMax; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= height) continue;
        const rOff = yy * width;
        for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= width) continue;
          if (edt[rOff + xx] > v) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) candidates.push({ idx, x, y, val: v });
    }
  }

  candidates.sort((a, b) => b.val - a.val);
  const kept: Array<{ idx: number; x: number; y: number }> = [];
  const minD2 = minDistPx * minDistPx;
  for (const c of candidates) {
    let tooClose = false;
    for (const k of kept) {
      const dx = c.x - k.x;
      const dy = c.y - k.y;
      if (dx * dx + dy * dy < minD2) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose) kept.push(c);
  }

  const seeds = new Int32Array(width * height);
  for (let i = 0; i < kept.length; i++) {
    seeds[kept[i].idx] = i + 1;
  }
  return seeds;
}

/** Relabel mask consecutively 1..K filtering objects outside [minAreaPx, maxAreaPx] */
export function filterAndRelabelMask(
  labels: Int32Array,
  minAreaPx: number,
  maxAreaPx: number
): { labels: Int32Array; count: number } {
  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  const areas = new Int32Array(maxId + 1);
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i];
    if (id > 0) areas[id]++;
  }
  const remap = new Int32Array(maxId + 1);
  let nextId = 0;
  for (let id = 1; id <= maxId; id++) {
    if (areas[id] >= minAreaPx && areas[id] <= maxAreaPx) {
      remap[id] = ++nextId;
    }
  }
  const out = new Int32Array(labels.length);
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i];
    if (id > 0) out[i] = remap[id];
  }
  return { labels: out, count: nextId };
}

/** Classical nuclear segmentation: smooth -> threshold -> morphology -> hole fill -> EDT watershed */
export function segmentNucleiClassical(
  nuclearPlane: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  pixelSizeUm: number | null,
  params: NuclearSegmentationParams
): Int32Array {
  const n = width * height;
  const smoothed = gaussianBlur2D(nuclearPlane, width, height, params.gaussianSigma);
  const binary = new Uint8Array(n);

  if (params.thresholdMethod === 'manual') {
    for (let i = 0; i < n; i++) binary[i] = smoothed[i] > params.manualThreshold ? 1 : 0;
  } else if (params.thresholdMethod === 'adaptive') {
    const r = Math.max(3, Math.floor(params.adaptiveBlockSize / 2));
    const { mean: locMean } = localMeanAndStd2D(smoothed, width, height, r);
    const otsuFallback = computeOtsuThreshold(smoothed) * 0.4;
    for (let i = 0; i < n; i++) {
      binary[i] = smoothed[i] > Math.max(otsuFallback, locMean[i] + params.adaptiveOffset) ? 1 : 0;
    }
  } else {
    const t = computeOtsuThreshold(smoothed);
    for (let i = 0; i < n; i++) binary[i] = smoothed[i] > t ? 1 : 0;
  }

  let clean = fillBinaryHoles2D(binary, width, height);
  if (params.openingRadiusPx > 0) clean = binaryOpen2D(clean, width, height, params.openingRadiusPx);
  if (params.closingRadiusPx > 0) clean = binaryClose2D(clean, width, height, params.closingRadiusPx);
  clean = fillBinaryHoles2D(clean, width, height);

  const edt = euclideanDistanceTransform2D(clean, width, height);
  const smoothedEdt = gaussianBlur2D(edt, width, height, 1.0);
  const seeds = findDistancePeaks(smoothedEdt, clean, width, height, params.watershedMinPeakDistPx);

  let rawLabels: Int32Array;
  let hasSeeds = false;
  for (let i = 0; i < n; i++) {
    if (seeds[i] > 0) {
      hasSeeds = true;
      break;
    }
  }

  if (hasSeeds) {
    const negEdt = new Float32Array(n);
    for (let i = 0; i < n; i++) negEdt[i] = -smoothedEdt[i];
    rawLabels = seededWatershed2D(negEdt, seeds, clean, width, height);
  } else {
    rawLabels = connectedComponents2D(clean, width, height, 8).labels;
  }

  const pxAreaUm2 = pixelSizeUm ? pixelSizeUm * pixelSizeUm : 0.105625;
  const minPx = Math.max(10, Math.round(params.minAreaUm2 / pxAreaUm2));
  const maxPx = Math.max(minPx + 10, Math.round(params.maxAreaUm2 / pxAreaUm2));
  return filterAndRelabelMask(rawLabels, minPx, maxPx).labels;
}

/**
 * Membrane-guided nuclear-seeded whole-cell segmentation.
 * Uses nuclear masks as guaranteed seeds and floods outward across the cell interior
 * using membrane intensity ridges as watershed barriers so adjacent cells separate cleanly
 * along the plasma membrane.
 */
export function segmentCellsClassical(
  nucleusLabels: Int32Array,
  membranePlane: Float32Array | TypedPixelArray | null,
  adcPlane: Float32Array | TypedPixelArray | null,
  width: number,
  height: number,
  pixelSizeUm: number | null,
  params: CellSegmentationParams
): Int32Array {
  const n = width * height;
  const pxSize = pixelSizeUm ?? 0.325;
  const maxRadiusPx = params.maxCellRadiusUm / pxSize;

  // Distance from nearest nucleus constrains maximum expansion radius
  const distFromNuclei = distanceToForeground2D(nucleusLabels, width, height);

  // Build foreground cell mask from membrane stain (filled) + nuclear region
  const allowedMask = new Uint8Array(n);
  let elevation = new Float32Array(n);

  if (membranePlane && params.method !== 'distance_voronoi') {
    const smoothMem = gaussianBlur2D(membranePlane, width, height, 0.6);
    const otsuMem = computeOtsuThreshold(smoothMem);
    const lowThresh = otsuMem * Math.max(0.1, params.cytoplasmThresholdFactor);

    const memBin = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (nucleusLabels[i] > 0 || (smoothMem[i] > lowThresh && distFromNuclei[i] <= maxRadiusPx)) {
        memBin[i] = 1;
      }
    }

    // Close membrane ring gaps and fill cell interiors without outward dilation
    let filled = binaryClose2D(memBin, width, height, 1);
    filled = fillBinaryHoles2D(filled, width, height);

    // Ensure every nuclear pixel is inside the allowed cell region
    for (let i = 0; i < n; i++) {
      allowedMask[i] = (filled[i] === 1 && distFromNuclei[i] <= maxRadiusPx) || nucleusLabels[i] > 0 ? 1 : 0;
    }

    // Normalize membrane intensity & distance to form watershed barrier surface
    // High membrane signal = high elevation barrier, so watershed floods cytoplasm first and meets at membrane ridge
    let maxMem = 1;
    for (let i = 0; i < n; i++) {
      if (smoothMem[i] > maxMem) maxMem = smoothMem[i];
    }
    const wMem = Math.max(0, Math.min(1, params.membraneWeight));
    for (let i = 0; i < n; i++) {
      const normMem = smoothMem[i] / maxMem;
      const normDist = distFromNuclei[i] / Math.max(1, maxRadiusPx);
      elevation[i] = wMem * normMem + (1 - wMem) * normDist;
    }
  } else if (adcPlane && params.method === 'otsu_seeded') {
    const smoothAdc = gaussianBlur2D(adcPlane, width, height, 1.5);
    const t = computeOtsuThreshold(smoothAdc) * 0.4;
    for (let i = 0; i < n; i++) {
      allowedMask[i] = (smoothAdc[i] > t && distFromNuclei[i] <= maxRadiusPx) || nucleusLabels[i] > 0 ? 1 : 0;
      elevation[i] = distFromNuclei[i];
    }
  } else {
    // Pure Voronoi expansion around nuclei up to maxCellRadiusUm
    for (let i = 0; i < n; i++) {
      allowedMask[i] = distFromNuclei[i] <= maxRadiusPx ? 1 : 0;
      elevation[i] = distFromNuclei[i];
    }
  }

  let cellLabels = seededWatershed2D(elevation, nucleusLabels, allowedMask, width, height);

  // Filter by cell area & optionally border-touching cells
  const pxAreaUm2 = pxSize * pxSize;
  const minPx = Math.max(20, Math.round(params.minCellAreaUm2 / pxAreaUm2));
  const maxPx = Math.max(minPx + 20, Math.round(params.maxCellAreaUm2 / pxAreaUm2));

  if (params.excludeBorderCells) {
    const borderIds = new Set<number>();
    for (let x = 0; x < width; x++) {
      if (cellLabels[x] > 0) borderIds.add(cellLabels[x]);
      if (cellLabels[(height - 1) * width + x] > 0) borderIds.add(cellLabels[(height - 1) * width + x]);
    }
    for (let y = 0; y < height; y++) {
      if (cellLabels[y * width] > 0) borderIds.add(cellLabels[y * width]);
      if (cellLabels[y * width + width - 1] > 0) borderIds.add(cellLabels[y * width + width - 1]);
    }
    for (let i = 0; i < n; i++) {
      if (borderIds.has(cellLabels[i])) cellLabels[i] = 0;
    }
  }

  cellLabels = filterAndRelabelMask(cellLabels, minPx, maxPx).labels;
  return cellLabels;
}

/** Synchronize nuclear labels so every nucleus inside cell `k` shares cell ID `k` */
export function alignNucleiToCells(nucleusLabels: Int32Array, cellLabels: Int32Array): Int32Array {
  const out = new Int32Array(nucleusLabels.length);
  for (let i = 0; i < out.length; i++) {
    if (nucleusLabels[i] > 0 && cellLabels[i] > 0) {
      out[i] = cellLabels[i];
    }
  }
  return out;
}

/** Extract detailed morphology & intensity objects from any labeled 2D mask */
export function extractObjectsFromLabels(
  labels: Int32Array,
  intensityPlane: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  kind: DetectedObject['kind'],
  channelId: string,
  pixelSizeUm: number | null,
  compartmentLabel?: string,
  parentCellLabels?: Int32Array
): DetectedObject[] {
  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  if (maxId === 0) return [];

  const area = new Int32Array(maxId + 1);
  const perim = new Int32Array(maxId + 1);
  const sumX = new Float64Array(maxId + 1);
  const sumY = new Float64Array(maxId + 1);
  const sumInt = new Float64Array(maxId + 1);
  const maxInt = new Float64Array(maxId + 1).fill(-Infinity);
  const minX = new Int32Array(maxId + 1).fill(width);
  const maxX = new Int32Array(maxId + 1).fill(0);
  const minY = new Int32Array(maxId + 1).fill(height);
  const maxY = new Int32Array(maxId + 1).fill(0);
  const touchesBorder = new Uint8Array(maxId + 1);
  const intensitiesById: number[][] = Array.from({ length: maxId + 1 }, () => []);
  const pixelsById: Array<{ x: number; y: number }>[] = Array.from({ length: maxId + 1 }, () => []);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const id = labels[p];
      if (id <= 0) continue;
      area[id]++;
      sumX[id] += x;
      sumY[id] += y;
      const val = intensityPlane[p];
      sumInt[id] += val;
      if (val > maxInt[id]) maxInt[id] = val;
      intensitiesById[id].push(val);
      pixelsById[id].push({ x, y });
      if (x < minX[id]) minX[id] = x;
      if (x > maxX[id]) maxX[id] = x;
      if (y < minY[id]) minY[id] = y;
      if (y > maxY[id]) maxY[id] = y;
      if (x === 0 || x === width - 1 || y === 0 || y === height - 1) touchesBorder[id] = 1;

      // Boundary pixel count (4-neighbor)
      const isEdge =
        x === 0 ||
        x === width - 1 ||
        y === 0 ||
        y === height - 1 ||
        labels[p - 1] !== id ||
        labels[p + 1] !== id ||
        labels[p - width] !== id ||
        labels[p + width] !== id;
      if (isEdge) perim[id]++;
    }
  }

  const pxAreaUm2 = pixelSizeUm ? pixelSizeUm * pixelSizeUm : null;
  const objects: DetectedObject[] = [];

  for (let id = 1; id <= maxId; id++) {
    const a = area[id];
    if (a === 0) continue;
    const cx = sumX[id] / a;
    const cy = sumY[id] / a;
    const vals = intensitiesById[id];
    vals.sort((u, v) => u - v);
    const med = computePercentile(vals, 50);

    // Second central moments for eccentricity
    let mu20 = 0;
    let mu02 = 0;
    let mu11 = 0;
    for (const pt of pixelsById[id]) {
      const dx = pt.x - cx;
      const dy = pt.y - cy;
      mu20 += dx * dx;
      mu02 += dy * dy;
      mu11 += dx * dy;
    }
    mu20 /= a;
    mu02 /= a;
    mu11 /= a;
    const common = Math.sqrt(Math.max(0, (mu20 - mu02) * (mu20 - mu02) + 4 * mu11 * mu11));
    const eig1 = 0.5 * (mu20 + mu02 + common);
    const eig2 = Math.max(0, 0.5 * (mu20 + mu02 - common));
    const eccentricity = eig1 > 1e-9 ? Math.sqrt(Math.max(0, 1 - eig2 / eig1)) : 0;

    const pLen = Math.max(1, perim[id]);
    const circularity = Math.min(1, (4 * Math.PI * a) / (pLen * pLen));

    let cellId: number | null = kind === 'cell' || kind === 'nucleus' ? id : null;
    if (parentCellLabels && (kind === 'adc_punctum' || kind === 'organelle')) {
      const cIdx = Math.min(height - 1, Math.max(0, Math.round(cy))) * width + Math.min(width - 1, Math.max(0, Math.round(cx)));
      const cid = parentCellLabels[cIdx];
      cellId = cid > 0 ? cid : null;
    }

    objects.push({
      id,
      cellId,
      kind,
      channelId,
      compartmentLabel,
      centroidX: cx,
      centroidY: cy,
      centroidZ: 0,
      areaPx: a,
      areaUm2: pxAreaUm2 ? a * pxAreaUm2 : null,
      volumeUm3: null,
      perimeterPx: pLen,
      circularity,
      eccentricity,
      meanIntensity: sumInt[id] / a,
      medianIntensity: med,
      integratedIntensity: sumInt[id],
      maxIntensity: maxInt[id],
      localBackground: 0,
      sbr: 1,
      isUnresolvedCluster: false,
      touchesBorder: touchesBorder[id] === 1,
      bbox: { minX: minX[id], minY: minY[id], maxX: maxX[id], maxY: maxY[id] },
    });
  }

  return objects;
}

// ---------------------------------------------------------------------------
// Interactive Manual Mask Editing Operations (Section 8)
// ---------------------------------------------------------------------------

export function getNextLabelId(labels: Int32Array): number {
  let maxId = 0;
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] > maxId) maxId = labels[i];
  }
  return maxId + 1;
}

/** Brush or eraser stroke on a labeled mask */
export function applyMaskBrush(
  labels: Int32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  radiusPx: number,
  targetLabel: number // 0 for eraser, >0 for painting object ID
): Int32Array {
  const out = new Int32Array(labels);
  const r = Math.max(1, Math.round(radiusPx));
  const r2 = r * r;
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(width - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(height - 1, Math.ceil(cy + r));
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        out[row + x] = targetLabel;
      }
    }
  }
  return out;
}

/** Rasterize closed polygon onto labeled mask with new or specified object label */
export function applyMaskPolygon(
  labels: Int32Array,
  width: number,
  height: number,
  polygon: Array<{ x: number; y: number }>,
  targetLabel?: number
): Int32Array {
  if (polygon.length < 3) return new Int32Array(labels);
  const out = new Int32Array(labels);
  const labelId = targetLabel ?? getNextLabelId(labels);

  let minX = width;
  let maxX = 0;
  let minY = height;
  let maxY = 0;
  for (const pt of polygon) {
    if (pt.x < minX) minX = Math.max(0, Math.floor(pt.x));
    if (pt.x > maxX) maxX = Math.min(width - 1, Math.ceil(pt.x));
    if (pt.y < minY) minY = Math.max(0, Math.floor(pt.y));
    if (pt.y > maxY) maxY = Math.min(height - 1, Math.ceil(pt.y));
  }

  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      // Ray casting point-in-polygon
      let inside = false;
      for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
        const xi = polygon[i].x;
        const yi = polygon[i].y;
        const xj = polygon[j].x;
        const yj = polygon[j].y;
        const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi;
        if (intersect) inside = !inside;
      }
      if (inside) out[y * width + x] = labelId;
    }
  }
  return out;
}

/** Split an object along a user-drawn line segment (p1 -> p2) into two distinct IDs */
export function splitObjectByLine(
  labels: Int32Array,
  width: number,
  height: number,
  p1: { x: number; y: number },
  p2: { x: number; y: number }
): Int32Array {
  const out = new Int32Array(labels);
  const steps = Math.max(10, Math.ceil(Math.hypot(p2.x - p1.x, p2.y - p1.y) * 2));
  const touchedIds = new Set<number>();

  // Carve a 2-pixel cut line across the target object(s)
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const x = Math.round(p1.x + (p2.x - p1.x) * t);
    const y = Math.round(p1.y + (p2.y - p1.y) * t);
    for (let dy = -1; dy <= 0; dy++) {
      for (let dx = -1; dx <= 0; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx < 0 || xx >= width || yy < 0 || yy >= height) continue;
        const idx = yy * width + xx;
        if (out[idx] > 0) {
          touchedIds.add(out[idx]);
          out[idx] = 0;
        }
      }
    }
  }

  let nextId = getNextLabelId(out);
  for (const tid of touchedIds) {
    const bin = new Uint8Array(out.length);
    for (let i = 0; i < out.length; i++) if (out[i] === tid) bin[i] = 1;
    const cc = connectedComponents2D(bin, width, height, 4);
    if (cc.count > 1) {
      for (let i = 0; i < out.length; i++) {
        if (cc.labels[i] === 1) out[i] = tid;
        else if (cc.labels[i] > 1) out[i] = nextId + (cc.labels[i] - 2);
      }
      nextId += cc.count - 1;
    }
  }
  return out;
}

/** Merge labelB into labelA */
export function mergeMaskObjects(labels: Int32Array, labelA: number, labelB: number): Int32Array {
  if (labelA <= 0 || labelB <= 0 || labelA === labelB) return new Int32Array(labels);
  const out = new Int32Array(labels);
  for (let i = 0; i < out.length; i++) {
    if (out[i] === labelB) out[i] = labelA;
  }
  return out;
}

/** Delete an object by label ID */
export function deleteMaskObject(labels: Int32Array, targetId: number): Int32Array {
  const out = new Int32Array(labels);
  for (let i = 0; i < out.length; i++) {
    if (out[i] === targetId) out[i] = 0;
  }
  return out;
}

/** Relabel an object from oldId to newId */
export function relabelMaskObject(labels: Int32Array, oldId: number, newId: number): Int32Array {
  if (oldId <= 0 || newId <= 0 || oldId === newId) return new Int32Array(labels);
  const out = new Int32Array(labels);
  for (let i = 0; i < out.length; i++) {
    if (out[i] === oldId) out[i] = newId;
  }
  return out;
}
