import type {
  CompartmentMasks,
  DetectedObject,
  SpatialAnalysisResult,
  SpatialRandomizationResult,
} from '../types';
import { createSeededRng, mean, safeRatio, sampleStd } from '../utils/math';
import { distanceToForeground2D, euclideanDistanceTransform2D } from '../segmentation/imageOps';
import { computePearsonOverIndices } from '../colocalization/pixelColocalization';

/**
 * Spatial Distribution & Seeded Null-Model Randomization Engine (Section 17).
 *
 * Implements:
 * - Calibrated cell-shape-aware distances to plasma membrane, nuclear boundary, centroids,
 *   nearest organelle, and nearest ADC punctum.
 * - Normalized radial distribution (0 = perinuclear, 1 = peripheral) + perinuclear/peripheral enrichment.
 * - Clark-Evans organelle spatial clustering index R.
 * - Seeded spatial randomization tests:
 *   1. Cell-constrained object permutation (repositions exact ADC puncta footprints uniformly inside
 *      each parent cell's intracellular mask, preserving cell geometry, object count, and object size).
 *   2. Costes PSF-block shuffling (permutes square PSF-scale blocks within intracellular ROI to preserve
 *      local spatial autocorrelation; never relies solely on independent pixel shuffling).
 */
export function computeSpatialAnalysis(options: {
  masks: CompartmentMasks;
  cells: DetectedObject[];
  nuclei: DetectedObject[];
  adcPuncta: DetectedObject[];
  organelles: DetectedObject[];
  primaryOrganelleChannelId: string | null;
  adcQuantPlane: Float32Array;
  organelleQuantPlane: Float32Array | null;
  pixelSizeUm: number | null;
  randomizationIterations?: number;
  randomSeed?: number;
  psfBlockSizePx?: number;
}): SpatialAnalysisResult {
  const {
    masks,
    cells,
    nuclei,
    adcPuncta,
    organelles,
    primaryOrganelleChannelId,
    adcQuantPlane,
    organelleQuantPlane,
    pixelSizeUm,
    randomizationIterations = 100,
    randomSeed = 42,
    psfBlockSizePx = 4,
  } = options;

  const { width, height } = masks;
  const pxSize = pixelSizeUm ?? 0.325;
  const primaryOrgMask = primaryOrganelleChannelId ? masks.organelleLabels[primaryOrganelleChannelId] : null;

  // Distance from every pixel to cell exterior (membrane boundary) & to nucleus mask
  const distToMembranePx = euclideanDistanceTransform2D(masks.cellLabels, width, height);
  const distToNucleusPx = distanceToForeground2D(masks.nucleusLabels, width, height);
  const distToOrgPx = primaryOrgMask ? distanceToForeground2D(primaryOrgMask, width, height) : null;

  const cellById = new Map<number, DetectedObject>();
  for (const c of cells) cellById.set(c.id, c);
  const nucById = new Map<number, DetectedObject>();
  for (const nObj of nuclei) nucById.set(nObj.id, nObj);

  const punctaDistances: SpatialAnalysisResult['punctaDistances'] = [];
  let perinucCount = 0;
  let periphCount = 0;
  let validRadialCount = 0;

  // Radial histogram (10 bins from 0.0 to 1.0)
  const numBins = 10;
  const adcBins = new Int32Array(numBins);
  const orgBins = new Int32Array(numBins);

  const computeRadialPos = (x: number, y: number): number | null => {
    const ix = Math.min(width - 1, Math.max(0, Math.round(x)));
    const iy = Math.min(height - 1, Math.max(0, Math.round(y)));
    const p = iy * width + ix;
    if (masks.cellLabels[p] <= 0) return null;
    const dn = distToNucleusPx[p];
    const dm = distToMembranePx[p];
    if (dn + dm <= 1e-6) return null;
    return Math.max(0, Math.min(1, dn / (dn + dm)));
  };

  for (const org of organelles) {
    const rp = computeRadialPos(org.centroidX, org.centroidY);
    if (rp !== null) {
      const b = Math.min(numBins - 1, Math.floor(rp * numBins));
      orgBins[b]++;
    }
  }

  for (const pt of adcPuncta) {
    const ix = Math.min(width - 1, Math.max(0, Math.round(pt.centroidX)));
    const iy = Math.min(height - 1, Math.max(0, Math.round(pt.centroidY)));
    const p = iy * width + ix;

    const dMemUm = masks.cellLabels[p] > 0 ? distToMembranePx[p] * pxSize : null;
    const dNucUm = distToNucleusPx[p] * pxSize;
    const parentCell = pt.cellId !== null ? cellById.get(pt.cellId) : undefined;
    const parentNuc = pt.cellId !== null ? nucById.get(pt.cellId) : undefined;

    const dNucCentUm = parentNuc
      ? Math.hypot(pt.centroidX - parentNuc.centroidX, pt.centroidY - parentNuc.centroidY) * pxSize
      : null;
    const dCellCentUm = parentCell
      ? Math.hypot(pt.centroidX - parentCell.centroidX, pt.centroidY - parentCell.centroidY) * pxSize
      : null;
    const dNearestOrgUm = distToOrgPx ? distToOrgPx[p] * pxSize : null;

    let dNearestAdcPx = Infinity;
    for (const other of adcPuncta) {
      if (other.id === pt.id) continue;
      if (pt.cellId !== null && other.cellId !== null && pt.cellId !== other.cellId) continue;
      const d = Math.hypot(pt.centroidX - other.centroidX, pt.centroidY - other.centroidY);
      if (d < dNearestAdcPx) dNearestAdcPx = d;
    }
    const dNearestAdcUm = Number.isFinite(dNearestAdcPx) ? dNearestAdcPx * pxSize : null;

    const normRadial = computeRadialPos(pt.centroidX, pt.centroidY);
    if (normRadial !== null) {
      validRadialCount++;
      const b = Math.min(numBins - 1, Math.floor(normRadial * numBins));
      adcBins[b]++;
      if (normRadial < 1 / 3) perinucCount++;
      else if (normRadial > 2 / 3) periphCount++;
    }

    punctaDistances.push({
      punctumId: pt.id,
      cellId: pt.cellId,
      distToMembraneUm: dMemUm,
      distToNucleusUm: dNucUm,
      distToNuclearCentroidUm: dNucCentUm,
      distToCellCentroidUm: dCellCentUm,
      distToNearestOrganelleUm: dNearestOrgUm,
      distToNearestAdcPunctumUm: dNearestAdcUm,
      normalizedRadialPos: normRadial,
    });
  }

  // Compute reference cytoplasmic pixel radial fractions for true perinuclear/peripheral enrichment
  let cytoTotalPx = 0;
  let cytoPerinucPx = 0;
  let cytoPeriphPx = 0;
  for (let p = 0; p < width * height; p++) {
    if (masks.cytoplasmLabels[p] <= 0) continue;
    const dn = distToNucleusPx[p];
    const dm = distToMembranePx[p];
    if (dn + dm <= 1e-6) continue;
    const rp = dn / (dn + dm);
    cytoTotalPx++;
    if (rp < 1 / 3) cytoPerinucPx++;
    else if (rp > 2 / 3) cytoPeriphPx++;
  }

  const perinucFrac = safeRatio(perinucCount, validRadialCount, 0, 'Perinuclear puncta fraction');
  const periphFrac = safeRatio(periphCount, validRadialCount, 0, 'Peripheral puncta fraction');
  const cytoPerinucFrac = cytoTotalPx > 0 ? cytoPerinucPx / cytoTotalPx : 0;
  const cytoPeriphFrac = cytoTotalPx > 0 ? cytoPeriphPx / cytoTotalPx : 0;

  const perinuclearEnrichment =
    perinucFrac.value !== null && cytoPerinucFrac > 0
      ? safeRatio(perinucFrac.value, cytoPerinucFrac, 0, 'Perinuclear enrichment')
      : { value: null, numerator: perinucFrac.value ?? 0, denominator: cytoPerinucFrac, warning: 'Insufficient cytoplasmic pixels' };

  const peripheralEnrichment =
    periphFrac.value !== null && cytoPeriphFrac > 0
      ? safeRatio(periphFrac.value, cytoPeriphFrac, 0, 'Peripheral enrichment')
      : { value: null, numerator: periphFrac.value ?? 0, denominator: cytoPeriphFrac, warning: 'Insufficient cytoplasmic pixels' };

  // Clark-Evans nearest-neighbor clustering index for organelles inside cells
  let organelleClusteringIndex: number | null = null;
  if (organelles.length >= 4 && cells.length > 0) {
    const nnDists: number[] = [];
    for (const o1 of organelles) {
      let best = Infinity;
      for (const o2 of organelles) {
        if (o1.id === o2.id) continue;
        if (o1.cellId !== null && o2.cellId !== null && o1.cellId !== o2.cellId) continue;
        const d = Math.hypot(o1.centroidX - o2.centroidX, o1.centroidY - o2.centroidY);
        if (d < best) best = d;
      }
      if (Number.isFinite(best)) nnDists.push(best);
    }
    const totalCytoAreaPx = Math.max(1, cytoTotalPx);
    const density = organelles.length / totalCytoAreaPx;
    const expectedRandomNN = 1 / (2 * Math.sqrt(density));
    if (nnDists.length > 0 && expectedRandomNN > 0) {
      organelleClusteringIndex = mean(nnDists) / expectedRandomNN;
    }
  }

  const radialHistogramBins = Array.from({ length: numBins }, (_, i) => ({
    binCenter: (i + 0.5) / numBins,
    adcCount: adcBins[i],
    organelleCount: orgBins[i],
  }));

  // Spatial Randomization Tests
  const randomizationTests: SpatialRandomizationResult[] = [];
  if (primaryOrgMask && adcPuncta.length > 0 && organelles.length > 0 && randomizationIterations > 0) {
    randomizationTests.push(
      runCellConstrainedObjectPermutation({
        masks,
        primaryOrgMask,
        adcPuncta,
        iterations: randomizationIterations,
        seed: randomSeed,
      })
    );
  }
  if (organelleQuantPlane && randomizationIterations > 0) {
    randomizationTests.push(
      runCostesPsfBlockRandomization({
        planeA: adcQuantPlane,
        planeB: organelleQuantPlane,
        roiMask: masks.intracellularLabels,
        width,
        height,
        blockSize: psfBlockSizePx,
        iterations: Math.min(randomizationIterations, 100),
        seed: randomSeed + 101,
      })
    );
  }

  const validMem = punctaDistances.map((d) => d.distToMembraneUm).filter((v): v is number => v !== null);
  const validNuc = punctaDistances.map((d) => d.distToNucleusUm).filter((v): v is number => v !== null);
  const validOrg = punctaDistances.map((d) => d.distToNearestOrganelleUm).filter((v): v is number => v !== null);

  return {
    punctaDistances,
    perinuclearFraction: perinucFrac,
    peripheralFraction: periphFrac,
    perinuclearEnrichment,
    peripheralEnrichment,
    meanDistToMembraneUm: validMem.length > 0 ? mean(validMem) : null,
    meanDistToNucleusUm: validNuc.length > 0 ? mean(validNuc) : null,
    meanNearestOrganelleDistUm: validOrg.length > 0 ? mean(validOrg) : null,
    organelleClusteringIndex,
    radialHistogramBins,
    randomizationTests,
  };
}

/**
 * Null Model 1: Cell-Constrained Object Permutation.
 * Preserves parent cell geometry, exact punctum footprints (relative pixel offsets), and object counts.
 * Tests whether the observed fraction of intracellular ADC puncta overlapping organelles exceeds spatial chance.
 */
export function runCellConstrainedObjectPermutation(options: {
  masks: CompartmentMasks;
  primaryOrgMask: Int32Array;
  adcPuncta: DetectedObject[];
  iterations: number;
  seed: number;
  overlapThreshold?: number;
}): SpatialRandomizationResult {
  const { masks, primaryOrgMask, adcPuncta, iterations, seed, overlapThreshold = 0.15 } = options;
  const { width, height } = masks;
  const rng = createSeededRng(seed);

  // Collect pixel footprints relative to centroid for each intracellular ADC punctum
  const footprintsById = new Map<number, Array<{ dx: number; dy: number }>>();
  const punctumById = new Map<number, DetectedObject>();
  for (const pt of adcPuncta) {
    if (pt.cellId !== null) {
      punctumById.set(pt.id, pt);
      footprintsById.set(pt.id, []);
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const aid = masks.adcPunctaLabels[row + x];
      const pt = punctumById.get(aid);
      if (pt) {
        footprintsById.get(aid)!.push({
          dx: Math.round(x - pt.centroidX),
          dy: Math.round(y - pt.centroidY),
        });
      }
    }
  }

  // Valid intracellular anchor pixels per cell
  const cellInteriorCoords = new Map<number, Array<{ x: number; y: number }>>();
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const cid = masks.intracellularLabels[row + x];
      if (cid > 0) {
        let list = cellInteriorCoords.get(cid);
        if (!list) {
          list = [];
          cellInteriorCoords.set(cid, list);
        }
        list.push({ x, y });
      }
    }
  }

  const eligiblePuncta = adcPuncta.filter(
    (p) => p.cellId !== null && (footprintsById.get(p.id)?.length ?? 0) > 0 && (cellInteriorCoords.get(p.cellId)?.length ?? 0) > 0
  );

  // Observed associated fraction
  let obsAssoc = 0;
  for (const pt of eligiblePuncta) {
    const fp = footprintsById.get(pt.id)!;
    const cx = Math.round(pt.centroidX);
    const cy = Math.round(pt.centroidY);
    let hits = 0;
    for (const off of fp) {
      const xx = cx + off.dx;
      const yy = cy + off.dy;
      if (xx >= 0 && xx < width && yy >= 0 && yy < height && primaryOrgMask[yy * width + xx] > 0) {
        hits++;
      }
    }
    if (hits / fp.length >= overlapThreshold) obsAssoc++;
  }
  const observed = eligiblePuncta.length > 0 ? obsAssoc / eligiblePuncta.length : 0;

  const nullDist: number[] = [];
  let geCount = 0;

  for (let iter = 0; iter < iterations; iter++) {
    let assoc = 0;
    for (const pt of eligiblePuncta) {
      const anchors = cellInteriorCoords.get(pt.cellId!)!;
      const pick = anchors[Math.floor(rng() * anchors.length)];
      const fp = footprintsById.get(pt.id)!;
      let hits = 0;
      for (const off of fp) {
        const xx = pick.x + off.dx;
        const yy = pick.y + off.dy;
        if (xx >= 0 && xx < width && yy >= 0 && yy < height && primaryOrgMask[yy * width + xx] > 0) {
          hits++;
        }
      }
      if (hits / fp.length >= overlapThreshold) assoc++;
    }
    const frac = eligiblePuncta.length > 0 ? assoc / eligiblePuncta.length : 0;
    nullDist.push(frac);
    if (frac >= observed - 1e-12) geCount++;
  }

  const nullMean = mean(nullDist);
  const nullStd = sampleStd(nullDist, nullMean);
  const zScore = nullStd > 1e-9 ? (observed - nullMean) / nullStd : null;
  const empiricalPValue = (geCount + 1) / (iterations + 1);

  return {
    model: 'cell_constrained_object_permutation',
    metricName: 'Intracellular ADC Puncta-Organelle Overlap Fraction',
    observed,
    nullMean,
    nullStd,
    zScore,
    empiricalPValue,
    iterations,
    seed,
    nullDistribution: nullDist,
    nullModelDescription: `Randomly repositions each intracellular ADC punctum's exact pixel footprint uniformly within its parent cell's intracellular mask (${iterations} iterations, seed=${seed}), preserving cell shape, object sizes, and object abundance.`,
  };
}

/**
 * Null Model 2: Costes PSF-Block Pixel Randomization.
 * Partitions active ROI into PSF-width square blocks and shuffles Channel A blocks to preserve
 * local optical spatial autocorrelation (preventing overly anti-conservative independent-pixel p-values).
 */
export function runCostesPsfBlockRandomization(options: {
  planeA: Float32Array;
  planeB: Float32Array;
  roiMask: Int32Array;
  width: number;
  height: number;
  blockSize: number;
  iterations: number;
  seed: number;
}): SpatialRandomizationResult {
  const { planeA, planeB, roiMask, width, height, blockSize, iterations, seed } = options;
  const bSize = Math.max(2, Math.round(blockSize));
  const rng = createSeededRng(seed);

  // Collect all blocks containing >= 50% active ROI pixels
  const blocks: Array<{ x0: number; y0: number }> = [];
  for (let y0 = 0; y0 + bSize <= height; y0 += bSize) {
    for (let x0 = 0; x0 + bSize <= width; x0 += bSize) {
      let inside = 0;
      for (let dy = 0; dy < bSize; dy++) {
        const row = (y0 + dy) * width;
        for (let dx = 0; dx < bSize; dx++) {
          if (roiMask[row + x0 + dx] > 0) inside++;
        }
      }
      if (inside >= (bSize * bSize) / 2) {
        blocks.push({ x0, y0 });
      }
    }
  }

  // Gather pixel lists per block
  const blockPixels = blocks.map(({ x0, y0 }) => {
    const arr = new Int32Array(bSize * bSize);
    let k = 0;
    for (let dy = 0; dy < bSize; dy++) {
      const row = (y0 + dy) * width;
      for (let dx = 0; dx < bSize; dx++) {
        arr[k++] = row + x0 + dx;
      }
    }
    return arr;
  });

  const allIdxList: number[] = [];
  for (const bp of blockPixels) {
    for (let i = 0; i < bp.length; i++) allIdxList.push(bp[i]);
  }
  const allIndices = Int32Array.from(allIdxList);
  const obsRes = computePearsonOverIndices(planeA, planeB, allIndices);
  const observed = obsRes.r ?? 0;

  const permOrder = Array.from({ length: blocks.length }, (_, i) => i);
  const flatA = new Float32Array(allIndices.length);
  const flatB = new Float32Array(allIndices.length);
  const flatIdx = new Int32Array(allIndices.length);
  for (let i = 0; i < allIndices.length; i++) {
    flatB[i] = planeB[allIndices[i]];
    flatIdx[i] = i;
  }

  const nullDist: number[] = [];
  let geCount = 0;

  for (let iter = 0; iter < iterations; iter++) {
    // Fisher-Yates shuffle of blocks
    for (let i = permOrder.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = permOrder[i];
      permOrder[i] = permOrder[j];
      permOrder[j] = tmp;
    }
    let pos = 0;
    for (let b = 0; b < permOrder.length; b++) {
      const srcPix = blockPixels[permOrder[b]];
      for (let k = 0; k < srcPix.length; k++) {
        flatA[pos++] = planeA[srcPix[k]];
      }
    }
    const rNull = computePearsonOverIndices(flatA, flatB, flatIdx).r ?? 0;
    nullDist.push(rNull);
    if (rNull >= observed - 1e-12) geCount++;
  }

  const nullMean = mean(nullDist);
  const nullStd = sampleStd(nullDist, nullMean);
  const zScore = nullStd > 1e-9 ? (observed - nullMean) / nullStd : null;
  const empiricalPValue = (geCount + 1) / (iterations + 1);

  return {
    model: 'costes_psf_block_shuffle',
    metricName: 'Intracellular Pearson r (PSF-Block Null)',
    observed,
    nullMean,
    nullStd,
    zScore,
    empiricalPValue,
    iterations,
    seed,
    psfBlockSizePx: bSize,
    nullDistribution: nullDist,
    nullModelDescription: `Costes-style PSF-block randomization shuffling ${bSize}×${bSize} px blocks of the ADC channel across the intracellular ROI (${iterations} iterations, seed=${seed}) to preserve local spatial autocorrelation.`,
  };
}
