import type { CompartmentMasks, CompartmentParams } from '../types';
import { distanceToForeground2D, euclideanDistanceTransform2D } from '../segmentation/imageOps';

export const DEFAULT_COMPARTMENT_PARAMS: CompartmentParams = {
  innerMembraneBandUm: 1.0,
  outerMembraneBandUm: 0.0,
  cytoplasmicExclusionUm: 0.0,
  excludeNucleusFromCytoplasm: true,
  minCellAreaUm2: 40,
  ratioDetectionLimit: 1e-6,
};

/**
 * Generate per-cell compartment masks (Section 12) using exact calibrated Euclidean distance
 * from each cell's plasma membrane boundary.
 *
 * Mutually exclusive interior partitioning per cell k:
 *   Whole Cell (C_k) = Membrane Band (M_k) ⊔ Intracellular (I_k)
 *   Intracellular (I_k) = Nuclear (N_k \ M_k) ⊔ Cytoplasm (Y_k)
 * Optional outer membrane halo extends outside C_k up to outerMembraneBandUm without encroaching other cells.
 */
export function generateCompartmentMasks(
  cellLabels: Int32Array,
  nucleusLabels: Int32Array,
  adcPunctaLabels: Int32Array,
  organelleLabels: Record<string, Int32Array>,
  primaryOrganelleChannelId: string | null,
  width: number,
  height: number,
  pixelSizeUm: number | null,
  params: CompartmentParams
): CompartmentMasks {
  const n = width * height;
  const pxSize = pixelSizeUm ?? 0.325;
  const innerPx = Math.max(0.5, params.innerMembraneBandUm / pxSize);
  const outerPx = Math.max(0, params.outerMembraneBandUm / pxSize);
  const nucExclPx = Math.max(0, params.cytoplasmicExclusionUm / pxSize);

  // Compute distance from every cell pixel to the cell's own boundary (including intercellular borders!).
  // A pixel is on a cell boundary if any 4-neighbor has a different label (0 or another cell).
  const interiorNonBoundary = new Uint8Array(n);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const p = row + x;
      const cid = cellLabels[p];
      if (cid <= 0) continue;
      const touchesOutsideOrOther =
        x === 0 ||
        x === width - 1 ||
        y === 0 ||
        y === height - 1 ||
        cellLabels[p - 1] !== cid ||
        cellLabels[p + 1] !== cid ||
        cellLabels[p - width] !== cid ||
        cellLabels[p + width] !== cid;
      interiorNonBoundary[p] = touchesOutsideOrOther ? 0 : 1;
    }
  }
  // EDT on interiorNonBoundary gives 0 on boundary pixels, 1 at 1 px inside, etc.
  // Adding 1 to interiorNonBoundary distance gives exact distance to boundary (boundary pixels = 1 px in)
  const innerDistToBorder = euclideanDistanceTransform2D(interiorNonBoundary, width, height);

  // Optional outer membrane distance (only computed if outerPx > 0)
  let outerDist: Float32Array | null = null;
  let nearestCellId: Int32Array | null = null;
  if (outerPx > 0) {
    outerDist = distanceToForeground2D(cellLabels, width, height);
    nearestCellId = new Int32Array(cellLabels);
    // Assign outer halo pixels to nearest cell via simple multi-pass expansion up to ceil(outerPx)
    const maxSteps = Math.ceil(outerPx);
    let current = new Int32Array(cellLabels);
    for (let step = 0; step < maxSteps; step++) {
      const next = new Int32Array(current);
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const p = row + x;
          if (current[p] > 0) continue;
          const nb = current[p - 1] || current[p + 1] || current[p - width] || current[p + width];
          if (nb > 0) next[p] = nb;
        }
      }
      current = next;
    }
    nearestCellId = current;
  }

  // Optional nuclear exclusion dilation
  const distToNucleus = nucExclPx > 0 ? distanceToForeground2D(nucleusLabels, width, height) : null;

  const membraneLabels = new Int32Array(n);
  const intracellularLabels = new Int32Array(n);
  const cytoplasmLabels = new Int32Array(n);

  for (let i = 0; i < n; i++) {
    const cid = cellLabels[i];
    if (cid > 0) {
      const distFromEdge = interiorNonBoundary[i] === 0 ? 0.5 : innerDistToBorder[i] + 0.5;
      const inNucleus = nucleusLabels[i] === cid;
      if (distFromEdge <= innerPx && !inNucleus) {
        membraneLabels[i] = cid;
      } else {
        intracellularLabels[i] = cid;
        const excludedByNuc =
          (params.excludeNucleusFromCytoplasm && inNucleus) ||
          (distToNucleus !== null && distToNucleus[i] <= nucExclPx);
        if (!excludedByNuc) {
          cytoplasmLabels[i] = cid;
        }
      }
    } else if (outerDist && nearestCellId && outerDist[i] > 0 && outerDist[i] <= outerPx && nearestCellId[i] > 0) {
      membraneLabels[i] = nearestCellId[i];
    }
  }

  const adcOrganelleOverlapMask = new Uint8Array(n);
  const primaryOrgMask = primaryOrganelleChannelId ? organelleLabels[primaryOrganelleChannelId] : null;
  if (primaryOrgMask) {
    for (let i = 0; i < n; i++) {
      if (adcPunctaLabels[i] > 0 && primaryOrgMask[i] > 0) {
        adcOrganelleOverlapMask[i] = 1;
      }
    }
  }

  return {
    width,
    height,
    cellLabels,
    nucleusLabels,
    membraneLabels,
    intracellularLabels,
    cytoplasmLabels,
    organelleLabels,
    adcPunctaLabels,
    adcOrganelleOverlapMask,
  };
}
