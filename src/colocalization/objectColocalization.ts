import type {
  CellQuantificationRow,
  DetectedObject,
  MultiOrganelleMatrix,
  ObjectAssociationRecord,
  ObjectColocalizationSummary,
  PixelColocalizationResult,
} from '../types';
import { computePercentile, mean, safeRatio } from '../utils/math';
import { distanceToForeground2D } from '../segmentation/imageOps';

/**
 * Object-Based Colocalization Engine (Section 15).
 * Evaluates every ADC punctum against an organelle marker using three independent strategies:
 *   1. Centroid-based (ADC punctum centroid inside organelle mask)
 *   2. Overlap-based (intersection area, punctum overlap fraction, organelle overlap fraction, IoU, Dice)
 *   3. Distance-based (centroid-to-centroid, centroid-to-organelle surface, minimum boundary-to-boundary via exact EDT)
 * Handles one-to-many and many-to-one associations without double counting and generates a
 * human-readable inspection explanation for every single ADC punctum.
 */
export function computeObjectColocalization(options: {
  adcPuncta: DetectedObject[];
  adcPunctaLabels: Int32Array;
  organelles: DetectedObject[];
  organelleLabels: Int32Array;
  organelleChannelId: string;
  organelleLabel: string;
  adcQuantPlane: Float32Array;
  width: number;
  height: number;
  pixelSizeUm: number | null;
  overlapThreshold?: number;
  distanceThresholdUm?: number;
}): ObjectColocalizationSummary {
  const {
    adcPuncta,
    adcPunctaLabels,
    organelles,
    organelleLabels,
    organelleChannelId,
    organelleLabel,
    adcQuantPlane,
    width,
    height,
    pixelSizeUm,
    overlapThreshold = 0.15,
    distanceThresholdUm = 0.75,
  } = options;

  const pxSize = pixelSizeUm ?? 0.325;
  const n = width * height;

  // Map organelle ID -> object for O(1) lookup
  const orgById = new Map<number, DetectedObject>();
  for (const o of organelles) orgById.set(o.id, o);

  // Compute exact distance from every pixel to the nearest organelle mask pixel (0 inside organelle)
  const distToOrganellePx = organelles.length > 0 ? distanceToForeground2D(organelleLabels, width, height) : null;

  // Single pass over image to accumulate exact pixel intersections (adcId -> Map<orgId, overlapPx>)
  // and minimum boundary distance per adcPunctum
  const overlapMap = new Map<number, Map<number, number>>();
  const minBoundaryPxByAdc = new Map<number, number>();
  const adcIntensityPerOrg = new Map<number, number>();

  for (let p = 0; p < n; p++) {
    const aid = adcPunctaLabels[p];
    const oid = organelleLabels[p];
    if (oid > 0) {
      adcIntensityPerOrg.set(oid, (adcIntensityPerOrg.get(oid) ?? 0) + adcQuantPlane[p]);
    }
    if (aid > 0) {
      if (distToOrganellePx) {
        const d = distToOrganellePx[p];
        const prev = minBoundaryPxByAdc.get(aid);
        if (prev === undefined || d < prev) minBoundaryPxByAdc.set(aid, d);
      }
      if (oid > 0) {
        let inner = overlapMap.get(aid);
        if (!inner) {
          inner = new Map<number, number>();
          overlapMap.set(aid, inner);
        }
        inner.set(oid, (inner.get(oid) ?? 0) + 1);
      }
    }
  }

  const associations: ObjectAssociationRecord[] = [];
  const associatedOrgIdsSet = new Set<number>();
  let associatedAdcCount = 0;

  for (const pt of adcPuncta) {
    const cx = Math.min(width - 1, Math.max(0, Math.round(pt.centroidX)));
    const cy = Math.min(height - 1, Math.max(0, Math.round(pt.centroidY)));
    const orgIdAtCentroid = organelleLabels[cy * width + cx];
    const centroidInOrganelle = orgIdAtCentroid > 0;

    const overlaps = overlapMap.get(pt.id);
    let totalInterPx = 0;
    let primaryOrgId: number | null = orgIdAtCentroid > 0 ? orgIdAtCentroid : null;
    let primaryOrgOverlap = 0;
    const overlappingOrgIds: number[] = [];

    if (overlaps) {
      for (const [oid, pxCount] of overlaps.entries()) {
        totalInterPx += pxCount;
        overlappingOrgIds.push(oid);
        if (pxCount > primaryOrgOverlap) {
          primaryOrgOverlap = pxCount;
          primaryOrgId = oid;
        }
      }
    }

    // Nearest organelle by centroid distance (prefer same cell if available)
    let nearestOrg: DetectedObject | null = primaryOrgId ? orgById.get(primaryOrgId) ?? null : null;
    let nearestCentroidDistPx = Infinity;
    for (const org of organelles) {
      if (pt.cellId !== null && org.cellId !== null && pt.cellId !== org.cellId) continue;
      const d = Math.hypot(pt.centroidX - org.centroidX, pt.centroidY - org.centroidY);
      if (d < nearestCentroidDistPx) {
        nearestCentroidDistPx = d;
        if (!primaryOrgId) nearestOrg = org;
      }
    }
    if (!nearestOrg && organelles.length > 0) {
      for (const org of organelles) {
        const d = Math.hypot(pt.centroidX - org.centroidX, pt.centroidY - org.centroidY);
        if (d < nearestCentroidDistPx) {
          nearestCentroidDistPx = d;
          nearestOrg = org;
        }
      }
    }

    const centroidToCentroidDistUm =
      nearestOrg !== null
        ? Math.hypot(pt.centroidX - nearestOrg.centroidX, pt.centroidY - nearestOrg.centroidY) * pxSize
        : null;
    const centroidToSurfaceDistUm =
      distToOrganellePx !== null ? distToOrganellePx[cy * width + cx] * pxSize : null;
    const minBoundaryDistUm =
      minBoundaryPxByAdc.has(pt.id) ? minBoundaryPxByAdc.get(pt.id)! * pxSize : null;

    const adcOverlapFraction = pt.areaPx > 0 ? Math.min(1, totalInterPx / pt.areaPx) : 0;
    const primaryOrgObj = primaryOrgId ? orgById.get(primaryOrgId) : null;
    const organelleOverlapFraction =
      primaryOrgObj && primaryOrgObj.areaPx > 0 ? Math.min(1, primaryOrgOverlap / primaryOrgObj.areaPx) : 0;

    // Combined union area with primary overlapping organelle (or total overlapping organelles)
    let unionArea = pt.areaPx;
    if (overlaps) {
      for (const [oid, pxCount] of overlaps.entries()) {
        const oArea = orgById.get(oid)?.areaPx ?? 0;
        unionArea += Math.max(0, oArea - pxCount);
      }
    }
    const iou = unionArea > 0 ? totalInterPx / unionArea : 0;
    const sumAreas =
      pt.areaPx +
      overlappingOrgIds.reduce((s, oid) => s + (orgById.get(oid)?.areaPx ?? 0), 0);
    const dice = sumAreas > 0 ? (2 * totalInterPx) / sumAreas : 0;

    const isAssociatedByCentroid = centroidInOrganelle;
    const isAssociatedByOverlap = adcOverlapFraction >= overlapThreshold;
    const isAssociatedByDistance =
      minBoundaryDistUm !== null && minBoundaryDistUm <= distanceThresholdUm;

    // Primary association requires direct overlap or centroid inclusion (NOT mere proximity!)
    const isAssociatedOverall = isAssociatedByCentroid || isAssociatedByOverlap;

    const associatedOrganelleIds = isAssociatedOverall
      ? Array.from(new Set([...overlappingOrgIds, ...(orgIdAtCentroid > 0 ? [orgIdAtCentroid] : [])]))
      : [];

    if (isAssociatedOverall) {
      associatedAdcCount++;
      for (const oid of associatedOrganelleIds) associatedOrgIdsSet.add(oid);
    }

    // Build transparent scientific explanation for interactive punctum inspection (Section 6)
    let explanation: string;
    if (isAssociatedOverall) {
      const reasons: string[] = [];
      if (isAssociatedByCentroid) reasons.push(`centroid inside ${organelleLabel} #${orgIdAtCentroid}`);
      if (isAssociatedByOverlap) {
        reasons.push(
          `${(adcOverlapFraction * 100).toFixed(1)}% punctum area overlap (≥ ${(overlapThreshold * 100).toFixed(0)}% threshold, IoU ${iou.toFixed(2)}, Dice ${dice.toFixed(2)})`
        );
      }
      explanation = `Associated with ${organelleLabel} [${associatedOrganelleIds.map((id) => `#${id}`).join(', ')}]: ${reasons.join('; ')}. Boundary distance: ${minBoundaryDistUm?.toFixed(2) ?? 'N/A'} µm.`;
    } else if (isAssociatedByDistance && nearestOrg) {
      explanation = `Not colocalized (overlap ${(adcOverlapFraction * 100).toFixed(1)}% < ${(overlapThreshold * 100).toFixed(0)}%, centroid outside mask), but proximate to ${organelleLabel} #${nearestOrg.id} (boundary dist ${minBoundaryDistUm?.toFixed(2)} µm ≤ ${distanceThresholdUm.toFixed(2)} µm). Proximity ≠ colocalization.`;
    } else if (nearestOrg) {
      explanation = `Unassociated: 0% qualifying overlap; nearest ${organelleLabel} #${nearestOrg.id} is ${minBoundaryDistUm?.toFixed(2) ?? 'N/A'} µm away (centroid-to-centroid ${centroidToCentroidDistUm?.toFixed(2) ?? 'N/A'} µm).`;
    } else {
      explanation = `Unassociated: no ${organelleLabel} objects detected in field.`;
    }

    associations.push({
      adcPunctumId: pt.id,
      cellId: pt.cellId,
      organelleChannelId,
      organelleLabel,
      associatedOrganelleIds,
      primaryOrganelleId: primaryOrgId ?? nearestOrg?.id ?? null,
      centroidInOrganelle,
      intersectionAreaPx: totalInterPx,
      adcOverlapFraction,
      organelleOverlapFraction,
      iou,
      dice,
      centroidToCentroidDistUm,
      centroidToSurfaceDistUm,
      minBoundaryDistUm,
      isAssociatedByCentroid,
      isAssociatedByOverlap,
      isAssociatedByDistance,
      isAssociatedOverall,
      explanation,
    });
  }

  const boundaryDists = associations
    .map((a) => a.minBoundaryDistUm)
    .filter((d): d is number => d !== null && Number.isFinite(d))
    .sort((a, b) => a - b);

  const orgAdcMeans = organelles.map((o) =>
    o.areaPx > 0 ? (adcIntensityPerOrg.get(o.id) ?? 0) / o.areaPx : 0
  );

  const pxAreaUm2 = pixelSizeUm ? pixelSizeUm * pixelSizeUm : null;

  return {
    organelleChannelId,
    organelleLabel,
    overlapThreshold,
    distanceThresholdUm,
    totalAdcPuncta: adcPuncta.length,
    totalOrganelles: organelles.length,
    associatedAdcPunctaCount: associatedAdcCount,
    unassociatedAdcPunctaCount: adcPuncta.length - associatedAdcCount,
    adcPositiveOrganelleCount: associatedOrgIdsSet.size,
    adcNegativeOrganelleCount: organelles.length - associatedOrgIdsSet.size,
    pctAdcPunctaAssociated: safeRatio(
      associatedAdcCount * 100,
      adcPuncta.length,
      0,
      '% ADC puncta associated with organelle'
    ),
    pctOrganellesWithAdc: safeRatio(
      associatedOrgIdsSet.size * 100,
      organelles.length,
      0,
      '% organelles containing ADC puncta'
    ),
    adcPunctaPerOrganelle: safeRatio(
      associatedAdcCount,
      Math.max(0, organelles.length),
      0,
      'Associated ADC puncta per organelle'
    ),
    meanAdcIntensityPerOrganelle: orgAdcMeans.length > 0 ? mean(orgAdcMeans) : null,
    meanAdcPunctumAreaUm2:
      adcPuncta.length > 0 && pxAreaUm2 ? mean(adcPuncta.map((p) => p.areaPx * pxAreaUm2)) : null,
    meanOrganelleAreaUm2:
      organelles.length > 0 && pxAreaUm2 ? mean(organelles.map((o) => o.areaPx * pxAreaUm2)) : null,
    meanNearestBoundaryDistUm: boundaryDists.length > 0 ? mean(boundaryDists) : null,
    medianNearestBoundaryDistUm: boundaryDists.length > 0 ? computePercentile(boundaryDists, 50) : null,
    associations,
  };
}

/** Build Multi-Organelle Colocalization Matrix & Trafficking Fingerprint (Section 18) */
export function buildMultiOrganelleMatrix(options: {
  organelleChannelIds: string[];
  organelleLabelsByChannel: Record<string, string>;
  pixelColocByOrganelle: Record<string, PixelColocalizationResult>;
  objectColocByOrganelle: Record<string, ObjectColocalizationSummary>;
  cellRows: CellQuantificationRow[];
}): MultiOrganelleMatrix {
  const {
    organelleChannelIds,
    organelleLabelsByChannel,
    pixelColocByOrganelle,
    objectColocByOrganelle,
    cellRows,
  } = options;

  const eligibleCells = cellRows.filter((c) => !c.excludedByQc);
  const avg = (vals: Array<number | null | undefined>): number | null => {
    const valid = vals.filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
    return valid.length > 0 ? mean(valid) : null;
  };

  const rows = organelleChannelIds.map((chId) => {
    const pColoc = pixelColocByOrganelle[chId];
    const oColoc = objectColocByOrganelle[chId];
    const deliv = avg(eligibleCells.map((c) => c.perOrganelle[chId]?.organelleDeliveryFraction.value));
    const eff = avg(eligibleCells.map((c) => c.perOrganelle[chId]?.traffickingEfficiency.value));
    const intEnr = avg(eligibleCells.map((c) => c.perOrganelle[chId]?.intensityEnrichment.value));
    const occEnr = avg(eligibleCells.map((c) => c.perOrganelle[chId]?.occupancyAdjustedEnrichment.value));

    return {
      organelleChannelId: chId,
      organelleLabel: organelleLabelsByChannel[chId] ?? chId,
      pearsonR: pColoc?.pearsonR ?? null,
      mandersM1: pColoc?.mandersM1.value ?? null,
      mandersM2: pColoc?.mandersM2.value ?? null,
      objectAssociationPct: oColoc?.pctAdcPunctaAssociated.value ?? null,
      organelleDeliveryPct: deliv !== null ? deliv * 100 : null,
      traffickingEfficiencyPct: eff !== null ? eff * 100 : null,
      intensityEnrichment: intEnr,
      occupancyEnrichment: occEnr,
      meanBoundaryDistUm: oColoc?.meanNearestBoundaryDistUm ?? null,
    };
  });

  return {
    organelleChannelIds,
    organelleLabels: organelleChannelIds.map((id) => organelleLabelsByChannel[id] ?? id),
    rows,
  };
}
