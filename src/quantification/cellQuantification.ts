import type {
  CellQuantificationRow,
  ChannelConfig,
  CompartmentMasks,
  CompartmentParams,
  DetectedObject,
  IntensityStats,
  ObjectColocalizationSummary,
  TypedPixelArray,
} from '../types';
import { computePercentile, safeRatio } from '../utils/math';

function computeIntensityStats(
  values: number[],
  pixelSizeUm: number | null,
  positiveThreshold = 0
): IntensityStats {
  const n = values.length;
  if (n === 0) {
    return {
      count: 0,
      areaUm2: pixelSizeUm ? 0 : null,
      volumeUm3: null,
      mean: 0,
      median: 0,
      integrated: 0,
      min: 0,
      max: 0,
      std: 0,
      p10: 0,
      p25: 0,
      p75: 0,
      p90: 0,
      positiveFraction: 0,
    };
  }
  const sorted = [...values].sort((a, b) => a - b);
  let sum = 0;
  let posCount = 0;
  for (let i = 0; i < n; i++) {
    sum += sorted[i];
    if (sorted[i] > positiveThreshold) posCount++;
  }
  const m = sum / n;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = sorted[i] - m;
    ss += d * d;
  }
  return {
    count: n,
    areaUm2: pixelSizeUm ? n * pixelSizeUm * pixelSizeUm : null,
    volumeUm3: null,
    mean: m,
    median: computePercentile(sorted, 50),
    integrated: sum,
    min: sorted[0],
    max: sorted[n - 1],
    std: Math.sqrt(ss / n),
    p10: computePercentile(sorted, 10),
    p25: computePercentile(sorted, 25),
    p75: computePercentile(sorted, 75),
    p90: computePercentile(sorted, 90),
    positiveFraction: posCount / n,
  };
}

/**
 * Comprehensive single-cell compartment intensity, ratio, and enrichment quantification (Sections 13 & 16).
 * Preserves numerator/denominator on every ratio and returns `null` + warning on zero/below-LOD denominators.
 */
export function quantifyCells(options: {
  datasetId: string;
  well: string;
  field: number;
  channels: ChannelConfig[];
  adcChannelId: string | null;
  primaryOrganelleChannelId: string | null;
  organelleChannelIds: string[];
  rawPlanes: Record<string, TypedPixelArray>;
  quantPlanes: Record<string, Float32Array>;
  masks: CompartmentMasks;
  cells: DetectedObject[];
  adcPuncta: DetectedObject[];
  organellesByChannel: Record<string, DetectedObject[]>;
  objectColocByOrganelle: Record<string, ObjectColocalizationSummary>;
  pixelSizeUm: number | null;
  compartmentParams: CompartmentParams;
  excludedCellIds?: Set<number>;
}): CellQuantificationRow[] {
  const {
    datasetId,
    well,
    field,
    channels,
    adcChannelId,
    primaryOrganelleChannelId,
    organelleChannelIds,
    rawPlanes,
    quantPlanes,
    masks,
    cells,
    adcPuncta,
    organellesByChannel,
    objectColocByOrganelle,
    pixelSizeUm,
    compartmentParams,
    excludedCellIds,
  } = options;

  const n = masks.width * masks.height;
  const maxCellId = cells.reduce((m, c) => Math.max(m, c.id), 0);
  if (maxCellId === 0) return [];

  const adcRaw = adcChannelId ? rawPlanes[adcChannelId] : null;
  const adcQuant = adcChannelId ? quantPlanes[adcChannelId] : null;

  // Group pixel indices by cellId
  const cellPixels: number[][] = Array.from({ length: maxCellId + 1 }, () => []);
  const memPixels: number[][] = Array.from({ length: maxCellId + 1 }, () => []);
  const intraPixels: number[][] = Array.from({ length: maxCellId + 1 }, () => []);
  const cytoPixels: number[][] = Array.from({ length: maxCellId + 1 }, () => []);
  const nucPixels: number[][] = Array.from({ length: maxCellId + 1 }, () => []);

  for (let p = 0; p < n; p++) {
    const cid = masks.cellLabels[p];
    if (cid > 0 && cid <= maxCellId) cellPixels[cid].push(p);
    const mid = masks.membraneLabels[p];
    if (mid > 0 && mid <= maxCellId) memPixels[mid].push(p);
    const iid = masks.intracellularLabels[p];
    if (iid > 0 && iid <= maxCellId) intraPixels[iid].push(p);
    const yid = masks.cytoplasmLabels[p];
    if (yid > 0 && yid <= maxCellId) cytoPixels[yid].push(p);
    const nid = masks.nucleusLabels[p];
    if (nid > 0 && nid <= maxCellId) nucPixels[nid].push(p);
  }

  // Pre-count puncta & organelles per cell
  const adcPunctaByCell = new Map<number, DetectedObject[]>();
  for (const pt of adcPuncta) {
    if (pt.cellId !== null) {
      const list = adcPunctaByCell.get(pt.cellId) ?? [];
      list.push(pt);
      adcPunctaByCell.set(pt.cellId, list);
    }
  }

  const lod = compartmentParams.ratioDetectionLimit;
  const pxAreaUm2 = pixelSizeUm ? pixelSizeUm * pixelSizeUm : null;
  const rows: CellQuantificationRow[] = [];

  for (const cell of cells) {
    const cid = cell.id;
    const cPx = cellPixels[cid];
    const mPx = memPixels[cid];
    const iPx = intraPixels[cid];
    const yPx = cytoPixels[cid];
    const nPx = nucPixels[cid];

    // Total cell mask includes outer membrane band if outerMembraneBandUm > 0
    const allCellSet =
      compartmentParams.outerMembraneBandUm > 0 ? Array.from(new Set([...cPx, ...mPx])) : cPx;

    let adcWholeCellRaw = 0;
    let adcWholeCellInt = 0;
    let adcMemInt = 0;
    let adcIntraInt = 0;
    let adcCytoInt = 0;
    let adcNucInt = 0;
    let adcPunctateInt = 0;
    let adcDiffuseInt = 0;

    if (adcQuant && adcRaw) {
      for (const p of allCellSet) {
        adcWholeCellRaw += adcRaw[p];
        adcWholeCellInt += adcQuant[p];
      }
      for (const p of mPx) adcMemInt += adcQuant[p];
      for (const p of iPx) {
        const v = adcQuant[p];
        adcIntraInt += v;
        if (masks.adcPunctaLabels[p] > 0) adcPunctateInt += v;
        else adcDiffuseInt += v;
      }
      for (const p of yPx) adcCytoInt += adcQuant[p];
      for (const p of nPx) adcNucInt += adcQuant[p];
    }

    const perOrganelle: CellQuantificationRow['perOrganelle'] = {};
    for (const orgChId of organelleChannelIds) {
      const orgMask = masks.organelleLabels[orgChId];
      const orgCh = channels.find((c) => c.id === orgChId);
      const label = orgCh?.compartmentLabel ?? orgChId;

      let orgAdcSum = 0;
      let nonOrgCytoAdcSum = 0;
      let orgPxCount = 0;
      let nonOrgCytoPxCount = 0;

      // Consistent cytoplasmic ROI Y_k for organelle occupancy & enrichment (Section 16)
      const regionPixels = yPx.length > 0 ? yPx : iPx;
      const regionAdcTotal = yPx.length > 0 ? adcCytoInt : adcIntraInt;

      if (orgMask && adcQuant) {
        for (const p of regionPixels) {
          const v = adcQuant[p];
          if (orgMask[p] > 0) {
            orgAdcSum += v;
            orgPxCount++;
          } else {
            nonOrgCytoAdcSum += v;
            nonOrgCytoPxCount++;
          }
        }
      }

      const meanInOrg = orgPxCount > 0 ? orgAdcSum / orgPxCount : 0;
      const meanOutOrg = nonOrgCytoPxCount > 0 ? nonOrgCytoAdcSum / nonOrgCytoPxCount : 0;
      const orgAreaFrac = safeRatio(orgPxCount, regionPixels.length, 0, `${label} area fraction`);
      const cytoAdcFracInOrg = safeRatio(orgAdcSum, regionAdcTotal, lod, `${label} cytoplasmic ADC fraction`);

      const orgObjs = (organellesByChannel[orgChId] ?? []).filter((o) => o.cellId === cid);
      const colocSummary = objectColocByOrganelle[orgChId];
      const cellAssocs = colocSummary ? colocSummary.associations.filter((a) => a.cellId === cid) : [];
      const associatedPuncta = cellAssocs.filter((a) => a.isAssociatedOverall).length;
      const posOrgIds = new Set<number>();
      for (const a of cellAssocs) {
        if (a.isAssociatedOverall) {
          for (const oid of a.associatedOrganelleIds) posOrgIds.add(oid);
        }
      }

      perOrganelle[orgChId] = {
        compartmentLabel: label,
        organelleIntegratedAdc: orgAdcSum,
        organelleDeliveryFraction: safeRatio(orgAdcSum, adcWholeCellInt, lod, `${label} delivery fraction`),
        traffickingEfficiency: safeRatio(orgAdcSum, adcIntraInt, lod, `${label} trafficking efficiency`),
        organelleAreaFraction: orgAreaFrac,
        intensityEnrichment:
          orgPxCount === 0
            ? { value: null, numerator: 0, denominator: meanOutOrg, warning: 'No organelle pixels in cell cytoplasm' }
            : safeRatio(meanInOrg, meanOutOrg, lod, `${label} intensity enrichment`),
        occupancyAdjustedEnrichment:
          cytoAdcFracInOrg.value !== null && orgAreaFrac.value !== null && orgAreaFrac.value > 0
            ? safeRatio(cytoAdcFracInOrg.value, orgAreaFrac.value, 0, `${label} occupancy enrichment`)
            : {
                value: null,
                numerator: cytoAdcFracInOrg.value ?? 0,
                denominator: orgAreaFrac.value ?? 0,
                warning: 'Undefined occupancy-adjusted enrichment (zero organelle occupancy or intracellular ADC)',
              },
        organelleCount: orgObjs.length,
        associatedAdcPunctaCount: associatedPuncta,
        adcPositiveOrganelleCount: posOrgIds.size,
      };
    }

    // Primary organelle summary fields
    const primaryOrgId = primaryOrganelleChannelId ?? organelleChannelIds[0] ?? null;
    const primaryOrgMask = primaryOrgId ? masks.organelleLabels[primaryOrgId] : null;
    const regionPixels = yPx.length > 0 ? yPx : iPx;
    let primOrgAdc = 0;
    let primOrgPx = 0;
    let primNonOrgCytoAdc = 0;
    let primNonOrgCytoPx = 0;
    if (primaryOrgMask && adcQuant) {
      for (const p of regionPixels) {
        const v = adcQuant[p];
        if (primaryOrgMask[p] > 0) {
          primOrgAdc += v;
          primOrgPx++;
        } else {
          primNonOrgCytoAdc += v;
          primNonOrgCytoPx++;
        }
      }
    }
    const primNonOrgIntraAdc = Math.max(0, adcIntraInt - primOrgAdc);
    const primEntry = primaryOrgId ? perOrganelle[primaryOrgId] : undefined;

    // Channel stats per cell
    const channelStats: Record<string, IntensityStats> = {};
    for (const ch of channels) {
      const plane = quantPlanes[ch.id];
      if (!plane) continue;
      const vals = allCellSet.map((p) => plane[p]);
      channelStats[ch.id] = computeIntensityStats(vals, pixelSizeUm, 0);
    }

    rows.push({
      cellId: cid,
      datasetId,
      well,
      field,
      touchesBorder: cell.touchesBorder,
      excludedByQc: excludedCellIds?.has(cid) ?? false,
      cellAreaPx: allCellSet.length,
      cellAreaUm2: pxAreaUm2 ? allCellSet.length * pxAreaUm2 : null,
      nucleusAreaPx: nPx.length,
      membraneAreaPx: mPx.length,
      intracellularAreaPx: iPx.length,
      cytoplasmAreaPx: yPx.length,
      adcWholeCellRaw,
      adcWholeCellIntegrated: adcWholeCellInt,
      adcWholeCellMean: allCellSet.length > 0 ? adcWholeCellInt / allCellSet.length : 0,
      adcMembraneIntegrated: adcMemInt,
      adcMembraneMean: mPx.length > 0 ? adcMemInt / mPx.length : 0,
      adcIntracellularIntegrated: adcIntraInt,
      adcIntracellularMean: iPx.length > 0 ? adcIntraInt / iPx.length : 0,
      adcCytoplasmIntegrated: adcCytoInt,
      adcNuclearIntegrated: adcNucInt,
      adcPunctateIntegrated: adcPunctateInt,
      adcDiffuseIntegrated: adcDiffuseInt,
      adcOrganelleIntegrated: primOrgAdc,
      adcNonOrganelleIntracellularIntegrated: primNonOrgIntraAdc,
      adcMeanInsideOrganelle: primOrgPx > 0 ? primOrgAdc / primOrgPx : null,
      adcMeanOutsideOrganelle: primNonOrgCytoPx > 0 ? primNonOrgCytoAdc / primNonOrgCytoPx : null,
      apparentInternalizationFraction: safeRatio(
        adcIntraInt,
        adcWholeCellInt,
        lod,
        'Apparent internalization fraction'
      ),
      organelleDeliveryFraction:
        primEntry?.organelleDeliveryFraction ??
        safeRatio(primOrgAdc, adcWholeCellInt, lod, 'Organelle delivery fraction'),
      traffickingEfficiency:
        primEntry?.traffickingEfficiency ??
        safeRatio(primOrgAdc, adcIntraInt, lod, 'Trafficking efficiency'),
      membraneToTotalRatio: safeRatio(adcMemInt, adcWholeCellInt, lod, 'Membrane / Total ADC'),
      intracellularToMembraneRatio: safeRatio(adcIntraInt, adcMemInt, lod, 'Intracellular / Membrane ADC'),
      cytoplasmToTotalRatio: safeRatio(adcCytoInt, adcWholeCellInt, lod, 'Cytoplasm / Total ADC'),
      nuclearToTotalRatio: safeRatio(adcNucInt, adcWholeCellInt, lod, 'Nuclear / Total ADC'),
      organelleToCytoplasmRatio: safeRatio(primOrgAdc, adcCytoInt, lod, 'Organelle / Cytoplasm ADC'),
      organelleToMembraneRatio: safeRatio(primOrgAdc, adcMemInt, lod, 'Organelle / Membrane ADC'),
      organelleToNonOrganelleRatio: safeRatio(
        primOrgAdc,
        primNonOrgIntraAdc,
        lod,
        'Organelle / Non-organelle intracellular ADC'
      ),
      punctateToTotalRatio: safeRatio(adcPunctateInt, adcWholeCellInt, lod, 'Punctate / Total ADC'),
      diffuseToTotalRatio: safeRatio(adcDiffuseInt, adcWholeCellInt, lod, 'Diffuse / Total ADC'),
      adcPunctaCount: (adcPunctaByCell.get(cid) ?? []).length,
      organelleCount: primEntry?.organelleCount ?? 0,
      organelleAreaPx: primOrgPx,
      organelleAreaFraction:
        primEntry?.organelleAreaFraction ?? safeRatio(primOrgPx, regionPixels.length, 0, 'Organelle area fraction'),
      intensityEnrichment:
        primEntry?.intensityEnrichment ??
        { value: null, numerator: 0, denominator: 0, warning: 'No organelle channel assigned' },
      occupancyAdjustedEnrichment:
        primEntry?.occupancyAdjustedEnrichment ??
        { value: null, numerator: 0, denominator: 0, warning: 'No organelle channel assigned' },
      perOrganelle,
      channelStats,
    });
  }

  return rows;
}
