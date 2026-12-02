import type {
  CellQuantificationRow,
  DetectedObject,
  MicroscopyDataset,
  PixelColocalizationResult,
  QcWarning,
  TypedPixelArray,
} from '../types';

export const SCIENTIFIC_LIMITATIONS_DISCLOSURES: string[] = [
  'Research Use Only: ADC Trafficking Studio is intended exclusively for research analysis and is not validated for clinical diagnostics.',
  'Colocalization ≠ Interaction or Payload Release: Fluorescence overlap does not prove direct molecular binding, luminal organelle entry, intact ADC delivery, or cytotoxic payload release.',
  'LysoTracker Acidic-Compartment Caveat: LysoTracker labels acidic organelles (late endosomes, lysosomes, autolysosomes) depending on luminal pH; do not assume every LysoTracker+ structure is a mature lysosome.',
  'Membrane Dye Internalization Caveat: Plasma membrane markers (e.g., CellBrite, WGA) can internalize during live-cell incubation; membrane band masking alone cannot distinguish surface-bound from sub-cortical ADC with absolute certainty.',
  'Fluorophore Environment Sensitivity: ADC fluorophore brightness may vary with endolysosomal pH, proteolytic cleavage, or quenching; fluorescence loss does not prove ADC degradation.',
  'Projection & Optical Resolution Limits: Maximum-intensity projections (MIP) can create false 2D colocalization between objects separated along Z. Optical diffraction limits resolution of tightly clustered puncta (~200–300 nm lateral, ~500–800 nm axial).',
];

/**
 * Automatic Scientific Quality Control Engine (Section 23).
 * Never silently removes data: generates structured warnings and preserves full audit trail.
 */
export function runAutomaticQcChecks(options: {
  dataset: MicroscopyDataset;
  rawPlanes: Record<string, TypedPixelArray>;
  estimatedBackgrounds: Record<string, number>;
  cells: DetectedObject[];
  adcPuncta: DetectedObject[];
  organellesByChannel: Record<string, DetectedObject[]>;
  cellRows: CellQuantificationRow[];
  pixelColocByOrganelle: Record<string, PixelColocalizationResult>;
}): QcWarning[] {
  const {
    dataset,
    rawPlanes,
    estimatedBackgrounds,
    cells,
    adcPuncta,
    organellesByChannel,
    cellRows,
    pixelColocByOrganelle,
  } = options;

  const warnings: QcWarning[] = [];
  const now = new Date().toISOString();
  let seq = 1;
  const push = (
    severity: QcWarning['severity'],
    category: QcWarning['category'],
    message: string,
    affectedCount?: number
  ) => {
    warnings.push({
      id: `qc_${dataset.id}_${seq++}`,
      severity,
      category,
      message,
      datasetId: dataset.id,
      well: dataset.metadata.well,
      affectedCount,
      timestamp: now,
    });
  };

  // 1. Non-quantitative format qualification (e.g. 8-bit JPEG)
  if (!dataset.metadata.isQuantitativelyQualified && dataset.metadata.qualificationWarning) {
    push('warning', 'segmentation', dataset.metadata.qualificationWarning);
  }

  // 2. Missing spatial calibration
  if (dataset.metadata.pixelSizeUm === null || dataset.metadata.pixelSizeUm <= 0) {
    push(
      'warning',
      'missing_calibration',
      'Missing physical pixel-size calibration (µm/px). Physical areas and distances use an uncalibrated fallback (0.325 µm/px) until calibration is confirmed.'
    );
  }

  // 3. Projection caveat for Z-stacks analyzed via MIP
  if (dataset.sizeZ > 1 && dataset.representationMode === 'mip') {
    push(
      'warning',
      'scientific_caveat',
      `3D Z-stack (${dataset.sizeZ} planes) is currently analyzed as a 2D Maximum-Intensity Projection (MIP). Objects separated along Z may exhibit projection-induced false colocalization; switch to Full 3D analysis to verify volumetric overlap.`
    );
  }

  // 4. Missing biological roles
  const hasNuc = dataset.channels.some((c) => c.role === 'nucleus');
  const hasMem = dataset.channels.some((c) => c.role === 'membrane');
  const hasAdc = dataset.channels.some((c) => c.role === 'adc');
  const hasOrg = dataset.channels.some((c) => c.role === 'organelle');
  if (!hasNuc) push('error', 'missing_channel', 'No channel assigned to Nucleus role (Hoechst/DAPI).');
  if (!hasMem) push('warning', 'missing_channel', 'No channel assigned to Membrane role; cell boundaries rely on nuclear Voronoi fallback.');
  if (!hasAdc) push('error', 'missing_channel', 'No channel assigned to Labeled ADC role.');
  if (!hasOrg) push('warning', 'missing_channel', 'No channel assigned to Organelle marker role.');

  // 5. Saturated pixels, insufficient fluorescence signal, high background per channel
  const satCeiling =
    dataset.metadata.bitDepth === 8
      ? 255
      : dataset.metadata.bitDepth === 12
        ? 4095
        : dataset.metadata.bitDepth === 16
          ? 65535
          : Infinity;

  for (const ch of dataset.channels) {
    const raw = rawPlanes[ch.id];
    if (!raw) continue;
    let satCount = 0;
    let maxVal = -Infinity;
    let minVal = Infinity;
    for (let i = 0; i < raw.length; i++) {
      const v = raw[i];
      if (v >= satCeiling) satCount++;
      if (v > maxVal) maxVal = v;
      if (v < minVal) minVal = v;
    }
    const satPct = (satCount / raw.length) * 100;
    if (satPct > 0.1) {
      push(
        'warning',
        'saturation',
        `Channel "${ch.name}" has ${satCount.toLocaleString()} saturated pixels (${satPct.toFixed(2)}% at ceiling ${satCeiling}). Saturated intensities distort ratios and Manders/Pearson values.`,
        satCount
      );
    }
    if (maxVal - minVal < 1e-6) {
      push('error', 'low_signal', `Channel "${ch.name}" is completely flat/empty (constant value ${minVal}).`);
    } else if (dataset.metadata.bitDepth >= 12 && maxVal < 250) {
      push('warning', 'low_signal', `Channel "${ch.name}" exhibits very low peak signal (max = ${maxVal.toFixed(0)} in ${dataset.metadata.bitDepth}-bit range).`);
    }

    const bg = estimatedBackgrounds[ch.id] ?? 0;
    if (maxVal > 0 && bg / maxVal > 0.45) {
      push(
        'warning',
        'high_background',
        `Channel "${ch.name}" has elevated background (${bg.toFixed(1)}, ${((bg / maxVal) * 100).toFixed(0)}% of peak signal).`
      );
    }
  }

  // 6. Low cell count & border-touching cells
  if (cells.length === 0) {
    push('error', 'segmentation', 'Zero cells segmented. Verify channel roles, preprocessing, and segmentation thresholds.');
  } else if (cells.length < 3) {
    push('warning', 'low_count', `Low cell count (${cells.length} cells) in field; population statistics may be noisy.`, cells.length);
  }

  const borderCells = cells.filter((c) => c.touchesBorder).length;
  if (borderCells > 0) {
    push(
      'info',
      'border_cells',
      `${borderCells} of ${cells.length} segmented cells touch the image border (partial cell geometry may bias compartment fractions).`,
      borderCells
    );
  }

  // 7. Unassigned puncta
  const unassignedPuncta = adcPuncta.filter((p) => p.cellId === null).length;
  if (unassignedPuncta > 0) {
    push(
      'warning',
      'unassigned_puncta',
      `${unassignedPuncta} of ${adcPuncta.length} detected ADC puncta fall outside segmented cell masks (possible debris, extracellular precipitate, or under-segmented cell boundaries).`,
      unassignedPuncta
    );
  }

  // 8. Unresolved clusters
  const adcClusters = adcPuncta.filter((p) => p.isUnresolvedCluster).length;
  const orgClusters = Object.values(organellesByChannel)
    .flat()
    .filter((o) => o.isUnresolvedCluster).length;
  if (adcClusters > 0 || orgClusters > 0) {
    push(
      'info',
      'unresolved_clusters',
      `Detected ${adcClusters} ADC and ${orgClusters} organelle objects flagged as potential unresolved multi-object clusters exceeding single-spot size/circularity criteria.`,
      adcClusters + orgClusters
    );
  }

  // 9. Excessive organelle-mask occupancy (>50% of cytoplasm)
  const highOccCells = cellRows.filter((c) => (c.organelleAreaFraction.value ?? 0) > 0.5).length;
  if (highOccCells > 0) {
    push(
      'warning',
      'excessive_occupancy',
      `${highOccCells} cell(s) have organelle mask occupancy > 50% of cytoplasm; high occupancy can inflate non-specific overlap. Review occupancy-adjusted enrichment and organelle threshold.`,
      highOccCells
    );
  }

  // 10. Undefined colocalization or ratio metrics
  const undefRatioCells = cellRows.filter(
    (c) =>
      c.apparentInternalizationFraction.value === null ||
      c.organelleDeliveryFraction.value === null ||
      c.traffickingEfficiency.value === null
  ).length;
  if (undefRatioCells > 0) {
    push(
      'warning',
      'undefined_metric',
      `${undefRatioCells} cell(s) have undefined trafficking ratios due to zero or below-detection-limit denominator (preserved as Undefined, not coerced to 0).`,
      undefRatioCells
    );
  }

  for (const res of Object.values(pixelColocByOrganelle)) {
    if (res.pearsonR === null || res.mandersM1.value === null || res.mandersM2.value === null) {
      push(
        'warning',
        'undefined_metric',
        `Undefined pixel colocalization metric for ${res.channelAName} vs ${res.channelBName}: ${res.pearsonWarning ?? res.mandersM1.warning ?? res.mandersM2.warning ?? 'zero variance or empty thresholded mask'}.`
      );
    }
  }

  return warnings;
}
