import { zipSync, strToU8 } from 'fflate';
import type {
  AnalysisResultsBundle,
  DoseResponseFitResult,
  KineticFitResult,
  MicroscopyDataset,
  PlateMapConfig,
  WellSummaryRow,
} from '../types';
import { SCIENTIFIC_LIMITATIONS_DISCLOSURES } from '../quantification/qcEngine';
import { encodeMultiPageTiff } from '../importers/tiffCodec';

function escapeCsvCell(v: unknown): string {
  if (v === null || v === undefined) return '';
  const s = String(v);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function rowsToCsv(headers: string[], rows: Array<Array<string | number | boolean | null | undefined>>): string {
  const lines = [headers.map(escapeCsvCell).join(',')];
  for (const row of rows) {
    lines.push(row.map(escapeCsvCell).join(','));
  }
  return lines.join('\n');
}

export function exportCellQuantificationCsv(bundle: AnalysisResultsBundle): string {
  const headers = [
    'cell_id',
    'dataset_id',
    'well',
    'field',
    'touches_border',
    'excluded_by_qc',
    'cell_area_px',
    'cell_area_um2',
    'nucleus_area_px',
    'membrane_area_px',
    'intracellular_area_px',
    'cytoplasm_area_px',
    'adc_whole_cell_raw',
    'adc_whole_cell_integrated',
    'adc_whole_cell_mean',
    'adc_membrane_integrated',
    'adc_intracellular_integrated',
    'adc_cytoplasm_integrated',
    'adc_nuclear_integrated',
    'adc_organelle_integrated',
    'adc_non_organelle_intracellular_integrated',
    'adc_punctate_integrated',
    'adc_diffuse_integrated',
    'apparent_internalization_fraction',
    'organelle_delivery_fraction',
    'trafficking_efficiency',
    'membrane_to_total_ratio',
    'intracellular_to_membrane_ratio',
    'punctate_to_total_ratio',
    'diffuse_to_total_ratio',
    'adc_puncta_count',
    'organelle_count',
    'organelle_area_fraction',
    'intensity_enrichment',
    'occupancy_adjusted_enrichment',
  ];
  const rows = bundle.cellRows.map((r) => [
    r.cellId,
    r.datasetId,
    r.well,
    r.field,
    r.touchesBorder,
    r.excludedByQc,
    r.cellAreaPx,
    r.cellAreaUm2,
    r.nucleusAreaPx,
    r.membraneAreaPx,
    r.intracellularAreaPx,
    r.cytoplasmAreaPx,
    r.adcWholeCellRaw,
    r.adcWholeCellIntegrated,
    r.adcWholeCellMean,
    r.adcMembraneIntegrated,
    r.adcIntracellularIntegrated,
    r.adcCytoplasmIntegrated,
    r.adcNuclearIntegrated,
    r.adcOrganelleIntegrated,
    r.adcNonOrganelleIntracellularIntegrated,
    r.adcPunctateIntegrated,
    r.adcDiffuseIntegrated,
    r.apparentInternalizationFraction.value,
    r.organelleDeliveryFraction.value,
    r.traffickingEfficiency.value,
    r.membraneToTotalRatio.value,
    r.intracellularToMembraneRatio.value,
    r.punctateToTotalRatio.value,
    r.diffuseToTotalRatio.value,
    r.adcPunctaCount,
    r.organelleCount,
    r.organelleAreaFraction.value,
    r.intensityEnrichment.value,
    r.occupancyAdjustedEnrichment.value,
  ]);
  return rowsToCsv(headers, rows);
}

export function exportObjectAssociationsCsv(bundle: AnalysisResultsBundle): string {
  const headers = [
    'adc_punctum_id',
    'cell_id',
    'organelle_channel_id',
    'organelle_label',
    'associated_organelle_ids',
    'centroid_in_organelle',
    'intersection_area_px',
    'adc_overlap_fraction',
    'organelle_overlap_fraction',
    'iou',
    'dice',
    'centroid_to_centroid_dist_um',
    'centroid_to_surface_dist_um',
    'min_boundary_dist_um',
    'associated_by_centroid',
    'associated_by_overlap',
    'proximate_by_distance',
    'associated_overall',
    'explanation',
  ];
  const rows: Array<Array<string | number | boolean | null>> = [];
  for (const summary of Object.values(bundle.objectColocByOrganelle)) {
    for (const a of summary.associations) {
      rows.push([
        a.adcPunctumId,
        a.cellId,
        a.organelleChannelId,
        a.organelleLabel,
        a.associatedOrganelleIds.join(';'),
        a.centroidInOrganelle,
        a.intersectionAreaPx,
        a.adcOverlapFraction,
        a.organelleOverlapFraction,
        a.iou,
        a.dice,
        a.centroidToCentroidDistUm,
        a.centroidToSurfaceDistUm,
        a.minBoundaryDistUm,
        a.isAssociatedByCentroid,
        a.isAssociatedByOverlap,
        a.isAssociatedByDistance,
        a.isAssociatedOverall,
        a.explanation,
      ]);
    }
  }
  return rowsToCsv(headers, rows);
}

// ---------------------------------------------------------------------------
// Zero-Vulnerability OOXML Multi-Worksheet .xlsx Generator (all 15 worksheets)
// ---------------------------------------------------------------------------

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function colIndexToLetter(col: number): string {
  let letter = '';
  let c = col + 1;
  while (c > 0) {
    const rem = (c - 1) % 26;
    letter = String.fromCharCode(65 + rem) + letter;
    c = Math.floor((c - 1) / 26);
  }
  return letter;
}

interface SheetDef {
  name: string;
  headers: string[];
  rows: Array<Array<string | number | boolean | null | undefined>>;
}

function buildWorksheetXml(sheet: SheetDef): string {
  const MAX_EXCEL_ROWS = 1048570;
  const allRows: Array<Array<string | number | boolean | null | undefined>> = [
    sheet.headers,
    ...sheet.rows.slice(0, MAX_EXCEL_ROWS),
  ];

  const rowXmlParts: string[] = [];
  for (let r = 0; r < allRows.length; r++) {
    const row = allRows[r];
    const cells: string[] = [];
    for (let c = 0; c < row.length; c++) {
      const val = row[c];
      if (val === null || val === undefined || val === '') continue;
      const ref = `${colIndexToLetter(c)}${r + 1}`;
      if (typeof val === 'number' && Number.isFinite(val)) {
        cells.push(`<c r="${ref}"><v>${val}</v></c>`);
      } else if (typeof val === 'boolean') {
        cells.push(`<c r="${ref}" t="b"><v>${val ? 1 : 0}</v></c>`);
      } else {
        cells.push(`<c r="${ref}" t="inlineStr"><is><t>${escapeXml(String(val))}</t></is></c>`);
      }
    }
    rowXmlParts.push(`<row r="${r + 1}">${cells.join('')}</row>`);
  }

  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<sheetData>${rowXmlParts.join('')}</sheetData>
</worksheet>`;
}

/**
 * Generate a standards-compliant 15-worksheet Excel (.xlsx) scientific report (Section 25).
 */
export function buildComprehensiveExcelReport(options: {
  dataset: MicroscopyDataset;
  bundle: AnalysisResultsBundle;
  plateMap: PlateMapConfig;
  wellSummaries: WellSummaryRow[];
  doseResponseFits: DoseResponseFitResult[];
  kineticFits: KineticFitResult[];
  parametersSummary: Record<string, unknown>;
}): Uint8Array {
  const { dataset, bundle, plateMap, wellSummaries, doseResponseFits, kineticFits, parametersSummary } = options;

  const sheets: SheetDef[] = [
    {
      name: '1_Experiment_Summary',
      headers: ['Field', 'Value'],
      rows: [
        ['Application', 'ADC Trafficking Studio v0.1.0 — Colocalization Foundation (Research Use Only)'],
        ['Generated At', bundle.timestamp],
        ['Dataset Name', dataset.name],
        ['Dataset SHA-256', dataset.metadata.sha256],
        ['Dimensions (W x H x Z x T x C)', `${dataset.width} x ${dataset.height} x ${dataset.sizeZ} x ${dataset.sizeT} x ${dataset.sizeC}`],
        ['Representation Mode', bundle.representationMode],
        ['Pixel Size (um/px)', dataset.metadata.pixelSizeUm ?? 'Uncalibrated'],
        ['Bit Depth', dataset.metadata.bitDepth],
        ['Segmented Cells', bundle.cells.length],
        ['Detected ADC Puncta', bundle.adcPuncta.length],
        ['Analysis Elapsed (ms)', Number(bundle.elapsedMs.toFixed(1))],
      ],
    },
    {
      name: '2_Plate_Map',
      headers: ['Well', 'CellLine', 'Compound', 'ADC_ID', 'Concentration', 'Unit', 'TimeMin', 'BioRep', 'TechRep', 'ControlType'],
      rows: Object.values(plateMap.wells)
        .filter((w) => w.controlType !== 'empty')
        .map((w) => [
          w.well,
          w.cellLine,
          w.compound,
          w.adcId,
          w.concentration,
          w.concentrationUnit,
          w.treatmentDurationMin,
          w.biologicalReplicate,
          w.technicalReplicate,
          w.controlType,
        ]),
    },
    {
      name: '3_Single_Cell_Quant',
      headers: [
        'CellID', 'Well', 'Field', 'Border', 'QC_Excluded', 'Area_um2', 'ADC_WholeCell_Raw', 'ADC_WholeCell_Corr',
        'ADC_Membrane', 'ADC_Intracellular', 'ADC_Cytoplasm', 'ADC_Nuclear', 'ADC_Organelle', 'ADC_Punctate', 'ADC_Diffuse',
        'Apparent_Internalization_Frac', 'Organelle_Delivery_Frac', 'Trafficking_Efficiency',
        'Intensity_Enrichment', 'Occupancy_Enrichment', 'ADC_Puncta_Count', 'Organelle_Count',
      ],
      rows: bundle.cellRows.map((c) => [
        c.cellId, c.well, c.field, c.touchesBorder, c.excludedByQc, c.cellAreaUm2,
        c.adcWholeCellRaw, c.adcWholeCellIntegrated, c.adcMembraneIntegrated, c.adcIntracellularIntegrated,
        c.adcCytoplasmIntegrated, c.adcNuclearIntegrated, c.adcOrganelleIntegrated,
        c.adcPunctateIntegrated, c.adcDiffuseIntegrated,
        c.apparentInternalizationFraction.value, c.organelleDeliveryFraction.value, c.traffickingEfficiency.value,
        c.intensityEnrichment.value, c.occupancyAdjustedEnrichment.value, c.adcPunctaCount, c.organelleCount,
      ]),
    },
    {
      name: '4_ADC_Puncta',
      headers: ['PunctumID', 'CellID', 'CentroidX', 'CentroidY', 'Area_px', 'Area_um2', 'MeanInt', 'IntegratedInt', 'MaxInt', 'SBR', 'Circularity', 'Eccentricity', 'UnresolvedCluster'],
      rows: bundle.adcPuncta.map((p) => [
        p.id, p.cellId, p.centroidX, p.centroidY, p.areaPx, p.areaUm2, p.meanIntensity,
        p.integratedIntensity, p.maxIntensity, p.sbr, p.circularity, p.eccentricity, p.isUnresolvedCluster,
      ]),
    },
    {
      name: '5_Organelle_Objects',
      headers: ['OrganelleID', 'ChannelID', 'Compartment', 'CellID', 'CentroidX', 'CentroidY', 'Area_px', 'Area_um2', 'MeanInt', 'IntegratedInt', 'SBR', 'Circularity', 'UnresolvedCluster'],
      rows: Object.values(bundle.organellesByChannel)
        .flat()
        .map((o) => [
          o.id, o.channelId, o.compartmentLabel ?? '', o.cellId, o.centroidX, o.centroidY,
          o.areaPx, o.areaUm2, o.meanIntensity, o.integratedIntensity, o.sbr, o.circularity, o.isUnresolvedCluster,
        ]),
    },
    {
      name: '6_Object_Associations',
      headers: ['ADC_PunctumID', 'CellID', 'Organelle', 'AssociatedOrgIDs', 'CentroidInOrg', 'OverlapFrac', 'IoU', 'Dice', 'MinBoundaryDist_um', 'Associated', 'Explanation'],
      rows: Object.values(bundle.objectColocByOrganelle)
        .flatMap((s) => s.associations)
        .map((a) => [
          a.adcPunctumId, a.cellId, a.organelleLabel, a.associatedOrganelleIds.join(';'),
          a.centroidInOrganelle, a.adcOverlapFraction, a.iou, a.dice,
          a.minBoundaryDistUm, a.isAssociatedOverall, a.explanation,
        ]),
    },
    {
      name: '7_Pixel_Colocalization',
      headers: ['ChannelA', 'ChannelB', 'ROI', 'ThresholdMethod', 'T_A', 'T_B', 'Pearson_r', 'Spearman_rho', 'MOC', 'Manders_M1', 'Manders_M2', 'Li_ICQ', 'Jaccard', 'Dice', 'Convention'],
      rows: Object.values(bundle.pixelColocByOrganelle).map((p) => [
        p.channelAName, p.channelBName, p.roiType, p.thresholdMethod, p.thresholdA, p.thresholdB,
        p.pearsonR, p.spearmanRho, p.mandersOverlapCoeff, p.mandersM1.value, p.mandersM2.value,
        p.liIcq, p.jaccardIndex, p.diceCoefficient, p.thresholdConvention,
      ]),
    },
    {
      name: '8_Compartment_Dist',
      headers: ['CellID', 'Membrane_to_Total', 'Intracellular_to_Total', 'Cytoplasm_to_Total', 'Nuclear_to_Total', 'Organelle_to_Total', 'Organelle_to_Intra', 'Punctate_to_Total', 'Diffuse_to_Total'],
      rows: bundle.cellRows.map((c) => [
        c.cellId, c.membraneToTotalRatio.value, c.apparentInternalizationFraction.value,
        c.cytoplasmToTotalRatio.value, c.nuclearToTotalRatio.value, c.organelleDeliveryFraction.value,
        c.traffickingEfficiency.value, c.punctateToTotalRatio.value, c.diffuseToTotalRatio.value,
      ]),
    },
    {
      name: '9_Spatial_Analysis',
      headers: ['PunctumID', 'CellID', 'DistMembrane_um', 'DistNucleus_um', 'DistNearestOrg_um', 'DistNearestADC_um', 'NormalizedRadialPos'],
      rows: bundle.spatialAnalysis.punctaDistances.map((d) => [
        d.punctumId, d.cellId, d.distToMembraneUm, d.distToNucleusUm,
        d.distToNearestOrganelleUm, d.distToNearestAdcPunctumUm, d.normalizedRadialPos,
      ]),
    },
    {
      name: '10_Well_Summaries',
      headers: ['Well', 'Compound', 'Conc', 'Unit', 'TimeMin', 'BioRep', 'Cells', 'Weighting', 'Mean_IntFrac', 'Mean_OrgDeliv', 'Mean_TraffEff', 'Mean_Enrich', 'Mean_Pearson', 'Mean_M1', 'Mean_PunctaAssocPct'],
      rows: wellSummaries.map((w) => [
        w.well, w.metadata.compound, w.metadata.concentration, w.metadata.concentrationUnit,
        w.metadata.treatmentDurationMin, w.metadata.biologicalReplicate, w.cellCount, w.weightingMode,
        w.meanInternalizationFraction, w.meanOrganelleDeliveryFraction, w.meanTraffickingEfficiency,
        w.meanIntensityEnrichment, w.meanPearsonR, w.meanMandersM1, w.meanPctPunctaAssociated,
      ]),
    },
    {
      name: '11_Pharmacology',
      headers: ['Group', 'Endpoint', 'Model', 'Direction', 'Converged', 'Relative_EC50_IC50', 'HillSlope', 'Bottom', 'Top', 'Emax', 'AUC_LogC', 'R2', 'RMSE', 'ExtrapolatedAbsPotency'],
      rows: doseResponseFits.map((f) => [
        f.groupLabel, f.endpoint, f.model, f.direction, f.converged, f.relativeEc50,
        f.hillSlope, f.bottom, f.top, f.emax, f.aucLogConc, f.rSquared, f.rmse, f.absolutePotencyExtrapolated,
      ]),
    },
    {
      name: '12_Kinetics',
      headers: ['Group', 'Design', 'Endpoint', 'Model', 'Converged', 'Rate_k_per_min', 'Apparent_tHalf_min', 'Tmax_min', 'MaxObs', 'AUC', 'R2', 'RMSE'],
      rows: kineticFits.map((k) => [
        k.groupLabel, k.experimentDesign, k.endpoint, k.modelType, k.converged,
        k.rateConstantPerMin, k.apparentHalfTimeMin, k.tMaxObservedMin, k.maxObservedValue,
        k.traffickingAuc, k.rSquared, k.rmse,
      ]),
    },
    {
      name: '13_Quality_Control',
      headers: ['WarningID', 'Severity', 'Category', 'Well', 'AffectedCount', 'Message', 'Timestamp'],
      rows: bundle.qcWarnings.map((w) => [
        w.id, w.severity, w.category, w.well ?? '', w.affectedCount ?? '', w.message, w.timestamp,
      ]),
    },
    {
      name: '14_Analysis_Params',
      headers: ['ParameterSection', 'JSON_Configuration'],
      rows: Object.entries(parametersSummary).map(([k, v]) => [k, JSON.stringify(v)]),
    },
    {
      name: '15_Sci_Limitations',
      headers: ['Index', 'Scientific Limitation & Interpretation Boundary'],
      rows: SCIENTIFIC_LIMITATIONS_DISCLOSURES.map((msg, i) => [i + 1, msg]),
    },
  ];

  const files: Record<string, Uint8Array> = {};
  const sheetOverrides: string[] = [];
  const wbSheets: string[] = [];
  const wbRels: string[] = [];

  sheets.forEach((sheet, idx) => {
    const id = idx + 1;
    const safeName = sheet.name.slice(0, 31).replace(/[\\/?*[\]:]/g, '_');
    files[`xl/worksheets/sheet${id}.xml`] = strToU8(buildWorksheetXml(sheet));
    sheetOverrides.push(
      `<Override PartName="/xl/worksheets/sheet${id}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`
    );
    wbSheets.push(`<sheet name="${escapeXml(safeName)}" sheetId="${id}" r:id="rId${id}"/>`);
    wbRels.push(
      `<Relationship Id="rId${id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet${id}.xml"/>`
    );
  });

  files['[Content_Types].xml'] = strToU8(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
${sheetOverrides.join('\n')}
</Types>`);

  files['_rels/.rels'] = strToU8(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>`);

  files['xl/workbook.xml'] = strToU8(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets>${wbSheets.join('')}</sheets>
</workbook>`);

  files['xl/_rels/workbook.xml.rels'] = strToU8(`<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
${wbRels.join('\n')}
</Relationships>`);

  return zipSync(files, { level: 6 });
}

/** Generate a self-contained HTML scientific report */
export function buildHtmlScientificReport(options: {
  dataset: MicroscopyDataset;
  bundle: AnalysisResultsBundle;
  parametersSummary: Record<string, unknown>;
}): string {
  const { dataset, bundle, parametersSummary } = options;
  const primaryPixel = Object.values(bundle.pixelColocByOrganelle)[0];
  const primaryObj = Object.values(bundle.objectColocByOrganelle)[0];
  const meanInt =
    bundle.cellRows.length > 0
      ? bundle.cellRows
          .map((c) => c.apparentInternalizationFraction.value)
          .filter((v): v is number => v !== null)
          .reduce((a, b, _, arr) => a + b / arr.length, 0)
      : null;

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ADC Trafficking Studio Report — ${escapeXml(dataset.name)}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; max-width: 1080px; margin: 24px auto; padding: 0 20px; line-height: 1.5; }
  h1, h2 { color: #0f766e; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }
  .badge { display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }
  .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }
  .card .label { font-size: 11px; text-transform: uppercase; color: #64748b; }
  .card .val { font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }
  th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
  th { background: #f1f5f9; }
  .warn { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 8px 12px; margin: 8px 0; font-size: 13px; }
  pre { background: #f1f5f9; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 11px; }
</style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h1>ADC Trafficking Studio — Scientific Analysis Report</h1>
    <span class="badge">RESEARCH USE ONLY • v${bundle.softwareVersion}</span>
  </div>
  <p><strong>Dataset:</strong> ${escapeXml(dataset.name)} | <strong>Well:</strong> ${escapeXml(dataset.metadata.well)} | <strong>Representation:</strong> ${bundle.representationMode} | <strong>SHA-256:</strong> <code>${dataset.metadata.sha256.slice(0, 16)}…</code> | <strong>Timestamp:</strong> ${bundle.timestamp}</p>

  <div class="grid">
    <div class="card"><div class="label">Segmented Cells</div><div class="val">${bundle.cells.length}</div></div>
    <div class="card"><div class="label">Mean Apparent Internalization</div><div class="val">${meanInt !== null ? (meanInt * 100).toFixed(1) + '%' : 'Undefined'}</div></div>
    <div class="card"><div class="label">Pearson r / Manders M1</div><div class="val">${primaryPixel?.pearsonR !== null && primaryPixel?.pearsonR !== undefined ? primaryPixel.pearsonR.toFixed(3) : 'N/A'} / ${primaryPixel?.mandersM1.value !== null && primaryPixel?.mandersM1.value !== undefined ? primaryPixel.mandersM1.value.toFixed(3) : 'N/A'}</div></div>
    <div class="card"><div class="label">ADC Puncta Associated</div><div class="val">${primaryObj?.pctAdcPunctaAssociated.value !== null && primaryObj?.pctAdcPunctaAssociated.value !== undefined ? primaryObj.pctAdcPunctaAssociated.value.toFixed(1) + '%' : 'N/A'}</div></div>
  </div>

  <h2>Single-Cell Trafficking Summary (n = ${bundle.cellRows.length})</h2>
  <table>
    <thead><tr><th>Cell ID</th><th>Area (µm²)</th><th>Whole-Cell ADC</th><th>Apparent Int. Frac</th><th>Organelle Delivery</th><th>Trafficking Eff.</th><th>Intensity Enrich.</th><th>Occupancy Enrich.</th><th>ADC Puncta</th></tr></thead>
    <tbody>
      ${bundle.cellRows
        .map(
          (c) => `<tr>
          <td>${c.cellId}</td>
          <td>${c.cellAreaUm2?.toFixed(1) ?? 'N/A'}</td>
          <td>${c.adcWholeCellIntegrated.toFixed(0)}</td>
          <td>${c.apparentInternalizationFraction.value !== null ? (c.apparentInternalizationFraction.value * 100).toFixed(1) + '%' : 'Undefined'}</td>
          <td>${c.organelleDeliveryFraction.value !== null ? (c.organelleDeliveryFraction.value * 100).toFixed(1) + '%' : 'Undefined'}</td>
          <td>${c.traffickingEfficiency.value !== null ? (c.traffickingEfficiency.value * 100).toFixed(1) + '%' : 'Undefined'}</td>
          <td>${c.intensityEnrichment.value !== null ? c.intensityEnrichment.value.toFixed(2) + 'x' : 'Undefined'}</td>
          <td>${c.occupancyAdjustedEnrichment.value !== null ? c.occupancyAdjustedEnrichment.value.toFixed(2) + 'x' : 'Undefined'}</td>
          <td>${c.adcPunctaCount}</td>
        </tr>`
        )
        .join('')}
    </tbody>
  </table>

  <h2>Quality Control Audit (${bundle.qcWarnings.length} item(s))</h2>
  ${bundle.qcWarnings.length === 0 ? '<p>No automated QC warnings triggered.</p>' : bundle.qcWarnings.map((w) => `<div class="warn"><strong>[${w.severity.toUpperCase()} / ${w.category}]</strong> ${escapeXml(w.message)}</div>`).join('')}

  <h2>Scientific Limitations &amp; Interpretation Boundaries</h2>
  <ul>${SCIENTIFIC_LIMITATIONS_DISCLOSURES.map((d) => `<li>${escapeXml(d)}</li>`).join('')}</ul>

  <h2>Recorded Analysis Parameters</h2>
  <pre>${escapeXml(JSON.stringify(parametersSummary, null, 2))}</pre>
</body>
</html>`;
}

/** Export a labeled integer mask as a native 16-bit TIFF ArrayBuffer */
export function exportLabeledMaskTiff(labels: Int32Array, width: number, height: number, description: string): ArrayBuffer {
  const u16 = new Uint16Array(labels.length);
  for (let i = 0; i < labels.length; i++) {
    u16[i] = Math.max(0, Math.min(65535, labels[i]));
  }
  return encodeMultiPageTiff([{ width, height, data: u16 }], description);
}

/** Browser helper to trigger file download without any server roundtrip */
export function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
