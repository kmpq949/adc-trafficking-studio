import type {
  AnalysisResultsBundle,
  PlateMapConfig,
  PlateWellMetadata,
  WellSummaryRow,
} from '../types';
import { computePercentile, mean, sampleStd } from '../utils/math';

export function createEmptyPlateMap(plateId = 'Plate1', format: 96 | 384 = 96): PlateMapConfig {
  const numRows = format === 96 ? 8 : 16;
  const numCols = format === 96 ? 12 : 24;
  const wells: Record<string, PlateWellMetadata> = {};
  for (let r = 0; r < numRows; r++) {
    const rowChar = String.fromCharCode(65 + r);
    for (let c = 1; c <= numCols; c++) {
      const well = `${rowChar}${String(c).padStart(2, '0')}`;
      wells[well] = {
        well,
        row: r,
        col: c - 1,
        cellLine: '',
        compound: '',
        adcId: '',
        concentration: null,
        concentrationUnit: 'nM',
        treatmentDurationMin: null,
        timePointLabel: '',
        biologicalReplicate: 1,
        technicalReplicate: 1,
        controlType: 'empty',
      };
    }
  }
  return { plateId, format, wells };
}

/** Parse CSV plate map table (columns: Well, CellLine, Compound, ADC_ID, Concentration, Unit, TimeMin, BioRep, TechRep, ControlType) */
export function parsePlateMapCsv(csvText: string, format: 96 | 384 = 96): PlateMapConfig {
  const plate = createEmptyPlateMap('ImportedPlate', format);
  const lines = csvText.replace(/\r\n/g, '\n').split('\n').filter((l) => l.trim().length > 0);
  if (lines.length < 2) return plate;

  const sep = lines[0].includes('\t') ? '\t' : ',';
  const headers = lines[0].split(sep).map((h) => h.trim().toLowerCase().replace(/[^a-z0-9]/g, ''));

  const findCol = (...keys: string[]) => headers.findIndex((h) => keys.some((k) => h.includes(k)));
  const wellCol = findCol('well');
  const cellLineCol = findCol('cellline', 'model');
  const compoundCol = findCol('compound', 'treatment', 'drug');
  const adcCol = findCol('adc');
  const concCol = findCol('conc', 'dose');
  const unitCol = findCol('unit');
  const timeCol = findCol('time', 'duration');
  const bioCol = findCol('biorep', 'biological');
  const techCol = findCol('techrep', 'technical');
  const ctrlCol = findCol('control');

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(sep).map((v) => v.trim().replace(/^"|"$/g, ''));
    const rawWell = wellCol >= 0 ? cols[wellCol] : '';
    const match = rawWell.match(/^([A-P])(\d{1,2})$/i);
    if (!match) continue;
    const normWell = `${match[1].toUpperCase()}${match[2].padStart(2, '0')}`;
    const existing = plate.wells[normWell];
    if (!existing) continue;

    const concStr = concCol >= 0 ? cols[concCol] : '';
    const concNum = concStr !== '' && Number.isFinite(Number(concStr)) ? Number(concStr) : null;
    const timeStr = timeCol >= 0 ? cols[timeCol] : '';
    const timeNum = timeStr !== '' && Number.isFinite(Number(timeStr)) ? Number(timeStr) : null;
    const ctrlRaw = (ctrlCol >= 0 ? cols[ctrlCol] : '').toLowerCase();
    const validControls: PlateWellMetadata['controlType'][] = [
      'sample',
      'unstained',
      'single_channel',
      'no_adc',
      'nonbinding_ab',
      'surface_ref',
      'internalization_ref',
      'organelle_pos_ref',
      'organelle_neg_ref',
      'empty',
    ];
    const controlType = validControls.find((c) => c === ctrlRaw) ?? 'sample';

    plate.wells[normWell] = {
      ...existing,
      cellLine: cellLineCol >= 0 ? cols[cellLineCol] || existing.cellLine : existing.cellLine,
      compound: compoundCol >= 0 ? cols[compoundCol] || existing.compound : existing.compound,
      adcId: adcCol >= 0 ? cols[adcCol] || existing.adcId : existing.adcId,
      concentration: concNum,
      concentrationUnit:
        unitCol >= 0 && ['pM', 'nM', 'uM', 'ng/mL', 'ug/mL'].includes(cols[unitCol])
          ? (cols[unitCol] as PlateWellMetadata['concentrationUnit'])
          : existing.concentrationUnit,
      treatmentDurationMin: timeNum,
      timePointLabel: timeNum !== null ? `${timeNum} min` : existing.timePointLabel,
      biologicalReplicate: bioCol >= 0 && Number(cols[bioCol]) > 0 ? Number(cols[bioCol]) : 1,
      technicalReplicate: techCol >= 0 && Number(cols[techCol]) > 0 ? Number(cols[techCol]) : 1,
      controlType,
    };
  }
  return plate;
}

/**
 * Aggregate analyzed microscopy fields into well-level summaries (Section 19).
 * Defaults to `cell_weighted` (pools all eligible cells across fields in a well rather than
 * naively averaging field means with unequal cell counts).
 */
export function aggregateWellSummaries(
  bundles: AnalysisResultsBundle[],
  plateMap: PlateMapConfig,
  weightingMode: 'cell_weighted' | 'field_unweighted' = 'cell_weighted'
): WellSummaryRow[] {
  const byWell = new Map<string, AnalysisResultsBundle[]>();
  for (const b of bundles) {
    const well = b.cellRows[0]?.well ?? 'A01';
    const list = byWell.get(well) ?? [];
    list.push(b);
    byWell.set(well, list);
  }

  const summaries: WellSummaryRow[] = [];
  for (const [well, fieldBundles] of byWell.entries()) {
    const meta: PlateWellMetadata = plateMap.wells[well] ?? {
      well,
      row: Math.max(0, well.charCodeAt(0) - 65),
      col: Math.max(0, Number(well.slice(1)) - 1),
      cellLine: 'Unassigned',
      compound: 'Unassigned',
      adcId: '',
      concentration: null,
      concentrationUnit: 'nM',
      treatmentDurationMin: null,
      timePointLabel: '',
      biologicalReplicate: 1,
      technicalReplicate: 1,
      controlType: 'sample',
    };

    const allCells = fieldBundles.flatMap((b) => b.cellRows);
    const eligible = allCells.filter((c) => !c.excludedByQc);
    const qcExcluded = allCells.length - eligible.length;

    const avgOpt = (vals: Array<number | null | undefined>): number | null => {
      const valid = vals.filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
      return valid.length > 0 ? mean(valid) : null;
    };

    const aggregateMetric = (
      cellExtractor: (c: (typeof eligible)[number]) => number | null
    ): number | null => {
      if (weightingMode === 'field_unweighted') {
        const fieldMeans = fieldBundles
          .map((fb) => avgOpt(fb.cellRows.filter((c) => !c.excludedByQc).map(cellExtractor)))
          .filter((v): v is number => v !== null);
        return fieldMeans.length > 0 ? mean(fieldMeans) : null;
      }
      return avgOpt(eligible.map(cellExtractor));
    };

    const wholeAdcVals = eligible.map((c) => c.adcWholeCellIntegrated).sort((a, b) => a - b);
    const intFracVals = eligible
      .map((c) => c.apparentInternalizationFraction.value)
      .filter((v): v is number => v !== null)
      .sort((a, b) => a - b);

    const primaryPixelResults = fieldBundles
      .map((b) => Object.values(b.pixelColocByOrganelle)[0])
      .filter(Boolean);
    const primaryObjResults = fieldBundles
      .map((b) => Object.values(b.objectColocByOrganelle)[0])
      .filter(Boolean);

    summaries.push({
      well,
      metadata: meta,
      fieldCount: fieldBundles.length,
      cellCount: eligible.length,
      qcExcludedCellCount: qcExcluded,
      qcFailureRate: allCells.length > 0 ? qcExcluded / allCells.length : 0,
      weightingMode,
      totalAdcPuncta: fieldBundles.reduce((s, b) => s + b.adcPuncta.length, 0),
      totalOrganelles: fieldBundles.reduce(
        (s, b) => s + (Object.values(b.organellesByChannel)[0]?.length ?? 0),
        0
      ),
      meanWholeCellAdc: aggregateMetric((c) => c.adcWholeCellIntegrated),
      medianWholeCellAdc: wholeAdcVals.length > 0 ? computePercentile(wholeAdcVals, 50) : null,
      sdWholeCellAdc: wholeAdcVals.length > 1 ? sampleStd(wholeAdcVals) : null,
      meanInternalizationFraction: aggregateMetric((c) => c.apparentInternalizationFraction.value),
      medianInternalizationFraction: intFracVals.length > 0 ? computePercentile(intFracVals, 50) : null,
      sdInternalizationFraction: intFracVals.length > 1 ? sampleStd(intFracVals) : null,
      p25InternalizationFraction: intFracVals.length > 0 ? computePercentile(intFracVals, 25) : null,
      p75InternalizationFraction: intFracVals.length > 0 ? computePercentile(intFracVals, 75) : null,
      meanOrganelleDeliveryFraction: aggregateMetric((c) => c.organelleDeliveryFraction.value),
      meanTraffickingEfficiency: aggregateMetric((c) => c.traffickingEfficiency.value),
      meanIntensityEnrichment: aggregateMetric((c) => c.intensityEnrichment.value),
      meanOccupancyEnrichment: aggregateMetric((c) => c.occupancyAdjustedEnrichment.value),
      meanPunctaPerCell: aggregateMetric((c) => c.adcPunctaCount),
      meanPearsonR: avgOpt(primaryPixelResults.map((p) => p.pearsonR)),
      meanMandersM1: avgOpt(primaryPixelResults.map((p) => p.mandersM1.value)),
      meanMandersM2: avgOpt(primaryPixelResults.map((p) => p.mandersM2.value)),
      meanPctPunctaAssociated: avgOpt(primaryObjResults.map((o) => o.pctAdcPunctaAssociated.value)),
    });
  }

  return summaries.sort((a, b) => a.well.localeCompare(b.well));
}
