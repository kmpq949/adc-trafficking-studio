import type {
  ChannelConfig,
  MicroscopyDataset,
  PlateMapConfig,
  PlateWellMetadata,
  WellSummaryRow,
} from '../types';
import { createSeededRng, getDisplayPercentiles, sha256Hex } from '../utils/math';

export interface SyntheticCellSpec {
  id: number;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  nucRx: number;
  nucRy: number;
  angle: number;
}

export interface SyntheticGroundTruth {
  dataset: MicroscopyDataset;
  trueCellLabels: Int32Array;
  trueNucleusLabels: Int32Array;
  trueAdcPunctaCount: number;
  trueOrganelleCount: number;
  trueAssociatedPunctaCount: number;
  expectedInternalizationRange: [number, number];
  expectedMandersM1Range: [number, number];
}

function addGaussianSpot(
  arr: Float32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  sigma: number,
  amplitude: number
): void {
  const r = Math.ceil(sigma * 3.5);
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(width - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(height - 1, Math.ceil(cy + r));
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let y = y0; y <= y1; y++) {
    const dy2 = (y - cy) * (y - cy);
    const row = y * width;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      arr[row + x] += amplitude * Math.exp(-(dx * dx + dy2) * inv2s2);
    }
  }
}

function toUint16Clamped(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = Math.max(0, Math.min(65535, Math.round(src[i])));
  }
  return out;
}

function makeChannel(
  index: number,
  name: string,
  role: ChannelConfig['role'],
  compartmentLabel: string,
  markerPreset: string,
  color: string,
  plane: Uint16Array
): ChannelConfig {
  const range = getDisplayPercentiles(plane, 0.5, 99.8);
  return {
    id: `ch_${index}`,
    index,
    name,
    role,
    compartmentLabel,
    markerPreset,
    color,
    displayMin: range.min,
    displayMax: range.max,
    gamma: 1.0,
    visible: true,
    backgroundOffset: 0,
  };
}

/**
 * Generate a realistic 4-channel (or 5-channel multi-organelle) 16-bit synthetic ADC trafficking field
 * with known ground-truth cell, nuclear, puncta, and organelle geometry.
 */
export function generateSyntheticAdcDataset(options?: {
  scenario?: 'internalized_adc' | 'membrane_bound_4c' | 'multi_organelle_5ch' | 'zstack_projection_trap';
  width?: number;
  height?: number;
  seed?: number;
  well?: string;
  field?: number;
  timeMinutes?: number;
}): SyntheticGroundTruth {
  const scenario = options?.scenario ?? 'internalized_adc';
  const width = options?.width ?? 320;
  const height = options?.height ?? 320;
  const seed = options?.seed ?? 42;
  const rng = createSeededRng(seed);
  const pixelSizeUm = 0.325; // 20x / 40x high-content imaging typical calibration

  const n = width * height;
  const hoechst = new Float32Array(n);
  const membrane = new Float32Array(n);
  const adc = new Float32Array(n);
  const lyso = new Float32Array(n);
  const eea1 = scenario === 'multi_organelle_5ch' ? new Float32Array(n) : null;

  // Baseline camera dark offset + low read noise
  for (let i = 0; i < n; i++) {
    hoechst[i] = 180 + (rng() - 0.5) * 40;
    membrane[i] = 200 + (rng() - 0.5) * 45;
    adc[i] = 150 + (rng() - 0.5) * 35;
    lyso[i] = 160 + (rng() - 0.5) * 35;
    if (eea1) eea1[i] = 155 + (rng() - 0.5) * 35;
  }

  // Deterministic well-separated synthetic cells
  const cellCenters: Array<[number, number, number, number]> = [
    [82, 82, 34, 30],
    [224, 86, 36, 32],
    [94, 226, 38, 32],
    [232, 224, 35, 34],
    [160, 154, 33, 29],
  ];

  const trueCellLabels = new Int32Array(n);
  const trueNucleusLabels = new Int32Array(n);
  const cells: SyntheticCellSpec[] = [];

  for (let idx = 0; idx < cellCenters.length; idx++) {
    const [bx, by, rx, ry] = cellCenters[idx];
    const scaleX = width / 320;
    const scaleY = height / 320;
    const cx = bx * scaleX;
    const cy = by * scaleY;
    const crx = rx * scaleX;
    const cry = ry * scaleY;
    const nucRx = crx * 0.42;
    const nucRy = cry * 0.42;
    const angle = (rng() - 0.5) * 0.6;
    const cellId = idx + 1;
    cells.push({ id: cellId, cx, cy, rx: crx, ry: cry, nucRx, nucRy, angle });

    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const x0 = Math.max(0, Math.floor(cx - crx - 6));
    const x1 = Math.min(width - 1, Math.ceil(cx + crx + 6));
    const y0 = Math.max(0, Math.floor(cy - cry - 6));
    const y1 = Math.min(height - 1, Math.ceil(cy + cry + 6));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const xr = dx * cosA + dy * sinA;
        const yr = -dx * sinA + dy * cosA;
        const rCell = Math.sqrt((xr / crx) ** 2 + (yr / cry) ** 2);
        const rNuc = Math.sqrt((xr / nucRx) ** 2 + (yr / nucRy) ** 2);
        const p = y * width + x;

        if (rCell <= 1.0) {
          trueCellLabels[p] = cellId;
          // Cytoplasm baseline membrane stain + strong plasma membrane rim
          const rim = Math.exp(-((rCell - 0.94) ** 2) / (2 * 0.055 * 0.055));
          membrane[p] += 1100 + 8200 * rim;

          // ADC distribution depends on scenario
          if (scenario === 'membrane_bound_4c') {
            adc[p] += 420 + 11500 * rim; // Predominantly surface/membrane bound
          } else {
            adc[p] += 780 + 1650 * rim; // Diffuse cytoplasmic + modest residual membrane
          }
        }

        if (rNuc <= 1.0) {
          trueNucleusLabels[p] = cellId;
          const dome = Math.sqrt(Math.max(0, 1 - 0.65 * rNuc * rNuc));
          hoechst[p] += 14500 * dome + 1200 * (rng() - 0.5);
        }
      }
    }
  }

  let trueAdcPunctaCount = 0;
  let trueOrganelleCount = 0;
  let trueAssociatedPunctaCount = 0;

  // Place intracellular organelles and ADC puncta inside each cell's cytoplasmic ring
  for (const cell of cells) {
    const nOrganelles = scenario === 'membrane_bound_4c' ? 6 : 8;
    const orgCoords: Array<{ x: number; y: number }> = [];

    for (let k = 0; k < nOrganelles; k++) {
      const theta = (2 * Math.PI * k) / nOrganelles + (rng() - 0.5) * 0.35;
      const frac = 0.56 + rng() * 0.22; // Cytoplasmic annulus outside nucleus and inside membrane
      const ox = cell.cx + Math.cos(theta) * cell.rx * frac;
      const oy = cell.cy + Math.sin(theta) * cell.ry * frac;
      orgCoords.push({ x: ox, y: oy });
      addGaussianSpot(lyso, width, height, ox, oy, 2.0 + rng() * 0.5, 11500 + rng() * 3500);
      trueOrganelleCount++;
    }

    if (scenario === 'membrane_bound_4c') {
      // Very few internalized puncta (1 per cell)
      const oc = orgCoords[0];
      addGaussianSpot(adc, width, height, oc.x + 6, oc.y - 5, 1.5, 5500);
      trueAdcPunctaCount += 1;
    } else {
      // 6 colocalized ADC puncta overlapping acidic compartments + 3 non-overlapping cytoplasmic puncta
      for (let k = 0; k < Math.min(6, orgCoords.length); k++) {
        const oc = orgCoords[k];
        const jx = (rng() - 0.5) * 0.8;
        const jy = (rng() - 0.5) * 0.8;
        addGaussianSpot(adc, width, height, oc.x + jx, oc.y + jy, 1.7 + rng() * 0.3, 14500 + rng() * 3000);
        trueAdcPunctaCount++;
        trueAssociatedPunctaCount++;
      }
      for (let k = 0; k < 3; k++) {
        const theta = (2 * Math.PI * (k + 0.5)) / 3 + 0.4;
        const px = cell.cx + Math.cos(theta) * cell.rx * 0.72;
        const py = cell.cy + Math.sin(theta) * cell.ry * 0.72;
        addGaussianSpot(adc, width, height, px, py, 1.55, 12500 + rng() * 2000);
        trueAdcPunctaCount++;
        if (eea1) {
          // In 5-channel panel, these 3 puncta colocalize with EEA1 early endosomes!
          addGaussianSpot(eea1, width, height, px, py, 1.8, 12000 + rng() * 2000);
        }
      }
      if (eea1) {
        // Add 3 EEA1-only early endosomes without ADC
        for (let k = 0; k < 3; k++) {
          const theta = (2 * Math.PI * k) / 3 + 1.1;
          const ex = cell.cx + Math.cos(theta) * cell.rx * 0.65;
          const ey = cell.cy + Math.sin(theta) * cell.ry * 0.65;
          addGaussianSpot(eea1, width, height, ex, ey, 1.7, 10500);
        }
      }
    }
  }

  // Handle 3D Z-stack projection trap scenario:
  // ADC puncta live on Z=1, Acidic compartments live on Z=4 (identical XY, zero 3D overlap!)
  if (scenario === 'zstack_projection_trap') {
    const sizeZ = 6;
    const planes: Record<string, Uint16Array> = {};
    const nuc16 = toUint16Clamped(hoechst);
    const mem16 = toUint16Clamped(membrane);

    for (let z = 0; z < sizeZ; z++) {
      const zAdc = new Float32Array(n);
      const zLyso = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        zAdc[i] = 150 + (rng() - 0.5) * 20;
        zLyso[i] = 160 + (rng() - 0.5) * 20;
      }
      // Gaussian axial PSF along Z: ADC centered at z=1, Lyso centered at z=4
      const adcAxial = Math.exp(-((z - 1) ** 2) / (2 * 0.45 * 0.45));
      const lysoAxial = Math.exp(-((z - 4) ** 2) / (2 * 0.45 * 0.45));
      for (let i = 0; i < n; i++) {
        zAdc[i] += Math.max(0, adc[i] - 150) * adcAxial;
        zLyso[i] += Math.max(0, lyso[i] - 160) * lysoAxial;
      }
      planes[`0_0_${z}`] = nuc16;
      planes[`0_1_${z}`] = mem16;
      planes[`0_2_${z}`] = toUint16Clamped(zAdc);
      planes[`0_3_${z}`] = toUint16Clamped(zLyso);
    }

    const channels = [
      makeChannel(0, 'Hoechst 33342', 'nucleus', 'Nucleus (Hoechst)', 'Hoechst 33342', '#3b82f6', planes['0_0_2']),
      makeChannel(1, 'CellBrite Membrane', 'membrane', 'Plasma Membrane (CellBrite)', 'CellBrite', '#06b6d4', planes['0_1_2']),
      makeChannel(2, 'ADC-AF488 (Z=1)', 'adc', 'Labeled ADC', 'ADC', '#22c55e', planes['0_2_1']),
      makeChannel(3, 'LysoTracker (Z=4)', 'organelle', 'Acidic Compartments (LysoTracker)', 'LysoTracker', '#ef4444', planes['0_3_4']),
    ];

    const dataset: MicroscopyDataset = {
      id: `synth_zstack_${seed}`,
      name: 'Synthetic 3D Projection-Trap Stack (Z-Separated ADC vs Acidic)',
      width,
      height,
      sizeZ,
      sizeT: 1,
      sizeC: 4,
      channels,
      planes,
      representationMode: 'full_3d',
      activeZ: 1,
      activeT: 0,
      metadata: {
        plate: 'ValidationPlate',
        well: options?.well ?? 'D04',
        field: options?.field ?? 1,
        pixelSizeUm,
        zSpacingUm: 0.8,
        objective: '40x Water / NA 1.1 (Synthetic)',
        bitDepth: 16,
        sourceFormat: 'Synthetic 16-bit 3D Stack',
        isQuantitativelyQualified: true,
        sha256: sha256Hex(`synth_zstack_${seed}_${width}_${height}`),
      },
      groundTruthSummary: {
        trueAdcPunctaCount,
        trueOrganelleCount,
        note: 'ADC centered at Z=1, Acidic compartments centered at Z=4: MIP shows high overlap, full 3D overlap ~ 0.',
      },
    };

    return {
      dataset,
      trueCellLabels,
      trueNucleusLabels,
      trueAdcPunctaCount,
      trueOrganelleCount,
      trueAssociatedPunctaCount: 0,
      expectedInternalizationRange: [0.55, 0.95],
      expectedMandersM1Range: [0.0, 0.1],
    };
  }

  const hoechst16 = toUint16Clamped(hoechst);
  const membrane16 = toUint16Clamped(membrane);
  const adc16 = toUint16Clamped(adc);
  const lyso16 = toUint16Clamped(lyso);

  const planes: Record<string, Uint16Array> = {
    '0_0_0': hoechst16,
    '0_1_0': membrane16,
    '0_2_0': adc16,
    '0_3_0': lyso16,
  };

  const channels: ChannelConfig[] = [
    makeChannel(0, 'Hoechst 33342', 'nucleus', 'Nucleus (Hoechst)', 'Hoechst 33342', '#3b82f6', hoechst16),
    makeChannel(1, 'CellBrite Membrane', 'membrane', 'Plasma Membrane (CellBrite)', 'CellBrite', '#06b6d4', membrane16),
    makeChannel(2, 'ADC-AF488', 'adc', 'Labeled ADC', 'ADC', '#22c55e', adc16),
    makeChannel(3, 'LysoTracker Red', 'organelle', 'Acidic Compartments (LysoTracker)', 'LysoTracker', '#ef4444', lyso16),
  ];

  if (eea1) {
    const eea116 = toUint16Clamped(eea1);
    planes['0_4_0'] = eea116;
    channels.push(makeChannel(4, 'EEA1-AF647', 'organelle', 'EEA1+ Early Endosomes', 'EEA1', '#eab308', eea116));
  }

  const nameMap = {
    internalized_adc: 'Synthetic_ADC_Internalized_4ch_16bit.ome.tif',
    membrane_bound_4c: 'Synthetic_ADC_MembraneBound_4C_Control_4ch_16bit.ome.tif',
    multi_organelle_5ch: 'Synthetic_ADC_MultiOrganelle_EEA1_Lyso_5ch_16bit.ome.tif',
  };

  const dataset: MicroscopyDataset = {
    id: `synth_${scenario}_${seed}`,
    name: nameMap[scenario],
    width,
    height,
    sizeZ: 1,
    sizeT: 1,
    sizeC: channels.length,
    channels,
    planes,
    representationMode: 'single_slice',
    activeZ: 0,
    activeT: 0,
    metadata: {
      plate: 'DemoPlate96',
      well: options?.well ?? (scenario === 'membrane_bound_4c' ? 'A02' : 'A01'),
      field: options?.field ?? 1,
      timeMinutes: options?.timeMinutes ?? (scenario === 'membrane_bound_4c' ? 0 : 120),
      timePointLabel: scenario === 'membrane_bound_4c' ? '0 min (4°C)' : '120 min (37°C)',
      pixelSizeUm,
      zSpacingUm: null,
      acquisitionDate: '2026-01-15T10:00:00Z',
      objective: '40x Water / NA 1.1 (Synthetic Phantom)',
      bitDepth: 16,
      sourceFormat: 'Synthetic 16-bit OME-TIFF Phantom',
      isQuantitativelyQualified: true,
      sha256: sha256Hex(`synth_${scenario}_${seed}_${width}_${height}`),
    },
    groundTruthSummary: {
      trueCells: cells.length,
      trueAdcPunctaCount,
      trueOrganelleCount,
      trueAssociatedPunctaCount,
    },
  };

  return {
    dataset,
    trueCellLabels,
    trueNucleusLabels,
    trueAdcPunctaCount,
    trueOrganelleCount,
    trueAssociatedPunctaCount,
    expectedInternalizationRange: scenario === 'membrane_bound_4c' ? [0.1, 0.5] : [0.55, 0.95],
    expectedMandersM1Range: scenario === 'membrane_bound_4c' ? [0.0, 0.25] : [0.35, 0.95],
  };
}

/**
 * Generate a realistic synthetic 96-well high-content screening plate dataset
 * spanning 3 ADC compounds × 6 concentrations × 2 biological replicates + time-course + controls.
 */
export function generateSyntheticHcsPlateDemo(): {
  plateMap: PlateMapConfig;
  wellSummaries: WellSummaryRow[];
} {
  const rng = createSeededRng(202601);
  const wells: Record<string, PlateWellMetadata> = {};
  const wellSummaries: WellSummaryRow[] = [];

  const rows = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
  const concentrations = [0.01, 0.1, 1, 10, 100, 1000]; // nM
  const timePointsMin = [5, 15, 30, 60, 120, 240];

  const compounds = [
    { name: 'ADC-FastInt-01', ec50: 4.5, emaxInt: 0.84, emaxDeliv: 0.56, kRate: 0.025, cellLine: 'SK-BR-3 (HER2+)' },
    { name: 'ADC-ModInt-02', ec50: 32.0, emaxInt: 0.68, emaxDeliv: 0.41, kRate: 0.012, cellLine: 'SK-BR-3 (HER2+)' },
    { name: 'mAb-NonInt-03', ec50: 180.0, emaxInt: 0.28, emaxDeliv: 0.12, kRate: 0.004, cellLine: 'SK-BR-3 (HER2+)' },
  ];

  for (let r = 0; r < 8; r++) {
    for (let c = 1; c <= 12; c++) {
      const well = `${rows[r]}${String(c).padStart(2, '0')}`;
      let meta: PlateWellMetadata = {
        well,
        row: r,
        col: c - 1,
        cellLine: 'SK-BR-3 (HER2+)',
        compound: 'Empty',
        adcId: '',
        concentration: null,
        concentrationUnit: 'nM',
        treatmentDurationMin: null,
        timePointLabel: '',
        biologicalReplicate: 1,
        technicalReplicate: 1,
        controlType: 'empty',
      };

      // Rows A-F, Cols 1-6: Dose-response (3 compounds × 2 biological replicates)
      if (r < 6 && c <= 6) {
        const compIdx = Math.floor(r / 2);
        const rep = (r % 2) + 1;
        const comp = compounds[compIdx];
        const conc = concentrations[c - 1];
        meta = {
          well,
          row: r,
          col: c - 1,
          cellLine: comp.cellLine,
          compound: comp.name,
          adcId: comp.name,
          concentration: conc,
          concentrationUnit: 'nM',
          treatmentDurationMin: 120,
          timePointLabel: '120 min',
          biologicalReplicate: rep,
          technicalReplicate: 1,
          controlType: 'sample',
        };

        const hill = 1.15;
        const frac = Math.pow(conc, hill) / (Math.pow(comp.ec50, hill) + Math.pow(conc, hill));
        const noise = () => (rng() - 0.5) * 0.04;
        const intFrac = Math.max(0.08, Math.min(0.95, 0.14 + (comp.emaxInt - 0.14) * frac + noise()));
        const delivFrac = Math.max(0.02, Math.min(intFrac - 0.03, 0.04 + (comp.emaxDeliv - 0.04) * frac + noise()));
        const eff = delivFrac / intFrac;
        const cellCount = 42 + Math.floor(rng() * 18);

        wellSummaries.push({
          well,
          metadata: meta,
          fieldCount: 4,
          cellCount,
          qcExcludedCellCount: Math.floor(rng() * 3),
          qcFailureRate: 0.03 + rng() * 0.04,
          weightingMode: 'cell_weighted',
          totalAdcPuncta: Math.round(cellCount * (2 + 12 * frac)),
          totalOrganelles: Math.round(cellCount * (8 + rng() * 2)),
          meanWholeCellAdc: 1.5e5 + 2.2e6 * frac + rng() * 8e4,
          medianWholeCellAdc: 1.4e5 + 2.1e6 * frac,
          sdWholeCellAdc: 2.5e5 * (0.2 + frac),
          meanInternalizationFraction: intFrac,
          medianInternalizationFraction: intFrac - 0.01,
          sdInternalizationFraction: 0.06 + rng() * 0.03,
          p25InternalizationFraction: Math.max(0, intFrac - 0.05),
          p75InternalizationFraction: Math.min(1, intFrac + 0.05),
          meanOrganelleDeliveryFraction: delivFrac,
          meanTraffickingEfficiency: eff,
          meanIntensityEnrichment: 1.0 + 3.2 * frac + rng() * 0.25,
          meanOccupancyEnrichment: 1.0 + 2.8 * frac + rng() * 0.2,
          meanPunctaPerCell: 1.8 + 11.5 * frac + rng() * 0.8,
          meanPearsonR: 0.08 + 0.62 * frac + (rng() - 0.5) * 0.05,
          meanMandersM1: 0.1 + 0.68 * frac + (rng() - 0.5) * 0.04,
          meanMandersM2: 0.08 + 0.55 * frac + (rng() - 0.5) * 0.04,
          meanPctPunctaAssociated: Math.min(95, 14 + 66 * frac + (rng() - 0.5) * 4),
        });
      }
      // Rows A-F, Cols 7-12: Time-course kinetics at 25 nM (3 compounds × 2 replicates × 6 timepoints)
      else if (r < 6 && c >= 7) {
        const compIdx = Math.floor(r / 2);
        const rep = (r % 2) + 1;
        const comp = compounds[compIdx];
        const tMin = timePointsMin[c - 7];
        meta = {
          well,
          row: r,
          col: c - 1,
          cellLine: comp.cellLine,
          compound: comp.name,
          adcId: comp.name,
          concentration: 25,
          concentrationUnit: 'nM',
          treatmentDurationMin: tMin,
          timePointLabel: `${tMin} min`,
          biologicalReplicate: rep,
          technicalReplicate: 1,
          controlType: 'sample',
        };

        const kin = 1 - Math.exp(-comp.kRate * tMin);
        const noise = () => (rng() - 0.5) * 0.035;
        const intFrac = Math.max(0.06, Math.min(0.95, 0.1 + (comp.emaxInt - 0.1) * kin + noise()));
        const delivFrac = Math.max(0.02, Math.min(intFrac - 0.02, 0.03 + (comp.emaxDeliv - 0.03) * Math.pow(kin, 1.35) + noise()));
        const cellCount = 45 + Math.floor(rng() * 14);

        wellSummaries.push({
          well,
          metadata: meta,
          fieldCount: 4,
          cellCount,
          qcExcludedCellCount: Math.floor(rng() * 2),
          qcFailureRate: 0.02 + rng() * 0.03,
          weightingMode: 'cell_weighted',
          totalAdcPuncta: Math.round(cellCount * (1.5 + 11 * kin)),
          totalOrganelles: Math.round(cellCount * 8.5),
          meanWholeCellAdc: 4.5e5 + 1.8e6 * kin,
          medianWholeCellAdc: 4.3e5 + 1.75e6 * kin,
          sdWholeCellAdc: 2.0e5,
          meanInternalizationFraction: intFrac,
          medianInternalizationFraction: intFrac,
          sdInternalizationFraction: 0.05,
          p25InternalizationFraction: Math.max(0, intFrac - 0.04),
          p75InternalizationFraction: Math.min(1, intFrac + 0.04),
          meanOrganelleDeliveryFraction: delivFrac,
          meanTraffickingEfficiency: delivFrac / intFrac,
          meanIntensityEnrichment: 1.0 + 3.0 * kin,
          meanOccupancyEnrichment: 1.0 + 2.6 * kin,
          meanPunctaPerCell: 1.5 + 11 * kin,
          meanPearsonR: 0.06 + 0.58 * kin,
          meanMandersM1: 0.08 + 0.64 * kin,
          meanMandersM2: 0.06 + 0.52 * kin,
          meanPctPunctaAssociated: Math.min(95, 10 + 68 * kin),
        });
      }
      // Row G: Assay Controls
      else if (r === 6 && c <= 6) {
        const ctrlTypes: PlateWellMetadata['controlType'][] = [
          'no_adc',
          'no_adc',
          'nonbinding_ab',
          'nonbinding_ab',
          'surface_ref',
          'internalization_ref',
        ];
        const ctrlNames = ['No ADC Control', 'No ADC Control', 'Isotype IgG', 'Isotype IgG', '4°C Surface Ref', '37°C Internalization Ref'];
        const ct = ctrlTypes[c - 1];
        meta = {
          well,
          row: r,
          col: c - 1,
          cellLine: 'SK-BR-3 (HER2+)',
          compound: ctrlNames[c - 1],
          adcId: ct,
          concentration: ct === 'no_adc' ? 0 : 25,
          concentrationUnit: 'nM',
          treatmentDurationMin: 120,
          timePointLabel: '120 min',
          biologicalReplicate: 1,
          technicalReplicate: (c % 2) + 1,
          controlType: ct,
        };
        const isPos = ct === 'internalization_ref';
        const isSurf = ct === 'surface_ref';
        wellSummaries.push({
          well,
          metadata: meta,
          fieldCount: 4,
          cellCount: 48,
          qcExcludedCellCount: 1,
          qcFailureRate: 0.02,
          weightingMode: 'cell_weighted',
          totalAdcPuncta: isPos ? 520 : isSurf ? 48 : 12,
          totalOrganelles: 390,
          meanWholeCellAdc: isPos ? 2.1e6 : isSurf ? 1.4e6 : 3.2e4,
          medianWholeCellAdc: isPos ? 2.0e6 : isSurf ? 1.35e6 : 3.0e4,
          sdWholeCellAdc: isPos ? 2.1e5 : 4.5e4,
          meanInternalizationFraction: isPos ? 0.85 : isSurf ? 0.18 : null,
          medianInternalizationFraction: isPos ? 0.85 : isSurf ? 0.17 : null,
          sdInternalizationFraction: 0.04,
          p25InternalizationFraction: isPos ? 0.81 : isSurf ? 0.14 : null,
          p75InternalizationFraction: isPos ? 0.89 : isSurf ? 0.22 : null,
          meanOrganelleDeliveryFraction: isPos ? 0.58 : isSurf ? 0.04 : null,
          meanTraffickingEfficiency: isPos ? 0.68 : isSurf ? 0.22 : null,
          meanIntensityEnrichment: isPos ? 3.8 : 1.05,
          meanOccupancyEnrichment: isPos ? 3.4 : 1.02,
          meanPunctaPerCell: isPos ? 10.8 : isSurf ? 1.0 : 0.25,
          meanPearsonR: isPos ? 0.68 : 0.04,
          meanMandersM1: isPos ? 0.74 : 0.05,
          meanMandersM2: isPos ? 0.61 : 0.04,
          meanPctPunctaAssociated: isPos ? 78 : 8,
        });
      }

      wells[well] = meta;
    }
  }

  return {
    plateMap: { plateId: 'DemoPlate96_ADC_Trafficking', format: 96, wells },
    wellSummaries,
  };
}
