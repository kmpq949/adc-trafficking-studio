import { describe, expect, it } from 'vitest';
import { unzipSync } from 'fflate';
import { encodeMultiPageTiff, parseOmeXml, parseTiff } from '../src/importers/tiffCodec';
import { importTiffBuffer, getActiveChannelPlane, getChannelZStack, parseFilenameMetadata } from '../src/importers/datasetImporter';
import { generateSyntheticAdcDataset, generateSyntheticHcsPlateDemo } from '../src/importers/syntheticGenerator';
import {
  computePixelColocalization,
  computeVolumetricPixelColocalization3D,
} from '../src/colocalization/pixelColocalization';
import { runFullAnalysisPipeline } from '../src/workers/analysisPipeline';
import { DEFAULT_PREPROCESSING_CONFIG } from '../src/segmentation/preprocessing';
import { DEFAULT_CELL_PARAMS, DEFAULT_NUCLEAR_PARAMS } from '../src/segmentation/classicalSegmentation';
import { DEFAULT_ADC_PUNCTA_PARAMS, DEFAULT_ORGANELLE_PUNCTA_PARAMS } from '../src/spot-detection/punctaDetector';
import { DEFAULT_COMPARTMENT_PARAMS } from '../src/quantification/compartments';
import {
  createDefaultPixelClassifierConfig,
  extractMultiscaleFeatures,
  resolveAllowedClassifierChannels,
} from '../src/pixel-classifier/featureExtractor';
import {
  collectTrainingSamplesFromScribbles,
  deserializePixelClassifierModel,
  predictPixelProbabilities,
  serializePixelClassifierModel,
  trainPixelRandomForest,
} from '../src/pixel-classifier/randomForest';
import { fitTraffickingKinetics } from '../src/kinetics/kineticsEngine';
import { fitDoseResponse } from '../src/pharmacology/doseResponse';
import { buildComprehensiveExcelReport } from '../src/reporting/exporters';
import { safeRatio } from '../src/utils/math';
import type { PixelScribbleStroke } from '../src/types';

function computeBinaryDice(pred: Int32Array, truth: Int32Array): { precision: number; recall: number; f1: number; iou: number } {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < pred.length; i++) {
    const p = pred[i] > 0;
    const t = truth[i] > 0;
    if (p && t) tp++;
    else if (p && !t) fp++;
    else if (!p && t) fn++;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const iou = tp + fp + fn > 0 ? tp / (tp + fp + fn) : 0;
  return { precision, recall, f1, iou };
}

describe('1. Native Bit-Depth TIFF & OME-TIFF Codec Integrity', () => {
  it('preserves exact 16-bit unsigned and 32-bit float values and OME-XML metadata without 8-bit conversion', () => {
    const w = 16;
    const h = 16;
    const ch0 = new Uint16Array(w * h);
    const ch1 = new Uint16Array(w * h);
    for (let i = 0; i < w * h; i++) {
      ch0[i] = (i * 251) % 65535;
      ch1[i] = 4096 + i * 17;
    }
    const omeXml = `<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="Test">
    <AcquisitionDate>2026-01-15T12:00:00Z</AcquisitionDate>
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" SizeX="${w}" SizeY="${h}" SizeZ="1" SizeC="2" SizeT="1" PhysicalSizeX="0.325" PhysicalSizeXUnit="µm" PhysicalSizeY="0.325" PhysicalSizeYUnit="µm">
      <Channel ID="Channel:0" Name="Hoechst 33342"/>
      <Channel ID="Channel:1" Name="ADC-AF488"/>
    </Pixels>
  </Image>
</OME>`;

    const buf = encodeMultiPageTiff(
      [
        { width: w, height: h, data: ch0 },
        { width: w, height: h, data: ch1 },
      ],
      omeXml
    );
    const pages = parseTiff(buf);
    expect(pages).toHaveLength(2);
    expect(pages[0].bitsPerSample).toBe(16);
    expect(pages[0].data).toBeInstanceOf(Uint16Array);
    expect(Array.from(pages[0].data)).toEqual(Array.from(ch0));
    expect(Array.from(pages[1].data)).toEqual(Array.from(ch1));

    const ome = parseOmeXml(pages[0].imageDescription);
    expect(ome?.physicalSizeXUm).toBeCloseTo(0.325, 6);
    expect(ome?.channelNames).toEqual(['Hoechst 33342', 'ADC-AF488']);

    const ds = importTiffBuffer(buf, 'r02c03f01p01-ch1sk1fk1fl1.ome.tif');
    expect(ds.metadata.bitDepth).toBe(16);
    expect(ds.metadata.well).toBe('B03');
    expect(ds.metadata.field).toBe(1);
    expect(ds.metadata.pixelSizeUm).toBeCloseTo(0.325, 6);
    expect(ds.channels[0].role).toBe('nucleus');
    expect(ds.channels[1].role).toBe('adc');
  });

  it('parses Operetta and ImageXpress filename conventions accurately', () => {
    const op = parseFilenameMetadata('r04c11f03p02-ch2sk1fk1fl1.tiff');
    expect(op.well).toBe('D11');
    expect(op.field).toBe(3);
    expect(op.zPlane).toBe(1);
    expect(op.channelHint).toBe(2);

    const ix = parseFilenameMetadata('PlateA_C07_s2_w4_LysoTracker.tif');
    expect(ix.well).toBe('C07');
    expect(ix.field).toBe(2);
    expect(ix.channelHint).toBe(4);
    expect(ix.channelNameHint).toBe('LysoTracker');
  });
});

describe('2. Analytical Pixel-Based Colocalization Reference Verification', () => {
  it('matches exact analytical values for perfect colocalization, zero colocalization, and partial overlap', () => {
    const w = 10;
    const h = 10;
    const n = w * h;

    // Case A: Perfect linear colocalization (B = 2 * A)
    const aPerf = new Float32Array(n);
    const bPerf = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      aPerf[i] = i < 40 ? 100 + i * 10 : 0;
      bPerf[i] = 2 * aPerf[i];
    }
    const resPerf = computePixelColocalization({
      planeA: aPerf,
      planeB: bPerf,
      channelAName: 'ADC',
      channelBName: 'Acidic',
      width: w,
      height: h,
      pixelSizeUm: 0.5,
      config: {
        channelAId: 'a',
        channelBId: 'b',
        roiType: 'whole_image',
        thresholdMethod: 'manual',
        manualThresholdA: 50,
        manualThresholdB: 100,
        backgroundSigmaK: 2,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
    });
    expect(resPerf.pearsonR).toBeCloseTo(1.0, 6);
    expect(resPerf.spearmanRho).toBeCloseTo(1.0, 6);
    expect(resPerf.mandersOverlapCoeff).toBeCloseTo(1.0, 6);
    expect(resPerf.mandersM1.value).toBeCloseTo(1.0, 6);
    expect(resPerf.mandersM2.value).toBeCloseTo(1.0, 6);
    expect(resPerf.jaccardIndex).toBeCloseTo(1.0, 6);
    expect(resPerf.diceCoefficient).toBeCloseTo(1.0, 6);
    expect(resPerf.liIcq).toBeCloseTo(0.5, 6);

    // Case B: Completely disjoint signals (No colocalization)
    const aNone = new Float32Array(n);
    const bNone = new Float32Array(n);
    for (let i = 0; i < 30; i++) aNone[i] = 500;
    for (let i = 50; i < 80; i++) bNone[i] = 500;
    const resNone = computePixelColocalization({
      planeA: aNone,
      planeB: bNone,
      channelAName: 'ADC',
      channelBName: 'Acidic',
      width: w,
      height: h,
      pixelSizeUm: 0.5,
      config: {
        channelAId: 'a',
        channelBId: 'b',
        roiType: 'whole_image',
        thresholdMethod: 'manual',
        manualThresholdA: 100,
        manualThresholdB: 100,
        backgroundSigmaK: 2,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
    });
    expect(resNone.mandersM1.value).toBeCloseTo(0, 6);
    expect(resNone.mandersM2.value).toBeCloseTo(0, 6);
    expect(resNone.jaccardIndex).toBeCloseTo(0, 6);
    expect(resNone.pearsonR!).toBeLessThan(0);

    // Case C: Exact analytical partial colocalization
    // A positive on indices [0..19] (20 px, intensity 100 each => sumA=2000)
    // B positive on indices [8..23] (16 px, intensity 200 each => sumB=3200)
    // Intersection = [8..19] (12 px) => M1 = 12/20 = 0.60, M2 = 12/16 = 0.75, Jaccard = 12/24 = 0.50, Dice = 24/36 = 0.6667
    const aPart = new Float32Array(n);
    const bPart = new Float32Array(n);
    for (let i = 0; i < 20; i++) aPart[i] = 100;
    for (let i = 8; i < 24; i++) bPart[i] = 200;
    const resPart = computePixelColocalization({
      planeA: aPart,
      planeB: bPart,
      channelAName: 'ADC',
      channelBName: 'Acidic',
      width: w,
      height: h,
      pixelSizeUm: 0.5,
      config: {
        channelAId: 'a',
        channelBId: 'b',
        roiType: 'whole_image',
        thresholdMethod: 'manual',
        manualThresholdA: 50,
        manualThresholdB: 50,
        backgroundSigmaK: 2,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
    });
    expect(resPart.mandersM1.value).toBeCloseTo(0.6, 6);
    expect(resPart.mandersM2.value).toBeCloseTo(0.75, 6);
    expect(resPart.jaccardIndex).toBeCloseTo(0.5, 6);
    expect(resPart.diceCoefficient).toBeCloseTo(2 / 3, 6);
    expect(resPart.overlapCoefficient).toBeCloseTo(12 / 16, 6);
  });

  it('returns undefined (null) with explicit warnings for constant channels and zero denominators (never coerces to 0)', () => {
    const flatA = new Float32Array(100).fill(500);
    const varB = new Float32Array(100).map((_, i) => i * 10);
    const res = computePixelColocalization({
      planeA: flatA,
      planeB: varB,
      channelAName: 'Flat',
      channelBName: 'Var',
      width: 10,
      height: 10,
      pixelSizeUm: 0.325,
      config: {
        channelAId: 'a',
        channelBId: 'b',
        roiType: 'whole_image',
        thresholdMethod: 'manual',
        manualThresholdA: 1000, // above all flatA pixels -> zero denominator for M1
        manualThresholdB: 100,
        backgroundSigmaK: 2,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
    });
    expect(res.pearsonR).toBeNull();
    expect(res.pearsonWarning).toContain('constant-intensity');
    expect(res.mandersM1.value).toBeNull();
    expect(res.mandersM1.warning).toBeTruthy();

    const zeroDenom = safeRatio(42, 0, 0, 'Test ratio');
    expect(zeroDenom.value).toBeNull();
    expect(zeroDenom.numerator).toBe(42);
    expect(zeroDenom.denominator).toBe(0);
    expect(zeroDenom.warning).toContain('zero');
  });
});

describe('3. 3D Z-Stack Projection-Trap Verification', () => {
  it('detects MIP projection-induced false colocalization vs true near-zero 3D volumetric colocalization', () => {
    const gt = generateSyntheticAdcDataset({ scenario: 'zstack_projection_trap', width: 160, height: 160, seed: 77 });
    const ds = gt.dataset;

    // MIP collapses Z=1 (ADC) and Z=4 (LysoTracker) onto the same 2D plane -> false colocalization!
    const mipAdc = getActiveChannelPlane(ds, 2, 'mip');
    const mipLyso = getActiveChannelPlane(ds, 3, 'mip');
    const mipColoc = computePixelColocalization({
      planeA: mipAdc,
      planeB: mipLyso,
      channelAName: 'ADC (MIP)',
      channelBName: 'Acidic (MIP)',
      width: ds.width,
      height: ds.height,
      pixelSizeUm: ds.metadata.pixelSizeUm,
      config: {
        channelAId: 'ch_2',
        channelBId: 'ch_3',
        roiType: 'whole_image',
        thresholdMethod: 'manual',
        manualThresholdA: 3000,
        manualThresholdB: 3000,
        backgroundSigmaK: 2,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
    });

    // True 3D volumetric colocalization keeps Z slices separate -> near-zero overlap!
    const stackAdc = getChannelZStack(ds, 2);
    const stackLyso = getChannelZStack(ds, 3);
    const vol3D = computeVolumetricPixelColocalization3D(stackAdc, stackLyso, 3000, 3000);

    expect(mipColoc.mandersM1.value!).toBeGreaterThan(0.45);
    expect(vol3D.mandersM1!).toBeLessThan(0.05);
    expect(vol3D.intersectionVoxels).toBeLessThan(mipColoc.intersectionAreaPx * 0.1);
  });
});

describe('4. End-to-End Synthetic 4-Channel Pipeline, Segmentation Validation & Spatial Randomization', () => {
  it('segments nuclei and cells accurately against ground truth and distinguishes internalized ADC from 4°C membrane-bound control', () => {
    const gtInt = generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: 256, height: 256, seed: 42 });
    const gtMem = generateSyntheticAdcDataset({ scenario: 'membrane_bound_4c', width: 256, height: 256, seed: 42 });

    const run = (ds: typeof gtInt.dataset) =>
      runFullAnalysisPipeline({
        dataset: ds,
        preprocessing: DEFAULT_PREPROCESSING_CONFIG,
        nuclearParams: DEFAULT_NUCLEAR_PARAMS,
        cellParams: DEFAULT_CELL_PARAMS,
        adcPunctaParams: DEFAULT_ADC_PUNCTA_PARAMS,
        organellePunctaParams: DEFAULT_ORGANELLE_PUNCTA_PARAMS,
        compartmentParams: DEFAULT_COMPARTMENT_PARAMS,
        pixelColocConfig: {
          channelAId: 'ch_2',
          channelBId: 'ch_3',
          roiType: 'intracellular',
          thresholdMethod: 'otsu',
          manualThresholdA: 500,
          manualThresholdB: 500,
          backgroundSigmaK: 2.5,
          negativeControlThresholdA: 0,
          negativeControlThresholdB: 0,
          aiProbabilityThresholdA: 0.5,
          aiProbabilityThresholdB: 0.5,
        },
        randomizationIterations: 50,
        randomizationSeed: 123,
      });

    const resInt = run(gtInt.dataset);
    const resMem = run(gtMem.dataset);

    // Segmentation validation against ground truth
    const nucScore = computeBinaryDice(resInt.masks.nucleusLabels, gtInt.trueNucleusLabels);
    const cellScore = computeBinaryDice(resInt.masks.cellLabels, gtInt.trueCellLabels);
    expect(resInt.cells.length).toBe(5);
    expect(nucScore.f1).toBeGreaterThan(0.88);
    expect(cellScore.f1).toBeGreaterThan(0.85);

    // Internalized ADC vs Membrane-bound control separation
    const meanAifInt =
      resInt.cellRows.reduce((s, c) => s + (c.apparentInternalizationFraction.value ?? 0), 0) / resInt.cellRows.length;
    const meanAifMem =
      resMem.cellRows.reduce((s, c) => s + (c.apparentInternalizationFraction.value ?? 0), 0) / resMem.cellRows.length;
    expect(meanAifInt).toBeGreaterThan(0.75);
    expect(meanAifMem).toBeLessThan(0.55);
    expect(meanAifInt - meanAifMem).toBeGreaterThan(0.25);

    // Enriched colocalization & significant object permutation randomization
    const primPixelInt = resInt.pixelColocByOrganelle['ch_3'];
    const primObjInt = resInt.objectColocByOrganelle['ch_3'];
    expect(primPixelInt.pearsonR!).toBeGreaterThan(0.45);
    expect(primPixelInt.mandersM1.value!).toBeGreaterThan(0.4);
    expect(primObjInt.pctAdcPunctaAssociated.value!).toBeGreaterThan(45);

    const meanOccEnrich =
      resInt.cellRows.reduce((s, c) => s + (c.occupancyAdjustedEnrichment.value ?? 0), 0) / resInt.cellRows.length;
    expect(meanOccEnrich).toBeGreaterThan(1.5);

    const objPermTest = resInt.spatialAnalysis.randomizationTests.find(
      (t) => t.model === 'cell_constrained_object_permutation'
    );
    expect(objPermTest).toBeDefined();
    expect(objPermTest!.observed).toBeGreaterThan(objPermTest!.nullMean);
    expect(objPermTest!.empiricalPValue).toBeLessThan(0.05);
  });

  it('supports multi-organelle 5-channel panels without forcing overlapping organelle fractions to sum to 100%', () => {
    const gt5 = generateSyntheticAdcDataset({ scenario: 'multi_organelle_5ch', width: 256, height: 256, seed: 55 });
    const res = runFullAnalysisPipeline({
      dataset: gt5.dataset,
      preprocessing: DEFAULT_PREPROCESSING_CONFIG,
      nuclearParams: DEFAULT_NUCLEAR_PARAMS,
      cellParams: DEFAULT_CELL_PARAMS,
      adcPunctaParams: DEFAULT_ADC_PUNCTA_PARAMS,
      organellePunctaParams: DEFAULT_ORGANELLE_PUNCTA_PARAMS,
      compartmentParams: DEFAULT_COMPARTMENT_PARAMS,
      pixelColocConfig: {
        channelAId: 'ch_2',
        channelBId: 'ch_3',
        roiType: 'intracellular',
        thresholdMethod: 'otsu',
        manualThresholdA: 500,
        manualThresholdB: 500,
        backgroundSigmaK: 2.5,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
      randomizationIterations: 20,
      randomizationSeed: 55,
    });

    expect(res.multiOrganelleMatrix.rows).toHaveLength(2);
    expect(Object.keys(res.pixelColocByOrganelle)).toEqual(['ch_3', 'ch_4']);
    expect(Object.keys(res.objectColocByOrganelle)).toEqual(['ch_3', 'ch_4']);
  });
});

describe('5. Browser-Native Trainable Random Forest Pixel Classifier & Anti-Circularity Guardrails', () => {
  it('enforces anti-circularity channel exclusion, trains on image A, generalizes to independent image B, and round-trips JSON serialization', () => {
    const trainGt = generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: 160, height: 160, seed: 11 });
    const testGt = generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: 160, height: 160, seed: 99 });

    // Anti-circularity check: ADC classifier MUST exclude organelle channel, Organelle classifier MUST exclude ADC channel
    const adcAllowed = resolveAllowedClassifierChannels('adc_puncta', trainGt.dataset.channels, true);
    expect(adcAllowed.excludedIds).toContain('ch_3');
    expect(adcAllowed.allowedIds).toContain('ch_2');

    const orgAllowed = resolveAllowedClassifierChannels('organelle', trainGt.dataset.channels, true);
    expect(orgAllowed.excludedIds).toContain('ch_2');
    expect(orgAllowed.allowedIds).toContain('ch_3');

    const cfg = createDefaultPixelClassifierConfig('adc_puncta', trainGt.dataset.channels);
    cfg.nTrees = 12;
    cfg.maxDepth = 8;

    const buildBank = (ds: typeof trainGt.dataset) => {
      const planes: Record<string, Uint16Array | Float32Array> = {};
      const names: Record<string, string> = {};
      ds.channels.forEach((ch) => {
        planes[ch.id] = getActiveChannelPlane(ds, ch.index) as Uint16Array;
        names[ch.id] = ch.name;
      });
      return extractMultiscaleFeatures(planes, names, cfg.inputChannelIds, ds.width, ds.height);
    };

    const trainBank = buildBank(trainGt.dataset);
    const testBank = buildBank(testGt.dataset);

    // Create training scribbles purely on trainGt: bright ADC peaks = class 1, background = class 0
    const trainAdc = getActiveChannelPlane(trainGt.dataset, 2);
    const posPoints: Array<{ x: number; y: number }> = [];
    const bgPoints: Array<{ x: number; y: number }> = [];
    for (let y = 4; y < trainGt.dataset.height - 4; y += 2) {
      for (let x = 4; x < trainGt.dataset.width - 4; x += 2) {
        const v = trainAdc[y * trainGt.dataset.width + x];
        if (v > 9000 && posPoints.length < 40) posPoints.push({ x, y });
        else if (v < 400 && bgPoints.length < 60) bgPoints.push({ x, y });
      }
    }

    const scribbles: PixelScribbleStroke[] = [
      { id: 's1', imageId: trainGt.dataset.id, classId: 1, radiusPx: 1, points: posPoints },
      { id: 's2', imageId: trainGt.dataset.id, classId: 0, radiusPx: 2, points: bgPoints },
    ];

    const samples = collectTrainingSamplesFromScribbles(scribbles, { [trainGt.dataset.id]: trainBank });
    const model = trainPixelRandomForest(samples, trainBank.featureNames, cfg);
    expect(model.oobAccuracy!).toBeGreaterThan(0.9);

    // Serialize & deserialize model and verify bit-identical predictions on independent held-out image B
    const reloaded = deserializePixelClassifierModel(serializePixelClassifierModel(model));
    const pred1 = predictPixelProbabilities(model, testBank);
    const pred2 = predictPixelProbabilities(reloaded, testBank);
    expect(pred1.probabilityMapsByClassId[1][100]).toBeCloseTo(pred2.probabilityMapsByClassId[1][100], 6);

    // Evaluate generalization accuracy on independent held-out image B
    const testAdc = getActiveChannelPlane(testGt.dataset, 2);
    let tp = 0;
    let totalPos = 0;
    let tn = 0;
    let totalBg = 0;
    const probMap = pred1.probabilityMapsByClassId[1];
    for (let i = 0; i < testAdc.length; i++) {
      if (testAdc[i] > 10000) {
        totalPos++;
        if (probMap[i] >= 0.5) tp++;
      } else if (testAdc[i] < 350) {
        totalBg++;
        if (probMap[i] < 0.5) tn++;
      }
    }
    expect(tp / Math.max(1, totalPos)).toBeGreaterThan(0.85);
    expect(tn / Math.max(1, totalBg)).toBeGreaterThan(0.95);
  });
});

describe('6. Trafficking Kinetics, 4PL Pharmacology & 15-Sheet Excel Export', () => {
  it('recovers known exponential internalization rate k and apparent t1/2 within 2%', () => {
    const trueK = 0.03; // min^-1 => t1/2 = 23.105 min
    const times = [0, 5, 15, 30, 60, 120, 240];
    const pts = times.map((t) => ({
      timeMin: t,
      value: 0.1 + 0.75 * (1 - Math.exp(-trueK * t)),
      replicate: 1,
      compound: 'ADC-Test',
      cellLine: 'SK-BR-3',
    }));
    const fit = fitTraffickingKinetics(pts, 'continuous_exposure', 'Apparent Internalization', 'ADC-Test');
    expect(fit.converged).toBe(true);
    expect(fit.rateConstantPerMin!).toBeCloseTo(trueK, 3);
    expect(fit.apparentHalfTimeMin!).toBeCloseTo(Math.LN2 / trueK, 1);
    expect(fit.rSquared!).toBeGreaterThan(0.999);
  });

  it('recovers known 4PL EC50 and Hill slope within 2% and flags extrapolated absolute potency', () => {
    const trueEc50 = 12.5;
    const trueHill = 1.4;
    const concs = [0.05, 0.2, 1, 5, 15, 50, 200, 1000];
    const pts = concs.map((c) => ({
      concentration: c,
      value: 0.12 + (0.86 - 0.12) / (1 + Math.pow(10, (Math.log10(trueEc50) - Math.log10(c)) * trueHill)),
      replicate: 1,
      compound: 'ADC-Test',
      cellLine: 'SK-BR-3',
    }));

    const fit = fitDoseResponse(pts, {
      endpoint: 'Internalization Fraction',
      groupLabel: 'ADC-Test',
      model: '4PL',
      direction: 'increasing',
      absoluteThreshold: 0.859, // crosses above max concentration -> must flag extrapolated!
    });

    expect(fit.converged).toBe(true);
    expect(fit.relativeEc50!).toBeGreaterThan(trueEc50 * 0.98);
    expect(fit.relativeEc50!).toBeLessThan(trueEc50 * 1.02);
    expect(fit.hillSlope).toBeCloseTo(trueHill, 2);
    expect(fit.rSquared!).toBeGreaterThan(0.999);
    expect(fit.absolutePotencyExtrapolated).toBe(true);
  });

  it('generates a valid 15-worksheet OOXML .xlsx workbook', () => {
    const gt = generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: 160, height: 160, seed: 42 });
    const bundle = runFullAnalysisPipeline({
      dataset: gt.dataset,
      preprocessing: DEFAULT_PREPROCESSING_CONFIG,
      nuclearParams: DEFAULT_NUCLEAR_PARAMS,
      cellParams: DEFAULT_CELL_PARAMS,
      adcPunctaParams: DEFAULT_ADC_PUNCTA_PARAMS,
      organellePunctaParams: DEFAULT_ORGANELLE_PUNCTA_PARAMS,
      compartmentParams: DEFAULT_COMPARTMENT_PARAMS,
      pixelColocConfig: {
        channelAId: 'ch_2',
        channelBId: 'ch_3',
        roiType: 'intracellular',
        thresholdMethod: 'otsu',
        manualThresholdA: 500,
        manualThresholdB: 500,
        backgroundSigmaK: 2.5,
        negativeControlThresholdA: 0,
        negativeControlThresholdB: 0,
        aiProbabilityThresholdA: 0.5,
        aiProbabilityThresholdB: 0.5,
      },
      randomizationIterations: 15,
      randomizationSeed: 42,
    });
    const hcs = generateSyntheticHcsPlateDemo();
    const xlsxBytes = buildComprehensiveExcelReport({
      dataset: gt.dataset,
      bundle,
      plateMap: hcs.plateMap,
      wellSummaries: hcs.wellSummaries,
      doseResponseFits: [],
      kineticFits: [],
      parametersSummary: { version: '0.1.0' },
    });

    const unzipped = unzipSync(xlsxBytes);
    const worksheetKeys = Object.keys(unzipped).filter((k) => k.startsWith('xl/worksheets/sheet'));
    expect(worksheetKeys).toHaveLength(15);
    expect(unzipped['xl/workbook.xml']).toBeDefined();
    expect(unzipped['[Content_Types].xml']).toBeDefined();
  });
});
