import { performance } from 'node:perf_hooks';
import { generateSyntheticAdcDataset } from '../src/importers/syntheticGenerator';
import { runFullAnalysisPipeline } from '../src/workers/analysisPipeline';
import { DEFAULT_PREPROCESSING_CONFIG } from '../src/segmentation/preprocessing';
import { DEFAULT_CELL_PARAMS, DEFAULT_NUCLEAR_PARAMS } from '../src/segmentation/classicalSegmentation';
import { DEFAULT_ADC_PUNCTA_PARAMS, DEFAULT_ORGANELLE_PUNCTA_PARAMS } from '../src/spot-detection/punctaDetector';
import { DEFAULT_COMPARTMENT_PARAMS } from '../src/quantification/compartments';
import {
  createDefaultPixelClassifierConfig,
  extractMultiscaleFeatures,
} from '../src/pixel-classifier/featureExtractor';
import {
  collectTrainingSamplesFromScribbles,
  predictPixelProbabilities,
  trainPixelRandomForest,
} from '../src/pixel-classifier/randomForest';
import { getActiveChannelPlane } from '../src/importers/datasetImporter';

const sizes = [256, 512, 1024];

console.log('=== ADC Trafficking Studio v0.1.0 — Measured Browser Engine Benchmarks (Node.js V8) ===');
console.log(`Runtime: Node ${process.version}, Platform: ${process.platform}/${process.arch}`);
console.log('');

for (const sz of sizes) {
  const gt = generateSyntheticAdcDataset({ scenario: 'internalized_adc', width: sz, height: sz, seed: 42 });
  const t0 = performance.now();
  const res = runFullAnalysisPipeline({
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
      thresholdMethod: 'costes',
      manualThresholdA: 500,
      manualThresholdB: 500,
      backgroundSigmaK: 2.5,
      negativeControlThresholdA: 0,
      negativeControlThresholdB: 0,
      aiProbabilityThresholdA: 0.55,
      aiProbabilityThresholdB: 0.55,
    },
    randomizationIterations: 50,
    randomizationSeed: 42,
  });
  const pipelineMs = performance.now() - t0;

  // Benchmark Random Forest pixel classifier (16 trees, depth 8) on 256x256 and 512x512
  let rfStr = 'skipped (>512px interactive demo)';
  if (sz <= 512) {
    const cfg = createDefaultPixelClassifierConfig('adc_puncta', gt.dataset.channels);
    cfg.nTrees = 16;
    cfg.maxDepth = 8;
    const planes: Record<string, Uint16Array | Float32Array> = {};
    const names: Record<string, string> = {};
    gt.dataset.channels.forEach((ch) => {
      planes[ch.id] = getActiveChannelPlane(gt.dataset, ch.index) as Uint16Array;
      names[ch.id] = ch.name;
    });
    const tFeat0 = performance.now();
    const bank = extractMultiscaleFeatures(planes, names, cfg.inputChannelIds, sz, sz);
    const featMs = performance.now() - tFeat0;

    const adc = planes['ch_2'];
    const posPts: Array<{ x: number; y: number }> = [];
    const bgPts: Array<{ x: number; y: number }> = [];
    for (let y = 4; y < sz - 4; y += 3) {
      for (let x = 4; x < sz - 4; x += 3) {
        const v = adc[y * sz + x];
        if (v > 9000 && posPts.length < 40) posPts.push({ x, y });
        else if (v < 350 && bgPts.length < 60) bgPts.push({ x, y });
      }
    }
    const samples = collectTrainingSamplesFromScribbles(
      [
        { id: 'p', imageId: gt.dataset.id, classId: 1, radiusPx: 1, points: posPts },
        { id: 'b', imageId: gt.dataset.id, classId: 0, radiusPx: 2, points: bgPts },
      ],
      { [gt.dataset.id]: bank }
    );
    const tTrain0 = performance.now();
    const model = trainPixelRandomForest(samples, bank.featureNames, cfg);
    const trainMs = performance.now() - tTrain0;
    const tPred0 = performance.now();
    predictPixelProbabilities(model, bank);
    const predMs = performance.now() - tPred0;
    rfStr = `feat=${featMs.toFixed(0)}ms, train=${trainMs.toFixed(0)}ms, infer=${predMs.toFixed(0)}ms (OOB=${((model.oobAccuracy ?? 0) * 100).toFixed(1)}%)`;
  }

  console.log(
    `${sz}x${sz} (4ch 16-bit): full_pipeline=${pipelineMs.toFixed(1)} ms | cells=${res.cells.length}, adcPuncta=${res.adcPuncta.length} | RF: ${rfStr}`
  );
}
