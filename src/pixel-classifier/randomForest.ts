import type {
  PixelClassifierConfig,
  PixelScribbleStroke,
  SerializedDecisionTree,
  TrainedRandomForestModel,
} from '../types';
import { createSeededRng, sha256Hex } from '../utils/math';
import type { MultiscaleFeatureBank } from './featureExtractor';

export interface PixelTrainingSampleSet {
  /** Flattened [numSamples * numFeatures] */
  X: Float32Array;
  /** Class index (0..K-1) mapped from active class IDs */
  y: Int32Array;
  numSamples: number;
  numFeatures: number;
  classIds: number[];
  classCounts: Record<number, number>;
}

/** Rasterize user scribble strokes from one or more images into labeled pixel training samples */
export function collectTrainingSamplesFromScribbles(
  scribbles: PixelScribbleStroke[],
  featureBanksByImageId: Record<string, MultiscaleFeatureBank>,
  maxSamplesPerClass = 2500
): PixelTrainingSampleSet {
  const firstBank = Object.values(featureBanksByImageId)[0];
  if (!firstBank) {
    throw new Error('No feature banks provided for pixel classifier training');
  }
  const numFeatures = firstBank.numFeatures;

  // Deduplicate pixel labels per image (later stroke overwrites earlier stroke)
  const samplesByClass = new Map<number, number[][]>();

  for (const [imageId, bank] of Object.entries(featureBanksByImageId)) {
    const imgScribbles = scribbles.filter((s) => s.imageId === imageId);
    if (imgScribbles.length === 0) continue;

    const labelGrid = new Int16Array(bank.width * bank.height).fill(-1);
    for (const stroke of imgScribbles) {
      const r = Math.max(1, Math.round(stroke.radiusPx));
      const r2 = r * r;
      for (const pt of stroke.points) {
        const cx = Math.round(pt.x);
        const cy = Math.round(pt.y);
        const x0 = Math.max(0, cx - r);
        const x1 = Math.min(bank.width - 1, cx + r);
        const y0 = Math.max(0, cy - r);
        const y1 = Math.min(bank.height - 1, cy + r);
        for (let y = y0; y <= y1; y++) {
          const dy = y - cy;
          const row = y * bank.width;
          for (let x = x0; x <= x1; x++) {
            const dx = x - cx;
            if (dx * dx + dy * dy <= r2) {
              labelGrid[row + x] = stroke.classId;
            }
          }
        }
      }
    }

    for (let p = 0; p < labelGrid.length; p++) {
      const cls = labelGrid[p];
      if (cls < 0) continue;
      let bucket = samplesByClass.get(cls);
      if (!bucket) {
        bucket = [];
        samplesByClass.set(cls, bucket);
      }
      const vec = new Array<number>(numFeatures);
      for (let f = 0; f < numFeatures; f++) {
        vec[f] = bank.features[f][p];
      }
      bucket.push(vec);
    }
  }

  const classIds = Array.from(samplesByClass.keys()).sort((a, b) => a - b);
  if (classIds.length < 2) {
    throw new Error('At least 2 distinct labeled classes are required to train the pixel classifier');
  }

  // Cap per-class sample count deterministically via uniform striding for interactive browser speed
  const classCounts: Record<number, number> = {};
  const finalVectors: number[][] = [];
  const finalLabels: number[] = [];

  for (let cIdx = 0; cIdx < classIds.length; cIdx++) {
    const cid = classIds[cIdx];
    const bucket = samplesByClass.get(cid)!;
    classCounts[cid] = bucket.length;
    const stride = Math.max(1, Math.floor(bucket.length / maxSamplesPerClass));
    let taken = 0;
    for (let i = 0; i < bucket.length && taken < maxSamplesPerClass; i += stride) {
      finalVectors.push(bucket[i]);
      finalLabels.push(cIdx);
      taken++;
    }
  }

  const numSamples = finalVectors.length;
  const X = new Float32Array(numSamples * numFeatures);
  const y = new Int32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    y[i] = finalLabels[i];
    const base = i * numFeatures;
    for (let f = 0; f < numFeatures; f++) {
      X[base + f] = finalVectors[i][f];
    }
  }

  return { X, y, numSamples, numFeatures, classIds, classCounts };
}

function giniImpurity(weightedCounts: Float64Array, totalWeight: number): number {
  if (totalWeight <= 0) return 0;
  let sumSq = 0;
  for (let c = 0; c < weightedCounts.length; c++) {
    const p = weightedCounts[c] / totalWeight;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function buildDecisionTree(
  X: Float32Array,
  y: Int32Array,
  sampleIndices: number[],
  sampleWeights: Float64Array,
  numFeatures: number,
  numClasses: number,
  maxDepth: number,
  minSamplesLeaf: number,
  rng: () => number,
  featureImportanceAccum: Float64Array
): SerializedDecisionTree {
  const nodes: SerializedDecisionTree['nodes'] = [];
  const mTry = Math.max(1, Math.round(Math.sqrt(numFeatures)));

  const buildNode = (indices: number[], depth: number): number => {
    const nodeIndex = nodes.length;
    const counts = new Float64Array(numClasses);
    let totalW = 0;
    for (const idx of indices) {
      const w = sampleWeights[idx];
      counts[y[idx]] += w;
      totalW += w;
    }

    const makeLeaf = () => {
      const probs = new Array<number>(numClasses);
      for (let c = 0; c < numClasses; c++) {
        probs[c] = totalW > 0 ? counts[c] / totalW : 1 / numClasses;
      }
      nodes.push({ isLeaf: true, classProbs: probs });
      return nodeIndex;
    };

    const parentGini = giniImpurity(counts, totalW);
    if (depth >= maxDepth || indices.length < minSamplesLeaf * 2 || parentGini < 1e-6) {
      return makeLeaf();
    }

    // Choose mTry random candidate features without replacement
    const featPool = Array.from({ length: numFeatures }, (_, i) => i);
    for (let i = featPool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = featPool[i];
      featPool[i] = featPool[j];
      featPool[j] = tmp;
    }
    const candidateFeatures = featPool.slice(0, mTry);

    let bestGain = 0;
    let bestFeature = -1;
    let bestThreshold = 0;

    const leftCounts = new Float64Array(numClasses);
    const rightCounts = new Float64Array(numClasses);

    for (const f of candidateFeatures) {
      // Collect feature values for current node samples and evaluate quantile thresholds
      const vals = indices.map((idx) => X[idx * numFeatures + f]);
      vals.sort((a, b) => a - b);
      const vMin = vals[0];
      const vMax = vals[vals.length - 1];
      if (vMax - vMin < 1e-8) continue;

      const numThresholds = Math.min(12, vals.length - 1);
      for (let tIdx = 1; tIdx <= numThresholds; tIdx++) {
        const pos = Math.floor((tIdx / (numThresholds + 1)) * vals.length);
        const thresh = vals[pos];

        leftCounts.fill(0);
        rightCounts.fill(0);
        let leftW = 0;
        let rightW = 0;
        let leftN = 0;
        let rightN = 0;

        for (const idx of indices) {
          const v = X[idx * numFeatures + f];
          const w = sampleWeights[idx];
          if (v <= thresh) {
            leftCounts[y[idx]] += w;
            leftW += w;
            leftN++;
          } else {
            rightCounts[y[idx]] += w;
            rightW += w;
            rightN++;
          }
        }

        if (leftN < minSamplesLeaf || rightN < minSamplesLeaf) continue;
        const gLeft = giniImpurity(leftCounts, leftW);
        const gRight = giniImpurity(rightCounts, rightW);
        const gain = parentGini - (leftW / totalW) * gLeft - (rightW / totalW) * gRight;
        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = f;
          bestThreshold = thresh;
        }
      }
    }

    if (bestFeature < 0 || bestGain <= 1e-6) {
      return makeLeaf();
    }

    featureImportanceAccum[bestFeature] += bestGain * totalW;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (const idx of indices) {
      if (X[idx * numFeatures + bestFeature] <= bestThreshold) leftIdx.push(idx);
      else rightIdx.push(idx);
    }

    nodes.push({ isLeaf: false, featureIndex: bestFeature, threshold: bestThreshold });
    const leftChild = buildNode(leftIdx, depth + 1);
    const rightChild = buildNode(rightIdx, depth + 1);
    nodes[nodeIndex].left = leftChild;
    nodes[nodeIndex].right = rightChild;
    return nodeIndex;
  };

  buildNode(sampleIndices, 0);
  return { nodes };
}

function predictTreeSingle(tree: SerializedDecisionTree, featureRow: ArrayLike<number>, offset: number): number[] {
  let idx = 0;
  while (true) {
    const node = tree.nodes[idx];
    if (node.isLeaf) return node.classProbs!;
    const v = featureRow[offset + node.featureIndex!];
    idx = v <= node.threshold! ? node.left! : node.right!;
  }
}

/**
 * Train an actual browser-native Random Forest pixel classifier (ilastik-inspired).
 * Computes Out-Of-Bag (OOB) accuracy, class-balanced sample weights, and Gini feature importances.
 */
export function trainPixelRandomForest(
  samples: PixelTrainingSampleSet,
  featureNames: string[],
  config: PixelClassifierConfig
): TrainedRandomForestModel {
  const { X, y, numSamples, numFeatures, classIds, classCounts } = samples;
  const numClasses = classIds.length;
  const rng = createSeededRng(config.seed);

  // Class-balanced sample weights
  const sampleWeights = new Float64Array(numSamples);
  if (config.balanceClasses) {
    const countsByMapped = new Int32Array(numClasses);
    for (let i = 0; i < numSamples; i++) countsByMapped[y[i]]++;
    for (let i = 0; i < numSamples; i++) {
      sampleWeights[i] = numSamples / (numClasses * Math.max(1, countsByMapped[y[i]]));
    }
  } else {
    sampleWeights.fill(1.0);
  }

  const trees: SerializedDecisionTree[] = [];
  const featureImportanceAccum = new Float64Array(numFeatures);
  const oobProbSums = Array.from({ length: numSamples }, () => new Float64Array(numClasses));
  const oobVotes = new Int32Array(numSamples);

  for (let t = 0; t < config.nTrees; t++) {
    const inBag = new Uint8Array(numSamples);
    const bagIndices: number[] = new Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      const pick = Math.floor(rng() * numSamples);
      bagIndices[i] = pick;
      inBag[pick] = 1;
    }

    const tree = buildDecisionTree(
      X,
      y,
      bagIndices,
      sampleWeights,
      numFeatures,
      numClasses,
      config.maxDepth,
      config.minSamplesLeaf,
      rng,
      featureImportanceAccum
    );
    trees.push(tree);

    // Evaluate OOB predictions on samples excluded from this bootstrap replicate
    for (let i = 0; i < numSamples; i++) {
      if (inBag[i] === 0) {
        const probs = predictTreeSingle(tree, X, i * numFeatures);
        for (let c = 0; c < numClasses; c++) oobProbSums[i][c] += probs[c];
        oobVotes[i]++;
      }
    }
  }

  let oobCorrect = 0;
  let oobEvaluated = 0;
  for (let i = 0; i < numSamples; i++) {
    if (oobVotes[i] === 0) continue;
    oobEvaluated++;
    let bestC = 0;
    let bestP = -1;
    for (let c = 0; c < numClasses; c++) {
      if (oobProbSums[i][c] > bestP) {
        bestP = oobProbSums[i][c];
        bestC = c;
      }
    }
    if (bestC === y[i]) oobCorrect++;
  }
  const oobAccuracy = oobEvaluated > 0 ? oobCorrect / oobEvaluated : null;

  // Normalize feature importances
  let impTotal = 0;
  for (let f = 0; f < numFeatures; f++) impTotal += featureImportanceAccum[f];
  const featureImportances: Record<string, number> = {};
  for (let f = 0; f < numFeatures; f++) {
    featureImportances[featureNames[f] ?? `f_${f}`] = impTotal > 0 ? featureImportanceAccum[f] / impTotal : 0;
  }

  // Record active class ordering in config copy for exact reload
  const activeClasses = classIds.map(
    (cid) => config.classes.find((c) => c.id === cid) ?? { id: cid, name: `Class ${cid}`, color: '#14b8a6' }
  );

  const modelBody = {
    version: '0.1.0-browser-rf',
    createdAt: new Date().toISOString(),
    config: { ...config, classes: activeClasses },
    featureNames,
    numFeatures,
    classCounts,
    oobAccuracy,
    featureImportances,
    trees,
  };
  const checksum = sha256Hex(JSON.stringify({ featureNames, trees, config: modelBody.config }));

  return { ...modelBody, checksum };
}

/** Run trained Random Forest over every pixel in a feature bank to produce per-class probability maps */
export function predictPixelProbabilities(
  model: TrainedRandomForestModel,
  bank: MultiscaleFeatureBank
): { probabilityMapsByClassId: Record<number, Float32Array>; argmaxClassMap: Int16Array } {
  const n = bank.width * bank.height;
  const numClasses = model.config.classes.length;
  const numFeatures = bank.numFeatures;
  if (numFeatures !== model.numFeatures) {
    throw new Error(
      `Feature mismatch: model expects ${model.numFeatures} features, current channel configuration produced ${numFeatures}`
    );
  }

  const maps: Float32Array[] = Array.from({ length: numClasses }, () => new Float32Array(n));
  const argmaxClassMap = new Int16Array(n);
  const invTrees = 1 / Math.max(1, model.trees.length);
  const pixelFeatures = new Float32Array(numFeatures);
  const accum = new Float32Array(numClasses);

  for (let p = 0; p < n; p++) {
    for (let f = 0; f < numFeatures; f++) {
      pixelFeatures[f] = bank.features[f][p];
    }
    accum.fill(0);
    for (let t = 0; t < model.trees.length; t++) {
      const probs = predictTreeSingle(model.trees[t], pixelFeatures, 0);
      for (let c = 0; c < numClasses; c++) accum[c] += probs[c];
    }
    let bestC = 0;
    let bestP = -1;
    for (let c = 0; c < numClasses; c++) {
      const prob = accum[c] * invTrees;
      maps[c][p] = prob;
      if (prob > bestP) {
        bestP = prob;
        bestC = c;
      }
    }
    argmaxClassMap[p] = model.config.classes[bestC].id;
  }

  const probabilityMapsByClassId: Record<number, Float32Array> = {};
  model.config.classes.forEach((cls, idx) => {
    probabilityMapsByClassId[cls.id] = maps[idx];
  });

  return { probabilityMapsByClassId, argmaxClassMap };
}

/** Serialize / deserialize Random Forest model to portable JSON */
export function serializePixelClassifierModel(model: TrainedRandomForestModel): string {
  return JSON.stringify(model, null, 2);
}

export function deserializePixelClassifierModel(jsonStr: string): TrainedRandomForestModel {
  const parsed = JSON.parse(jsonStr) as TrainedRandomForestModel;
  if (!parsed || !Array.isArray(parsed.trees) || !Array.isArray(parsed.featureNames)) {
    throw new Error('Invalid pixel classifier model JSON');
  }
  return parsed;
}
