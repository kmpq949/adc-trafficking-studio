import type { KineticDataPoint, KineticFitResult } from '../types';

/** Solve small dense linear system Ax = b via Gaussian elimination with partial pivoting */
export function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-14) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

/**
 * Trafficking Kinetics Engine (Section 20).
 * Keeps continuous-exposure and pulse-chase designs strictly distinct.
 * Fits single-exponential association (internalization/accumulation) or decay (signal loss / retention)
 * using damped Levenberg-Marquardt nonlinear least squares with fit diagnostics and caveats.
 */
export function fitTraffickingKinetics(
  points: KineticDataPoint[],
  experimentDesign: 'continuous_exposure' | 'pulse_chase',
  endpoint: string,
  groupLabel: string
): KineticFitResult {
  const valid = points
    .filter((p) => Number.isFinite(p.timeMin) && p.timeMin >= 0 && Number.isFinite(p.value))
    .sort((a, b) => a.timeMin - b.timeMin);

  const warnings: string[] = [];
  const uniqueTimes = Array.from(new Set(valid.map((p) => p.timeMin))).sort((a, b) => a - b);

  if (experimentDesign === 'pulse_chase') {
    warnings.push(
      'Pulse-chase caveat: Fluorescent signal loss over time does not confirm ADC proteolytic degradation (may reflect pH quenching, photobleaching, recycling, or exocytosis).'
    );
  }
  if (uniqueTimes.length < 3) {
    warnings.push(
      `Only ${uniqueTimes.length} unique time point(s) available; unique kinetic transition rates cannot be estimated reliably from insufficient static observations.`
    );
  }

  // Group mean per unique time point for trapezoidal AUC and Tmax/Cmax
  const timeMeans = uniqueTimes.map((t) => {
    const vals = valid.filter((p) => p.timeMin === t).map((p) => p.value);
    return { t, mean: vals.reduce((s, v) => s + v, 0) / vals.length };
  });

  let tMaxObs: number | null = null;
  let maxObsVal: number | null = null;
  for (const tm of timeMeans) {
    if (maxObsVal === null || tm.mean > maxObsVal) {
      maxObsVal = tm.mean;
      tMaxObs = tm.t;
    }
  }

  // Trapezoidal AUC over observed time span
  let auc: number | null = null;
  if (timeMeans.length >= 2) {
    auc = 0;
    for (let i = 1; i < timeMeans.length; i++) {
      const dt = timeMeans[i].t - timeMeans[i - 1].t;
      auc += 0.5 * (timeMeans[i].mean + timeMeans[i - 1].mean) * dt;
    }
  }

  const firstMean = timeMeans[0]?.mean ?? 0;
  const lastMean = timeMeans[timeMeans.length - 1]?.mean ?? 0;
  const apparentRetention =
    experimentDesign === 'pulse_chase' && firstMean > 1e-9 ? lastMean / firstMean : null;

  // Choose association vs decay model based on trend and experiment design
  const isDecay = experimentDesign === 'pulse_chase' && lastMean < firstMean;
  const modelType: KineticFitResult['modelType'] = isDecay
    ? 'exponential_decay'
    : 'exponential_association';

  if (uniqueTimes.length < 3 || valid.length < 3) {
    return {
      experimentDesign,
      endpoint,
      groupLabel,
      modelType,
      converged: false,
      y0: firstMean,
      yPlateau: lastMean,
      rateConstantPerMin: null,
      apparentHalfTimeMin: null,
      tMaxObservedMin: tMaxObs,
      maxObservedValue: maxObsVal,
      traffickingAuc: auc,
      apparentRetentionFraction: apparentRetention,
      rSquared: null,
      rmse: null,
      curveX: timeMeans.map((tm) => tm.t),
      curveY: timeMeans.map((tm) => tm.mean),
      residuals: [],
      warnings,
    };
  }

  // Model: f(t; p0=y0, p1=yPlateau, p2=logK)
  // association: y0 + (yPlateau - y0) * (1 - exp(-k * t))
  // decay:       yPlateau + (y0 - yPlateau) * exp(-k * t)
  // Note: algebraically identical! y(t) = yPlateau + (y0 - yPlateau) * exp(-exp(logK) * t)
  const evalModel = (t: number, p: [number, number, number]): number => {
    const k = Math.exp(Math.max(-12, Math.min(4, p[2])));
    return p[1] + (p[0] - p[1]) * Math.exp(-k * t);
  };

  const tSpan = Math.max(1, uniqueTimes[uniqueTimes.length - 1] - uniqueTimes[0]);
  const initialStarts: Array<[number, number, number]> = [
    [firstMean, lastMean, Math.log(2 / tSpan)],
    [firstMean, maxObsVal ?? lastMean, Math.log(4 / tSpan)],
    [firstMean, lastMean, Math.log(0.5 / tSpan)],
  ];

  let bestParams: [number, number, number] = initialStarts[0];
  let bestSse = Infinity;
  let converged = false;

  for (const start of initialStarts) {
    let p: [number, number, number] = [...start];
    let lambda = 1e-2;

    const computeSse = (params: [number, number, number]) => {
      let sse = 0;
      for (const pt of valid) {
        const err = pt.value - evalModel(pt.timeMin, params);
        sse += err * err;
      }
      return sse;
    };

    let sse = computeSse(p);
    for (let iter = 0; iter < 80; iter++) {
      const JtJ = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      const Jtr = [0, 0, 0];

      const k = Math.exp(Math.max(-12, Math.min(4, p[2])));
      for (const pt of valid) {
        const t = pt.timeMin;
        const e = Math.exp(-k * t);
        const pred = p[1] + (p[0] - p[1]) * e;
        const r = pt.value - pred;
        const j0 = e;
        const j1 = 1 - e;
        const j2 = -(p[0] - p[1]) * k * t * e;
        const J = [j0, j1, j2];
        for (let a = 0; a < 3; a++) {
          Jtr[a] += J[a] * r;
          for (let b = 0; b < 3; b++) JtJ[a][b] += J[a] * J[b];
        }
      }

      for (let a = 0; a < 3; a++) JtJ[a][a] += lambda * (JtJ[a][a] + 1e-6);
      const step = solveLinearSystem(JtJ, Jtr);
      if (!step) {
        lambda *= 10;
        continue;
      }

      const cand: [number, number, number] = [
        p[0] + step[0],
        p[1] + step[1],
        Math.max(-10, Math.min(3, p[2] + step[2])),
      ];
      const candSse = computeSse(cand);
      if (candSse < sse) {
        const relImp = (sse - candSse) / Math.max(1e-12, sse);
        p = cand;
        sse = candSse;
        lambda = Math.max(1e-6, lambda * 0.3);
        if (relImp < 1e-8) {
          converged = true;
          break;
        }
      } else {
        lambda = Math.min(1e6, lambda * 5);
      }
    }

    if (sse < bestSse) {
      bestSse = sse;
      bestParams = p;
    }
  }

  const kEst = Math.exp(bestParams[2]);
  const tHalf = kEst > 1e-9 ? Math.LN2 / kEst : null;

  const yMean = valid.reduce((s, pt) => s + pt.value, 0) / valid.length;
  const sst = valid.reduce((s, pt) => s + (pt.value - yMean) ** 2, 0);
  const rSquared = sst > 1e-12 ? 1 - bestSse / sst : null;
  const rmse = Math.sqrt(bestSse / valid.length);

  const tMin = uniqueTimes[0];
  const tMax = uniqueTimes[uniqueTimes.length - 1];
  const curveX: number[] = [];
  const curveY: number[] = [];
  for (let i = 0; i <= 60; i++) {
    const t = tMin + ((tMax - tMin) * i) / 60;
    curveX.push(t);
    curveY.push(evalModel(t, bestParams));
  }

  const residuals = valid.map((pt) => {
    const fitted = evalModel(pt.timeMin, bestParams);
    return { x: pt.timeMin, y: pt.value, fitted, residual: pt.value - fitted };
  });

  return {
    experimentDesign,
    endpoint,
    groupLabel,
    modelType,
    converged,
    y0: bestParams[0],
    yPlateau: bestParams[1],
    rateConstantPerMin: kEst,
    apparentHalfTimeMin: tHalf,
    tMaxObservedMin: tMaxObs,
    maxObservedValue: maxObsVal,
    traffickingAuc: auc,
    apparentRetentionFraction: apparentRetention,
    rSquared,
    rmse,
    curveX,
    curveY,
    residuals,
    warnings,
  };
}
