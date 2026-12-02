import type { DoseResponseFitResult, DoseResponsePoint } from '../types';
import { solveLinearSystem } from '../kinetics/kineticsEngine';

/**
 * Invert a small symmetric positive-definite matrix using linear solves for Jacobian covariance
 */
function invertMatrix(M: number[][]): number[][] | null {
  const n = M.length;
  const inv: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let col = 0; col < n; col++) {
    const e = new Array<number>(n).fill(0);
    e[col] = 1;
    const x = solveLinearSystem(M, e);
    if (!x) return null;
    for (let r = 0; r < n; r++) inv[r][col] = x[r];
  }
  return inv;
}

/**
 * Dose-Response Pharmacology Engine (Section 21).
 * Implements damped Levenberg-Marquardt 3PL and 4PL logistic regression for both increasing
 * (EC50) and decreasing (IC50) trajectories, computing relative EC50/IC50, approximate 95% CIs,
 * Hill slope, Emax, log-concentration AUC, and absolute threshold potency with explicit
 * extrapolation labeling whenever outside measured concentration bounds.
 */
export function fitDoseResponse(
  points: DoseResponsePoint[],
  options: {
    endpoint: string;
    groupLabel: string;
    model?: '3PL' | '4PL';
    direction?: 'auto' | 'increasing' | 'decreasing';
    absoluteThreshold?: number | null;
  }
): DoseResponseFitResult {
  const {
    endpoint,
    groupLabel,
    model = '4PL',
    direction = 'auto',
    absoluteThreshold = null,
  } = options;

  const valid = points
    .filter((p) => Number.isFinite(p.concentration) && p.concentration > 0 && Number.isFinite(p.value))
    .sort((a, b) => a.concentration - b.concentration);

  const warnings: string[] = [];
  if (valid.length < 4) {
    warnings.push('Fewer than 4 positive concentration points; 3PL/4PL fit parameters are underdetermined.');
  }

  const concs = valid.map((p) => p.concentration);
  const logC = valid.map((p) => Math.log10(p.concentration));
  const ys = valid.map((p) => p.value);

  const minC = concs[0] ?? 0;
  const maxC = concs[concs.length - 1] ?? 0;
  const minLogC = logC[0] ?? 0;
  const maxLogC = logC[logC.length - 1] ?? 0;

  const yMin = ys.length > 0 ? Math.min(...ys) : 0;
  const yMax = ys.length > 0 ? Math.max(...ys) : 0;

  // Determine direction from low-conc vs high-conc means if auto
  let resolvedDir: 'increasing' | 'decreasing' = direction === 'auto' ? 'increasing' : direction;
  if (direction === 'auto' && valid.length >= 2) {
    const half = Math.max(1, Math.floor(valid.length / 3));
    const lowMean = ys.slice(0, half).reduce((s, v) => s + v, 0) / half;
    const highMean = ys.slice(-half).reduce((s, v) => s + v, 0) / half;
    resolvedDir = highMean >= lowMean ? 'increasing' : 'decreasing';
  }

  const maxObsEffect = resolvedDir === 'increasing' ? yMax : yMin;

  // Parameter vector:
  // 4PL: [bottom, top, logEc50, hillSlope]  (hillSlope > 0 for increasing, < 0 for decreasing)
  // 3PL: [bottom, top, logEc50]             (hillSlope fixed to +1 or -1)
  const fixedHill = resolvedDir === 'increasing' ? 1.0 : -1.0;

  const evalCurve = (lx: number, p: number[]): number => {
    const bottom = p[0];
    const top = p[1];
    const logEc = p[2];
    const h = model === '4PL' ? p[3] : fixedHill;
    const expArg = Math.max(-40, Math.min(40, (logEc - lx) * h));
    return bottom + (top - bottom) / (1 + Math.pow(10, expArg));
  };

  if (valid.length < 3 || maxLogC <= minLogC) {
    return {
      endpoint,
      groupLabel,
      model,
      direction: resolvedDir,
      converged: false,
      bottom: yMin,
      top: yMax,
      emax: resolvedDir === 'increasing' ? yMax : yMin,
      maxObservedEffect: maxObsEffect,
      relativeEc50: null,
      ec50Ci95: null,
      hillSlope: fixedHill,
      hillSlopeCi95: null,
      absoluteThreshold,
      absolutePotency: null,
      absolutePotencyExtrapolated: false,
      aucLogConc: null,
      rSquared: null,
      rmse: null,
      measuredMinConc: minC,
      measuredMaxConc: maxC,
      curveX: concs,
      curveY: ys,
      residuals: [],
      warnings,
    };
  }

  const midLogC = 0.5 * (minLogC + maxLogC);
  const starts: number[][] =
    model === '4PL'
      ? [
          [yMin, yMax, midLogC, fixedHill],
          [yMin, yMax, minLogC + 0.3 * (maxLogC - minLogC), fixedHill * 1.3],
          [yMin, yMax, minLogC + 0.7 * (maxLogC - minLogC), fixedHill * 0.8],
        ]
      : [
          [yMin, yMax, midLogC],
          [yMin, yMax, minLogC + 0.35 * (maxLogC - minLogC)],
          [yMin, yMax, minLogC + 0.65 * (maxLogC - minLogC)],
        ];

  const kParams = model === '4PL' ? 4 : 3;
  let bestP = starts[0];
  let bestSse = Infinity;
  let converged = false;

  const computeSse = (p: number[]) => {
    let s = 0;
    for (let i = 0; i < valid.length; i++) {
      const err = ys[i] - evalCurve(logC[i], p);
      s += err * err;
    }
    return s;
  };

  for (const init of starts) {
    let p = [...init];
    let sse = computeSse(p);
    let lambda = 1e-2;

    for (let iter = 0; iter < 120; iter++) {
      const JtJ = Array.from({ length: kParams }, () => new Array<number>(kParams).fill(0));
      const Jtr = new Array<number>(kParams).fill(0);

      for (let i = 0; i < valid.length; i++) {
        const lx = logC[i];
        const f0 = evalCurve(lx, p);
        const r = ys[i] - f0;
        const J = new Array<number>(kParams);
        for (let j = 0; j < kParams; j++) {
          const eps = Math.max(1e-6, Math.abs(p[j]) * 1e-5);
          const pPlus = [...p];
          pPlus[j] += eps;
          J[j] = (evalCurve(lx, pPlus) - f0) / eps;
        }
        for (let a = 0; a < kParams; a++) {
          Jtr[a] += J[a] * r;
          for (let b = 0; b < kParams; b++) JtJ[a][b] += J[a] * J[b];
        }
      }

      for (let a = 0; a < kParams; a++) JtJ[a][a] += lambda * (JtJ[a][a] + 1e-6);
      const step = solveLinearSystem(JtJ, Jtr);
      if (!step) {
        lambda *= 10;
        continue;
      }

      const cand = p.map((v, idx) => v + step[idx]);
      // Constrain logEc50 within reasonable 3-log buffer and hillSlope sign
      cand[2] = Math.max(minLogC - 3, Math.min(maxLogC + 3, cand[2]));
      if (model === '4PL') {
        if (resolvedDir === 'increasing') cand[3] = Math.max(0.15, Math.min(8, cand[3]));
        else cand[3] = Math.min(-0.15, Math.max(-8, cand[3]));
      }
      if (cand[1] < cand[0]) {
        const tmp = cand[0];
        cand[0] = cand[1];
        cand[1] = tmp;
      }

      const candSse = computeSse(cand);
      if (candSse < sse) {
        const relImp = (sse - candSse) / Math.max(1e-12, sse);
        p = cand;
        sse = candSse;
        lambda = Math.max(1e-7, lambda * 0.3);
        if (relImp < 1e-9) {
          converged = true;
          break;
        }
      } else {
        lambda = Math.min(1e6, lambda * 5);
      }
    }

    if (sse < bestSse) {
      bestSse = sse;
      bestP = p;
    }
  }

  const bottom = bestP[0];
  const top = bestP[1];
  const logEc50 = bestP[2];
  const hillSlope = model === '4PL' ? bestP[3] : fixedHill;
  const relativeEc50 = Math.pow(10, logEc50);

  if (relativeEc50 < minC || relativeEc50 > maxC) {
    warnings.push(
      `Relative ${resolvedDir === 'increasing' ? 'EC50' : 'IC50'} (${relativeEc50.toExponential(2)}) lies outside measured concentration range [${minC}, ${maxC}] — treat as extrapolated.`
    );
  }

  // Approximate 95% CIs via Jacobian covariance matrix
  let ec50Ci95: [number, number] | null = null;
  let hillSlopeCi95: [number, number] | null = null;
  const dof = valid.length - kParams;
  if (dof > 0) {
    const s2 = bestSse / dof;
    const JtJ = Array.from({ length: kParams }, () => new Array<number>(kParams).fill(0));
    for (let i = 0; i < valid.length; i++) {
      const lx = logC[i];
      const f0 = evalCurve(lx, bestP);
      const J = new Array<number>(kParams);
      for (let j = 0; j < kParams; j++) {
        const eps = Math.max(1e-6, Math.abs(bestP[j]) * 1e-5);
        const pp = [...bestP];
        pp[j] += eps;
        J[j] = (evalCurve(lx, pp) - f0) / eps;
      }
      for (let a = 0; a < kParams; a++) {
        for (let b = 0; b < kParams; b++) JtJ[a][b] += J[a] * J[b];
      }
    }
    for (let a = 0; a < kParams; a++) JtJ[a][a] += 1e-10;
    const cov = invertMatrix(JtJ);
    if (cov) {
      const tCrit = dof >= 10 ? 2.0 : 2.3;
      const seLogEc = Math.sqrt(Math.max(0, cov[2][2] * s2));
      if (Number.isFinite(seLogEc) && seLogEc < 3) {
        ec50Ci95 = [Math.pow(10, logEc50 - tCrit * seLogEc), Math.pow(10, logEc50 + tCrit * seLogEc)];
      }
      if (model === '4PL') {
        const seH = Math.sqrt(Math.max(0, cov[3][3] * s2));
        if (Number.isFinite(seH)) {
          hillSlopeCi95 = [hillSlope - tCrit * seH, hillSlope + tCrit * seH];
        }
      }
    }
  }

  // Absolute threshold potency (with explicit extrapolation check!)
  let absolutePotency: number | null = null;
  let absolutePotencyExtrapolated = false;
  if (absoluteThreshold !== null && top > bottom + 1e-9) {
    const ratio = (top - bottom) / (absoluteThreshold - bottom) - 1;
    if (ratio > 0) {
      const lxAbs = logEc50 - Math.log10(ratio) / hillSlope;
      const cAbs = Math.pow(10, lxAbs);
      if (Number.isFinite(cAbs) && cAbs > 0) {
        absolutePotency = cAbs;
        if (cAbs < minC || cAbs > maxC) {
          absolutePotencyExtrapolated = true;
          warnings.push(
            `Absolute threshold potency (y=${absoluteThreshold}) = ${cAbs.toExponential(2)} is EXTRAPOLATED outside measured range [${minC}, ${maxC}].`
          );
        }
      }
    } else {
      warnings.push(
        `Absolute response threshold (${absoluteThreshold}) is never crossed by fitted asymptotes [${bottom.toFixed(3)}, ${top.toFixed(3)}].`
      );
    }
  }

  const yMean = ys.reduce((s, v) => s + v, 0) / ys.length;
  const sst = ys.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const rSquared = sst > 1e-12 ? 1 - bestSse / sst : null;
  const rmse = Math.sqrt(bestSse / valid.length);

  // Smooth curve over log10 concentration grid + trapezoidal AUC in log10(C) space
  const curveX: number[] = [];
  const curveY: number[] = [];
  let aucLog = 0;
  const gridN = 80;
  for (let i = 0; i <= gridN; i++) {
    const lx = minLogC + ((maxLogC - minLogC) * i) / gridN;
    const c = Math.pow(10, lx);
    const y = evalCurve(lx, bestP);
    curveX.push(c);
    curveY.push(y);
    if (i > 0) {
      const dlx = (maxLogC - minLogC) / gridN;
      aucLog += 0.5 * (curveY[i] + curveY[i - 1]) * dlx;
    }
  }

  const residuals = valid.map((pt, idx) => {
    const fitted = evalCurve(logC[idx], bestP);
    return {
      concentration: pt.concentration,
      observed: pt.value,
      fitted,
      residual: pt.value - fitted,
    };
  });

  return {
    endpoint,
    groupLabel,
    model,
    direction: resolvedDir,
    converged,
    bottom,
    top,
    emax: resolvedDir === 'increasing' ? top : bottom,
    maxObservedEffect: maxObsEffect,
    relativeEc50,
    ec50Ci95,
    hillSlope,
    hillSlopeCi95,
    absoluteThreshold,
    absolutePotency,
    absolutePotencyExtrapolated,
    aucLogConc: aucLog,
    rSquared,
    rmse,
    measuredMinConc: minC,
    measuredMaxConc: maxC,
    curveX,
    curveY,
    residuals,
    warnings,
  };
}
