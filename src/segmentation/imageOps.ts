import type { TypedPixelArray } from '../types';

export function toFloat32(src: TypedPixelArray): Float32Array {
  if (src instanceof Float32Array) return new Float32Array(src);
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = src[i];
  return out;
}

/** 1D normalized Gaussian kernel */
function makeGaussianKernel(sigma: number): Float32Array {
  const s = Math.max(0.25, sigma);
  const radius = Math.max(1, Math.ceil(s * 3));
  const kernel = new Float32Array(2 * radius + 1);
  let sum = 0;
  const inv2s2 = 1 / (2 * s * s);
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-i * i * inv2s2);
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  return kernel;
}

/** Separable 2D Gaussian smoothing with clamp-to-edge boundaries */
export function gaussianBlur2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigma: number
): Float32Array {
  if (sigma <= 0.1) return toFloat32(src);
  const kernel = makeGaussianKernel(sigma);
  const radius = (kernel.length - 1) >> 1;
  const tmp = new Float32Array(width * height);
  const out = new Float32Array(width * height);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = x + k < 0 ? 0 : x + k >= width ? width - 1 : x + k;
        acc += src[row + xx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = y + k < 0 ? 0 : y + k >= height ? height - 1 : y + k;
        acc += tmp[yy * width + x] * kernel[k + radius];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

/** Difference of Gaussians (bright blobs positive when sigmaLow < sigmaHigh) */
export function differenceOfGaussians2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigmaLow: number,
  sigmaHigh: number
): Float32Array {
  const g1 = gaussianBlur2D(src, width, height, sigmaLow);
  const g2 = gaussianBlur2D(src, width, height, sigmaHigh);
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = g1[i] - g2[i];
  return out;
}

/** Scale-normalized negative Laplacian of Gaussian: -sigma^2 * (I_xx + I_yy) so bright spots are positive */
export function laplacianOfGaussian2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigma: number
): Float32Array {
  const blurred = gaussianBlur2D(src, width, height, sigma);
  const out = new Float32Array(width * height);
  const scale = sigma * sigma;
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const c = blurred[row + x];
      const lap = blurred[row + xm] + blurred[row + xp] + blurred[ym * width + x] + blurred[yp * width + x] - 4 * c;
      out[row + x] = -scale * lap;
    }
  }
  return out;
}

/** Gradient magnitude of Gaussian-smoothed image */
export function gradientMagnitude2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigma: number
): Float32Array {
  const g = gaussianBlur2D(src, width, height, sigma);
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const gx = 0.5 * (g[row + xp] - g[row + xm]);
      const gy = 0.5 * (g[yp * width + x] - g[ym * width + x]);
      out[row + x] = Math.hypot(gx, gy);
    }
  }
  return out;
}

/** Hessian eigenvalues (lambda1 >= lambda2) at scale sigma */
export function hessianEigenvalues2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigma: number
): { lambda1: Float32Array; lambda2: Float32Array } {
  const g = gaussianBlur2D(src, width, height, sigma);
  const n = width * height;
  const lambda1 = new Float32Array(n);
  const lambda2 = new Float32Array(n);
  const s2 = sigma * sigma;

  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const c = g[row + x];
      const ixx = s2 * (g[row + xm] - 2 * c + g[row + xp]);
      const iyy = s2 * (g[ym * width + x] - 2 * c + g[yp * width + x]);
      const ixy =
        0.25 *
        s2 *
        (g[yp * width + xp] - g[yp * width + xm] - g[ym * width + xp] + g[ym * width + xm]);

      const trace = ixx + iyy;
      const disc = Math.sqrt(Math.max(0, (ixx - iyy) * (ixx - iyy) + 4 * ixy * ixy));
      lambda1[row + x] = 0.5 * (trace + disc);
      lambda2[row + x] = 0.5 * (trace - disc);
    }
  }
  return { lambda1, lambda2 };
}

/** Fast integral-image box mean & local standard deviation */
export function localMeanAndStd2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  radius: number
): { mean: Float32Array; std: Float32Array } {
  const w1 = width + 1;
  const h1 = height + 1;
  const sat = new Float64Array(w1 * h1);
  const satSq = new Float64Array(w1 * h1);

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    let rowSq = 0;
    const srcRow = y * width;
    const satRow = (y + 1) * w1;
    const prevRow = y * w1;
    for (let x = 0; x < width; x++) {
      const v = src[srcRow + x];
      rowSum += v;
      rowSq += v * v;
      sat[satRow + x + 1] = sat[prevRow + x + 1] + rowSum;
      satSq[satRow + x + 1] = satSq[prevRow + x + 1] + rowSq;
    }
  }

  const outMean = new Float32Array(width * height);
  const outStd = new Float32Array(width * height);
  const r = Math.max(1, Math.round(radius));

  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(height - 1, y + r);
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(width - 1, x + r);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        sat[(y1 + 1) * w1 + (x1 + 1)] -
        sat[y0 * w1 + (x1 + 1)] -
        sat[(y1 + 1) * w1 + x0] +
        sat[y0 * w1 + x0];
      const sumSq =
        satSq[(y1 + 1) * w1 + (x1 + 1)] -
        satSq[y0 * w1 + (x1 + 1)] -
        satSq[(y1 + 1) * w1 + x0] +
        satSq[y0 * w1 + x0];
      const m = sum / area;
      outMean[row + x] = m;
      outStd[row + x] = Math.sqrt(Math.max(0, sumSq / area - m * m));
    }
  }
  return { mean: outMean, std: outStd };
}

/** 2D Median filter (radius 1 = 3x3, radius 2 = 5x5) */
export function medianFilter2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  radius = 1
): Float32Array {
  const r = Math.max(1, Math.min(3, Math.round(radius)));
  const out = new Float32Array(width * height);
  const buf: number[] = new Array((2 * r + 1) * (2 * r + 1));

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let k = 0;
      for (let dy = -r; dy <= r; dy++) {
        const yy = Math.max(0, Math.min(height - 1, y + dy));
        const rOff = yy * width;
        for (let dx = -r; dx <= r; dx++) {
          const xx = Math.max(0, Math.min(width - 1, x + dx));
          buf[k++] = src[rOff + xx];
        }
      }
      buf.sort((a, b) => a - b);
      out[row + x] = buf[k >> 1];
    }
  }
  return out;
}

/** Remove isolated hot pixels exceeding local median + sigmaThreshold * localStd */
export function removeHotPixels2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  sigmaThreshold = 5
): Float32Array {
  const med = medianFilter2D(src, width, height, 1);
  const { std } = localMeanAndStd2D(src, width, height, 2);
  const out = toFloat32(src);
  for (let i = 0; i < out.length; i++) {
    if (out[i] - med[i] > sigmaThreshold * Math.max(1, std[i])) {
      out[i] = med[i];
    }
  }
  return out;
}

/** Separable 1D grayscale min/max filter for fast morphological opening (rolling-ball & white top-hat) */
function grayscaleMorph1D(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
  mode: 'min' | 'max'
): Float32Array {
  const r = Math.max(1, Math.round(radius));
  const tmp = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  const isMin = mode === 'min';

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let best = isMin ? Infinity : -Infinity;
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(width - 1, x + r);
      for (let xx = x0; xx <= x1; xx++) {
        const v = src[row + xx];
        if (isMin ? v < best : v > best) best = v;
      }
      tmp[row + x] = best;
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(height - 1, y + r);
    for (let x = 0; x < width; x++) {
      let best = isMin ? Infinity : -Infinity;
      for (let yy = y0; yy <= y1; yy++) {
        const v = tmp[yy * width + x];
        if (isMin ? v < best : v > best) best = v;
      }
      out[row + x] = best;
    }
  }
  return out;
}

/** Morphological opening background estimation (rolling-ball approximation) */
export function rollingBallBackground2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  radiusPx: number
): Float32Array {
  const f = toFloat32(src);
  const eroded = grayscaleMorph1D(f, width, height, radiusPx, 'min');
  const opened = grayscaleMorph1D(eroded, width, height, radiusPx, 'max');
  return gaussianBlur2D(opened, width, height, Math.max(1, radiusPx * 0.35));
}

/** White Top-Hat transform: src - opening(src, radius) to enhance bright spots on uneven background */
export function whiteTopHat2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  radiusPx: number
): Float32Array {
  const f = toFloat32(src);
  const eroded = grayscaleMorph1D(f, width, height, radiusPx, 'min');
  const opened = grayscaleMorph1D(eroded, width, height, radiusPx, 'max');
  const out = new Float32Array(f.length);
  for (let i = 0; i < f.length; i++) out[i] = Math.max(0, f[i] - opened[i]);
  return out;
}

/** Subpixel bilinear chromatic shift (dx, dy in pixels) */
export function shiftImage2D(
  src: Float32Array | TypedPixelArray,
  width: number,
  height: number,
  dx: number,
  dy: number
): Float32Array {
  if (Math.abs(dx) < 1e-6 && Math.abs(dy) < 1e-6) return toFloat32(src);
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const sy = y - dy;
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(height - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const sx = x - dx;
      const x0 = Math.max(0, Math.min(width - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(width - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));
      const v00 = src[y0 * width + x0];
      const v10 = src[y0 * width + x1];
      const v01 = src[y1 * width + x0];
      const v11 = src[y1 * width + x1];
      out[row + x] =
        v00 * (1 - fx) * (1 - fy) +
        v10 * fx * (1 - fy) +
        v01 * (1 - fx) * fy +
        v11 * fx * fy;
    }
  }
  return out;
}

/** Otsu optimal threshold on arbitrary numeric array (256-bin or 1024-bin histogram over active range) */
export function computeOtsuThreshold(
  values: ArrayLike<number>,
  mask?: Uint8Array | Int32Array,
  numBins = 512
): number {
  let min = Infinity;
  let max = -Infinity;
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    if (mask && mask[i] === 0) continue;
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
    total++;
  }
  if (total === 0 || max <= min) return Number.isFinite(min) ? min : 0;

  const hist = new Float64Array(numBins);
  const scale = (numBins - 1) / (max - min);
  for (let i = 0; i < values.length; i++) {
    if (mask && mask[i] === 0) continue;
    const bin = Math.max(0, Math.min(numBins - 1, Math.floor((values[i] - min) * scale)));
    hist[bin]++;
  }

  let sumAll = 0;
  for (let b = 0; b < numBins; b++) sumAll += b * hist[b];

  let wB = 0;
  let sumB = 0;
  let bestVar = -1;
  let bestBin = 0;

  for (let b = 0; b < numBins - 1; b++) {
    wB += hist[b];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += b * hist[b];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const betweenVar = wB * wF * (mB - mF) * (mB - mF);
    if (betweenVar > bestVar) {
      bestVar = betweenVar;
      bestBin = b;
    }
  }

  return min + ((bestBin + 0.5) / scale);
}

/**
 * Exact O(N) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher, 2012).
 * Computes Euclidean distance from every foreground pixel (mask[i] !== 0) to the nearest zero pixel.
 */
export function euclideanDistanceTransform2D(
  foregroundMask: Uint8Array | Int32Array,
  width: number,
  height: number
): Float32Array {
  const INF = 1e18;
  const n = width * height;
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    f[i] = foregroundMask[i] !== 0 ? INF : 0;
  }

  const maxDim = Math.max(width, height);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);
  const d = new Float64Array(maxDim);

  const edt1D = (input: Float64Array, len: number, offset: number, stride: number) => {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;

    for (let q = 1; q < len; q++) {
      const fq = input[offset + q * stride];
      let s = ((fq + q * q) - (input[offset + v[k] * stride] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = ((fq + q * q) - (input[offset + v[k] * stride] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }

    k = 0;
    for (let q = 0; q < len; q++) {
      while (z[k + 1] < q) k++;
      const dq = q - v[k];
      d[q] = dq * dq + input[offset + v[k] * stride];
    }

    for (let q = 0; q < len; q++) {
      input[offset + q * stride] = d[q];
    }
  };

  // Transform along columns then rows
  for (let x = 0; x < width; x++) {
    edt1D(f, height, x, width);
  }
  for (let y = 0; y < height; y++) {
    edt1D(f, width, y * width, 1);
  }

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = f[i] >= INF * 0.5 ? Math.hypot(width, height) : Math.sqrt(Math.max(0, f[i]));
  }
  return out;
}

/** Exact EDT from every pixel to the nearest foreground pixel (0 inside foreground, >0 outside) */
export function distanceToForeground2D(
  foregroundMask: Uint8Array | Int32Array,
  width: number,
  height: number
): Float32Array {
  const inverted = new Uint8Array(width * height);
  for (let i = 0; i < inverted.length; i++) {
    inverted[i] = foregroundMask[i] === 0 ? 1 : 0;
  }
  return euclideanDistanceTransform2D(inverted, width, height);
}

/** Binary dilation with circular structuring element via exact EDT */
export function binaryDilate2D(mask: Uint8Array, width: number, height: number, radiusPx: number): Uint8Array {
  if (radiusPx <= 0) return new Uint8Array(mask);
  const dist = distanceToForeground2D(mask, width, height);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    out[i] = dist[i] <= radiusPx ? 1 : 0;
  }
  return out;
}

/** Binary erosion with circular structuring element via exact EDT */
export function binaryErode2D(mask: Uint8Array, width: number, height: number, radiusPx: number): Uint8Array {
  if (radiusPx <= 0) return new Uint8Array(mask);
  const dist = euclideanDistanceTransform2D(mask, width, height);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    out[i] = dist[i] > radiusPx ? 1 : 0;
  }
  return out;
}

export function binaryOpen2D(mask: Uint8Array, width: number, height: number, radiusPx: number): Uint8Array {
  if (radiusPx <= 0) return new Uint8Array(mask);
  return binaryDilate2D(binaryErode2D(mask, width, height, radiusPx), width, height, radiusPx);
}

export function binaryClose2D(mask: Uint8Array, width: number, height: number, radiusPx: number): Uint8Array {
  if (radiusPx <= 0) return new Uint8Array(mask);
  return binaryErode2D(binaryDilate2D(mask, width, height, radiusPx), width, height, radiusPx);
}

/** Fill enclosed holes inside binary foreground regions via border flood fill */
export function fillBinaryHoles2D(mask: Uint8Array, width: number, height: number): Uint8Array {
  const n = width * height;
  const outside = new Uint8Array(n);
  const queue = new Int32Array(n);
  let head = 0;
  let tail = 0;

  const enqueue = (idx: number) => {
    if (mask[idx] === 0 && outside[idx] === 0) {
      outside[idx] = 1;
      queue[tail++] = idx;
    }
  };

  for (let x = 0; x < width; x++) {
    enqueue(x);
    enqueue((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    enqueue(y * width);
    enqueue(y * width + (width - 1));
  }

  while (head < tail) {
    const p = queue[head++];
    const x = p % width;
    const y = (p - x) / width;
    if (x > 0) enqueue(p - 1);
    if (x + 1 < width) enqueue(p + 1);
    if (y > 0) enqueue(p - width);
    if (y + 1 < height) enqueue(p + width);
  }

  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = outside[i] === 0 ? 1 : 0;
  }
  return out;
}

/** 2D Connected-Component Labeling (4- or 8-connectivity) */
export function connectedComponents2D(
  binaryMask: Uint8Array,
  width: number,
  height: number,
  connectivity: 4 | 8 = 8
): { labels: Int32Array; count: number } {
  const n = width * height;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  let label = 0;
  const dx = connectivity === 8 ? [-1, 0, 1, -1, 1, -1, 0, 1] : [-1, 1, 0, 0];
  const dy = connectivity === 8 ? [-1, -1, -1, 0, 0, 1, 1, 1] : [0, 0, -1, 1];

  for (let i = 0; i < n; i++) {
    if (binaryMask[i] === 0 || labels[i] !== 0) continue;
    label++;
    labels[i] = label;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;

    while (head < tail) {
      const p = queue[head++];
      const x = p % width;
      const y = (p - x) / width;
      for (let d = 0; d < dx.length; d++) {
        const nx = x + dx[d];
        const ny = y + dy[d];
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const np = ny * width + nx;
        if (binaryMask[np] !== 0 && labels[np] === 0) {
          labels[np] = label;
          queue[tail++] = np;
        }
      }
    }
  }
  return { labels, count: label };
}

/** 3D Connected-Component Labeling (6-connectivity) over flattened Z*Y*X volume */
export function connectedComponents3D(
  binaryVolume: Uint8Array,
  width: number,
  height: number,
  depth: number
): { labels: Int32Array; count: number } {
  const planeSize = width * height;
  const n = planeSize * depth;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  let label = 0;

  for (let i = 0; i < n; i++) {
    if (binaryVolume[i] === 0 || labels[i] !== 0) continue;
    label++;
    labels[i] = label;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;

    while (head < tail) {
      const p = queue[head++];
      const z = Math.floor(p / planeSize);
      const rem = p - z * planeSize;
      const y = Math.floor(rem / width);
      const x = rem - y * width;

      const tryNeighbor = (np: number) => {
        if (binaryVolume[np] !== 0 && labels[np] === 0) {
          labels[np] = label;
          queue[tail++] = np;
        }
      };

      if (x > 0) tryNeighbor(p - 1);
      if (x + 1 < width) tryNeighbor(p + 1);
      if (y > 0) tryNeighbor(p - width);
      if (y + 1 < height) tryNeighbor(p + width);
      if (z > 0) tryNeighbor(p - planeSize);
      if (z + 1 < depth) tryNeighbor(p + planeSize);
    }
  }
  return { labels, count: label };
}

/** Min-heap priority queue for fast seeded watershed */
class MinHeap {
  private keys: Float32Array;
  private vals: Int32Array;
  public size = 0;

  constructor(capacity = 4096) {
    this.keys = new Float32Array(capacity);
    this.vals = new Int32Array(capacity);
  }

  private grow() {
    const newCap = this.keys.length * 2;
    const nk = new Float32Array(newCap);
    const nv = new Int32Array(newCap);
    nk.set(this.keys);
    nv.set(this.vals);
    this.keys = nk;
    this.vals = nv;
  }

  push(key: number, val: number) {
    if (this.size >= this.keys.length) this.grow();
    let i = this.size++;
    this.keys[i] = key;
    this.vals[i] = val;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.keys[parent] <= this.keys[i]) break;
      const tk = this.keys[parent];
      const tv = this.vals[parent];
      this.keys[parent] = this.keys[i];
      this.vals[parent] = this.vals[i];
      this.keys[i] = tk;
      this.vals[i] = tv;
      i = parent;
    }
  }

  pop(): number {
    const res = this.vals[0];
    this.size--;
    if (this.size > 0) {
      this.keys[0] = this.keys[this.size];
      this.vals[0] = this.vals[this.size];
      let i = 0;
      while (true) {
        const l = 2 * i + 1;
        const r = l + 1;
        let smallest = i;
        if (l < this.size && this.keys[l] < this.keys[smallest]) smallest = l;
        if (r < this.size && this.keys[r] < this.keys[smallest]) smallest = r;
        if (smallest === i) break;
        const tk = this.keys[smallest];
        const tv = this.vals[smallest];
        this.keys[smallest] = this.keys[i];
        this.vals[smallest] = this.vals[i];
        this.keys[i] = tk;
        this.vals[i] = tv;
        i = smallest;
      }
    }
    return res;
  }
}

/**
 * Seeded priority-queue Watershed (Meyer's algorithm).
 * Floods lower-priority (smaller `elevation[p]`) pixels first within `allowedMask`.
 */
export function seededWatershed2D(
  elevation: Float32Array,
  seeds: Int32Array,
  allowedMask: Uint8Array,
  width: number,
  height: number
): Int32Array {
  const n = width * height;
  const labels = new Int32Array(seeds);
  const visited = new Uint8Array(n);
  const heap = new MinHeap(Math.max(1024, Math.floor(n / 8)));

  const dx = [-1, 1, 0, 0];
  const dy = [0, 0, -1, 1];

  // Seed boundary pixels into heap
  for (let p = 0; p < n; p++) {
    if (labels[p] > 0) {
      visited[p] = 1;
      const x = p % width;
      const y = (p - x) / width;
      for (let d = 0; d < 4; d++) {
        const nx = x + dx[d];
        const ny = y + dy[d];
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const np = ny * width + nx;
        if (allowedMask[np] !== 0 && labels[np] === 0 && visited[np] === 0) {
          visited[np] = 1;
          heap.push(elevation[np], np);
        }
      }
    }
  }

  while (heap.size > 0) {
    const p = heap.pop();
    const x = p % width;
    const y = (p - x) / width;

    // Assign label of lowest-elevation labeled neighbor
    let bestLabel = 0;
    let bestElev = Infinity;
    for (let d = 0; d < 4; d++) {
      const nx = x + dx[d];
      const ny = y + dy[d];
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const np = ny * width + nx;
      if (labels[np] > 0 && elevation[np] < bestElev) {
        bestElev = elevation[np];
        bestLabel = labels[np];
      }
    }
    if (bestLabel === 0) continue;
    labels[p] = bestLabel;

    for (let d = 0; d < 4; d++) {
      const nx = x + dx[d];
      const ny = y + dy[d];
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const np = ny * width + nx;
      if (allowedMask[np] !== 0 && labels[np] === 0 && visited[np] === 0) {
        visited[np] = 1;
        heap.push(elevation[np], np);
      }
    }
  }

  return labels;
}
