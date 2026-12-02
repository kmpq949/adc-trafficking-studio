import type { LocalEngineStatus, SegmentationProviderId, TypedPixelArray } from '../types';
import { connectedComponents2D } from './imageOps';

export interface OnnxModelHandle {
  filename: string;
  sha256: string;
  inputName: string;
  outputName: string;
  inputShape: readonly (number | string)[];
  executionProvider: 'webgpu' | 'wasm';
  session: unknown;
}

export interface LocalCellposeRequest {
  image: Float32Array;
  nuclearImage?: Float32Array;
  width: number;
  height: number;
  modelType: string;
  diameter: number | null;
  flowThreshold: number;
  cellprobThreshold: number;
  minSize: number;
  useGpu: boolean;
}

export interface LocalIlastikRequest {
  channels: Float32Array[];
  width: number;
  height: number;
  projectPath: string;
  selectedClassIndex: number;
  probabilityThreshold: number;
  watershedSeparate: boolean;
}

/**
 * Probe the optional workstation-local Python companion service (default http://127.0.0.1:8765).
 * Never fabricates availability: returns explicit `cellposeAvailable: false` and `ilastikAvailable: false`
 * when unreachable or when those engines are not installed locally.
 */
export async function probeLocalEngine(baseUrl = 'http://127.0.0.1:8765'): Promise<LocalEngineStatus> {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 2500);
    const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/capabilities`, {
      method: 'GET',
      signal: controller.signal,
    });
    clearTimeout(timeout);

    if (!res.ok) {
      return {
        connected: false,
        url: baseUrl,
        cellposeAvailable: false,
        ilastikAvailable: false,
        error: `HTTP ${res.status} from local engine`,
      };
    }
    const data = await res.json();
    return {
      connected: true,
      url: baseUrl,
      version: data.version,
      device: data.device,
      gpuAvailable: Boolean(data.gpu_available),
      cellposeAvailable: Boolean(data.cellpose?.available),
      cellposeVersion: data.cellpose?.version ?? undefined,
      ilastikAvailable: Boolean(data.ilastik?.available),
      ilastikVersion: data.ilastik?.version ?? undefined,
      packages: data.packages ?? {},
    };
  } catch (err) {
    return {
      connected: false,
      url: baseUrl,
      cellposeAvailable: false,
      ilastikAvailable: false,
      error: err instanceof Error ? err.message : 'Local computational engine unreachable',
    };
  }
}

/** Execute real native Cellpose through the local Python companion engine */
export async function runLocalCellpose(
  baseUrl: string,
  req: LocalCellposeRequest
): Promise<{
  labels: Int32Array;
  cellposeVersion: string;
  modelUsed: string;
  deviceUsed: string;
  elapsedMs: number;
}> {
  const form = new FormData();
  const imgBytes = new Uint8Array(req.image.buffer, req.image.byteOffset, req.image.byteLength).slice();
  form.append('image_f32', new Blob([imgBytes], { type: 'application/octet-stream' }), 'image.f32');
  if (req.nuclearImage) {
    const nucBytes = new Uint8Array(
      req.nuclearImage.buffer,
      req.nuclearImage.byteOffset,
      req.nuclearImage.byteLength
    ).slice();
    form.append('nuclear_f32', new Blob([nucBytes], { type: 'application/octet-stream' }), 'nuclear.f32');
  }
  form.append('width', String(req.width));
  form.append('height', String(req.height));
  form.append('model_type', req.modelType);
  if (req.diameter !== null) form.append('diameter', String(req.diameter));
  form.append('flow_threshold', String(req.flowThreshold));
  form.append('cellprob_threshold', String(req.cellprobThreshold));
  form.append('min_size', String(req.minSize));
  form.append('use_gpu', String(req.useGpu));

  const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/cellpose/segment`, {
    method: 'POST',
    body: form,
  });

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Native Cellpose failed (HTTP ${res.status}): ${detail}`);
  }
  const json = await res.json();
  const binStr = atob(json.labels_int32_b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  const labels = new Int32Array(bytes.buffer);
  return {
    labels,
    cellposeVersion: json.cellpose_version,
    modelUsed: json.model_used,
    deviceUsed: json.device_used,
    elapsedMs: json.elapsed_ms,
  };
}

/** Execute real native ilastik headless pixel classification through local Python companion engine */
export async function runLocalIlastik(
  baseUrl: string,
  req: LocalIlastikRequest
): Promise<{
  probabilityMap: Float32Array;
  labels: Int32Array;
  ilastikVersion: string;
  projectChecksum: string;
  elapsedMs: number;
}> {
  const form = new FormData();
  req.channels.forEach((ch, idx) => {
    const b = new Uint8Array(ch.buffer, ch.byteOffset, ch.byteLength).slice();
    form.append('channels_f32', new Blob([b], { type: 'application/octet-stream' }), `ch_${idx}.f32`);
  });
  form.append('width', String(req.width));
  form.append('height', String(req.height));
  form.append('project_path', req.projectPath);
  form.append('selected_class_index', String(req.selectedClassIndex));
  form.append('probability_threshold', String(req.probabilityThreshold));
  form.append('watershed_separate', String(req.watershedSeparate));

  const res = await fetch(`${baseUrl.replace(/\/$/, '')}/api/ilastik/predict`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Native ilastik failed (HTTP ${res.status}): ${detail}`);
  }
  const json = await res.json();

  const decodeB64 = (b64: string) => {
    const s = atob(b64);
    const arr = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) arr[i] = s.charCodeAt(i);
    return arr.buffer;
  };

  return {
    probabilityMap: new Float32Array(decodeB64(json.probability_f32_b64)),
    labels: new Int32Array(decodeB64(json.labels_int32_b64)),
    ilastikVersion: json.ilastik_version,
    projectChecksum: json.project_checksum,
    elapsedMs: json.elapsed_ms,
  };
}

/**
 * Load a user-provided local `.onnx` segmentation model using ONNX Runtime Web.
 * Prefers WebGPU when available, falling back automatically to WASM CPU.
 * Explicitly distinguished from native Cellpose.
 */
export async function loadLocalOnnxModel(
  fileBuffer: ArrayBuffer,
  filename: string,
  sha256: string
): Promise<OnnxModelHandle> {
  const ort = await import('onnxruntime-web');
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
  let session: Awaited<ReturnType<typeof ort.InferenceSession.create>>;
  let executionProvider: 'webgpu' | 'wasm' = 'wasm';

  if (hasWebGpu) {
    try {
      session = await ort.InferenceSession.create(new Uint8Array(fileBuffer), {
        executionProviders: ['webgpu', 'wasm'],
      });
      executionProvider = 'webgpu';
    } catch {
      session = await ort.InferenceSession.create(new Uint8Array(fileBuffer), {
        executionProviders: ['wasm'],
      });
      executionProvider = 'wasm';
    }
  } else {
    session = await ort.InferenceSession.create(new Uint8Array(fileBuffer), {
      executionProviders: ['wasm'],
    });
  }

  const inputName = session.inputNames[0] ?? 'input';
  const outputName = session.outputNames[0] ?? 'output';
  return {
    filename,
    sha256,
    inputName,
    outputName,
    inputShape: [1, 1, 'H', 'W'],
    executionProvider,
    session,
  };
}

/** Run inference on a loaded local ONNX model expecting NCHW [1, C, H, W] input */
export async function runOnnxSegmentation(
  handle: OnnxModelHandle,
  planes: TypedPixelArray[],
  width: number,
  height: number,
  probabilityThreshold = 0.5
): Promise<{ probabilityMap: Float32Array; labels: Int32Array }> {
  const ort = await import('onnxruntime-web');
  const c = planes.length;
  const n = width * height;
  const inputData = new Float32Array(c * n);

  for (let ch = 0; ch < c; ch++) {
    const src = planes[ch];
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      if (src[i] < min) min = src[i];
      if (src[i] > max) max = src[i];
    }
    const denom = max > min ? max - min : 1;
    const offset = ch * n;
    for (let i = 0; i < n; i++) {
      inputData[offset + i] = (src[i] - min) / denom;
    }
  }

  const tensor = new ort.Tensor('float32', inputData, [1, c, height, width]);
  const session = handle.session as { run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: Float32Array }>> };
  const outputs = await session.run({ [handle.inputName]: tensor });
  const rawOut = outputs[handle.outputName]?.data;
  if (!rawOut || rawOut.length < n) {
    throw new Error(`ONNX model output size (${rawOut?.length ?? 0}) smaller than image pixels (${n})`);
  }

  const prob = new Float32Array(n);
  const bin = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const v = rawOut[i];
    // Apply sigmoid if output appears to be logits outside [0, 1]
    const p = v < 0 || v > 1 ? 1 / (1 + Math.exp(-v)) : v;
    prob[i] = p;
    bin[i] = p >= probabilityThreshold ? 1 : 0;
  }

  const cc = connectedComponents2D(bin, width, height, 8);
  return { probabilityMap: prob, labels: cc.labels };
}

export const SEGMENTATION_PROVIDER_LABELS: Record<
  SegmentationProviderId,
  { name: string; mode: 'Browser' | 'Local Python Engine'; description: string }
> = {
  classical: {
    name: 'Classical Browser Segmentation',
    mode: 'Browser',
    description: 'Otsu/Adaptive thresholding + exact EDT + nuclear-seeded & membrane-guided watershed.',
  },
  'browser-pixel-classifier': {
    name: 'Browser-Native Trainable Pixel Classifier',
    mode: 'Browser',
    description: 'Interactive ilastik-inspired Random Forest trained locally on user scribbles (not native ilastik).',
  },
  onnx: {
    name: 'Local ONNX Model (WebGPU / WASM)',
    mode: 'Browser',
    description: 'User-supplied local .onnx segmentation model via ONNX Runtime Web (distinct from native Cellpose).',
  },
  'local-cellpose': {
    name: 'Native Cellpose (Local Engine)',
    mode: 'Local Python Engine',
    description: 'Actual installed Python Cellpose package via local FastAPI companion service.',
  },
  'local-ilastik': {
    name: 'Native ilastik (Local Engine)',
    mode: 'Local Python Engine',
    description: 'Headless execution of user-trained .ilp projects via local ilastik installation.',
  },
  'imported-mask': {
    name: 'Imported Labeled Mask',
    mode: 'Browser',
    description: 'Pre-computed integer label mask imported from TIFF/PNG.',
  },
};
