import { runFullAnalysisPipeline, type PipelineRunOptions } from './analysisPipeline';

export type WorkerRequestMessage = {
  type: 'RUN_PIPELINE';
  requestId: string;
  payload: Omit<PipelineRunOptions, 'onProgress' | 'excludedCellIds'> & { excludedCellIds?: number[] };
};

export type WorkerResponseMessage =
  | { type: 'PROGRESS'; requestId: string; pct: number; stage: string }
  | { type: 'RESULT'; requestId: string; bundle: ReturnType<typeof runFullAnalysisPipeline> }
  | { type: 'ERROR'; requestId: string; message: string };

self.onmessage = (event: MessageEvent<WorkerRequestMessage>) => {
  const msg = event.data;
  if (msg.type === 'RUN_PIPELINE') {
    try {
      const bundle = runFullAnalysisPipeline({
        ...msg.payload,
        excludedCellIds: new Set(msg.payload.excludedCellIds ?? []),
        onProgress: (pct, stage) => {
          self.postMessage({ type: 'PROGRESS', requestId: msg.requestId, pct, stage } satisfies WorkerResponseMessage);
        },
      });
      // Transfer large TypedArrays cleanly without extra copies
      const transferables: Transferable[] = [
        bundle.masks.cellLabels.buffer,
        bundle.masks.nucleusLabels.buffer,
        bundle.masks.membraneLabels.buffer,
        bundle.masks.intracellularLabels.buffer,
        bundle.masks.cytoplasmLabels.buffer,
        bundle.masks.adcPunctaLabels.buffer,
        bundle.masks.adcOrganelleOverlapMask.buffer,
        ...Object.values(bundle.masks.organelleLabels).map((arr) => arr.buffer),
      ];
      (self as unknown as Worker).postMessage(
        { type: 'RESULT', requestId: msg.requestId, bundle } satisfies WorkerResponseMessage,
        transferables
      );
    } catch (err) {
      self.postMessage({
        type: 'ERROR',
        requestId: msg.requestId,
        message: err instanceof Error ? err.message : String(err),
      } satisfies WorkerResponseMessage);
    }
  }
};
