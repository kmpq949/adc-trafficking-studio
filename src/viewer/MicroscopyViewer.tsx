import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Layers,
  Columns,
  SplitSquareHorizontal,
  MousePointer2,
  Paintbrush,
  Eraser,
  Pentagon,
  Scissors,
  Combine,
  Trash2,
  Tag,
  Undo2,
  Redo2,
  Sparkles,
  Download,
} from 'lucide-react';
import type {
  AnalysisResultsBundle,
  MicroscopyDataset,
  PixelClassifierClass,
  PixelScribbleStroke,
} from '../types';
import { getActiveChannelPlane } from '../importers/datasetImporter';

export type ViewerViewMode = 'composite' | 'side_by_side' | 'split_wipe';

export type ViewerTool =
  | 'inspect'
  | 'brush'
  | 'eraser'
  | 'polygon'
  | 'split'
  | 'merge'
  | 'delete'
  | 'relabel'
  | 'ai_scribble';

export type EditableMaskTarget = 'cells' | 'nuclei' | 'adc_puncta' | 'primary_organelle';

export interface OverlayVisibility {
  nuclei: boolean;
  cells: boolean;
  membrane: boolean;
  organelles: boolean;
  adcPuncta: boolean;
  colocOverlap: boolean;
  associations: boolean;
  objectIds: boolean;
  aiProbability: boolean;
}

export interface MicroscopyViewerProps {
  dataset: MicroscopyDataset;
  bundle: AnalysisResultsBundle | null;
  overlays: OverlayVisibility;
  onToggleOverlay: (key: keyof OverlayVisibility) => void;
  activeTool: ViewerTool;
  onChangeTool: (tool: ViewerTool) => void;
  editTarget: EditableMaskTarget;
  onChangeEditTarget: (target: EditableMaskTarget) => void;
  brushRadius: number;
  onChangeBrushRadius: (r: number) => void;
  selectedCellId: number | null;
  selectedPunctumId: number | null;
  onSelectCell: (id: number | null) => void;
  onSelectPunctum: (id: number | null) => void;
  // Manual mask editing callbacks
  onApplyBrush: (x: number, y: number, erase: boolean) => void;
  onApplyPolygon: (points: Array<{ x: number; y: number }>) => void;
  onApplySplitLine: (p1: { x: number; y: number }, p2: { x: number; y: number }) => void;
  onApplyMerge: (idA: number, idB: number) => void;
  onApplyDelete: (id: number) => void;
  onApplyRelabel: (oldId: number, newId: number) => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  // AI Pixel Classifier scribble painting
  aiClasses: PixelClassifierClass[];
  activeAiClassId: number;
  scribbles: PixelScribbleStroke[];
  onAddScribble: (stroke: PixelScribbleStroke) => void;
  aiProbabilityMap: Float32Array | null;
  // Z/T controls
  onChangeZ: (z: number) => void;
  onChangeT: (t: number) => void;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const num = parseInt(clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function isMaskBoundary(mask: Int32Array, width: number, height: number, x: number, y: number): boolean {
  const p = y * width + x;
  const id = mask[p];
  if (id <= 0) return false;
  if (x === 0 || x === width - 1 || y === 0 || y === height - 1) return true;
  return (
    mask[p - 1] !== id ||
    mask[p + 1] !== id ||
    mask[p - width] !== id ||
    mask[p + width] !== id
  );
}

export const MicroscopyViewer: React.FC<MicroscopyViewerProps> = ({
  dataset,
  bundle,
  overlays,
  onToggleOverlay,
  activeTool,
  onChangeTool,
  editTarget,
  onChangeEditTarget,
  brushRadius,
  onChangeBrushRadius,
  selectedCellId,
  selectedPunctumId,
  onSelectCell,
  onSelectPunctum,
  onApplyBrush,
  onApplyPolygon,
  onApplySplitLine,
  onApplyMerge,
  onApplyDelete,
  onApplyRelabel,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  aiClasses,
  activeAiClassId,
  scribbles,
  onAddScribble,
  aiProbabilityMap,
  onChangeZ,
  onChangeT,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const [viewMode, setViewMode] = useState<ViewerViewMode>('composite');
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [zoom, setZoom] = useState(1.6);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [cursorInfo, setCursorInfo] = useState<{
    x: number;
    y: number;
    values: Array<{ name: string; color: string; value: number }>;
    cellId: number | null;
    punctumId: number | null;
  } | null>(null);

  const [polyPoints, setPolyPoints] = useState<Array<{ x: number; y: number }>>([]);
  const [splitStart, setSplitStart] = useState<{ x: number; y: number } | null>(null);
  const [mergeFirstId, setMergeFirstId] = useState<number | null>(null);
  const currentScribbleRef = useRef<Array<{ x: number; y: number }>>([]);

  // Extract active planes once per dataset/Z/T/representation update (raw values untouched)
  const activePlanes = useMemo(() => {
    return dataset.channels.map((ch) => ({
      ch,
      plane: getActiveChannelPlane(dataset, ch.index),
    }));
  }, [dataset]);

  const activeMaskForEdit = useMemo(() => {
    if (!bundle) return null;
    if (editTarget === 'cells') return bundle.masks.cellLabels;
    if (editTarget === 'nuclei') return bundle.masks.nucleusLabels;
    if (editTarget === 'adc_puncta') return bundle.masks.adcPunctaLabels;
    const firstOrg = Object.values(bundle.masks.organelleLabels)[0] ?? null;
    return firstOrg;
  }, [bundle, editTarget]);

  // Render composite + overlays onto canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { width, height } = dataset;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(width, height);
    const rgba = imgData.data;
    const n = width * height;

    // 1. Additive multichannel fluorescence compositing (display LUT + gamma only!)
    const rBuf = new Float32Array(n);
    const gBuf = new Float32Array(n);
    const bBuf = new Float32Array(n);

    for (const { ch, plane } of activePlanes) {
      if (!ch.visible) continue;
      const [cr, cg, cb] = hexToRgb(ch.color);
      const lo = ch.displayMin;
      const span = Math.max(1e-6, ch.displayMax - lo);
      const invGamma = 1 / Math.max(0.1, ch.gamma || 1.0);

      for (let i = 0; i < n; i++) {
        let norm = (plane[i] - lo) / span;
        if (norm <= 0) continue;
        if (norm > 1) norm = 1;
        if (invGamma !== 1) norm = Math.pow(norm, invGamma);
        rBuf[i] += norm * cr;
        gBuf[i] += norm * cg;
        bBuf[i] += norm * cb;
      }
    }

    for (let i = 0; i < n; i++) {
      const o = i * 4;
      rgba[o] = Math.min(255, rBuf[i]);
      rgba[o + 1] = Math.min(255, gBuf[i]);
      rgba[o + 2] = Math.min(255, bBuf[i]);
      rgba[o + 3] = 255;
    }

    const splitPixelX = viewMode === 'split_wipe' ? Math.round(width * splitRatio) : 0;

    // 2. AI Probability Heatmap Overlay
    if (overlays.aiProbability && aiProbabilityMap && aiProbabilityMap.length === n) {
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = splitPixelX; x < width; x++) {
          const p = row + x;
          const prob = aiProbabilityMap[p];
          if (prob > 0.25) {
            const alpha = Math.min(0.65, (prob - 0.25) * 0.85);
            const o = p * 4;
            rgba[o] = rgba[o] * (1 - alpha) + 20 * alpha;
            rgba[o + 1] = rgba[o + 1] * (1 - alpha) + 220 * alpha;
            rgba[o + 2] = rgba[o + 2] * (1 - alpha) + 200 * alpha;
          }
        }
      }
    }

    // 3. Synchronized Segmentation & Compartment Overlays
    if (bundle) {
      const { masks } = bundle;
      const primaryOrgMask = Object.values(masks.organelleLabels)[0] ?? null;

      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = splitPixelX; x < width; x++) {
          const p = row + x;
          const o = p * 4;

          if (overlays.membrane && masks.membraneLabels[p] > 0) {
            rgba[o] = rgba[o] * 0.65 + 6 * 0.35;
            rgba[o + 1] = rgba[o + 1] * 0.65 + 182 * 0.35;
            rgba[o + 2] = rgba[o + 2] * 0.65 + 212 * 0.35;
          }
          if (overlays.colocOverlap && masks.adcOrganelleOverlapMask[p] > 0) {
            rgba[o] = 250;
            rgba[o + 1] = 204;
            rgba[o + 2] = 21;
          }
          if (overlays.cells && isMaskBoundary(masks.cellLabels, width, height, x, y)) {
            const isSel = selectedCellId !== null && masks.cellLabels[p] === selectedCellId;
            rgba[o] = isSel ? 45 : 226;
            rgba[o + 1] = isSel ? 212 : 232;
            rgba[o + 2] = isSel ? 191 : 240;
          }
          if (overlays.nuclei && isMaskBoundary(masks.nucleusLabels, width, height, x, y)) {
            rgba[o] = 96;
            rgba[o + 1] = 165;
            rgba[o + 2] = 250;
          }
          if (overlays.organelles && primaryOrgMask && isMaskBoundary(primaryOrgMask, width, height, x, y)) {
            rgba[o] = 248;
            rgba[o + 1] = 113;
            rgba[o + 2] = 113;
          }
          if (overlays.adcPuncta && isMaskBoundary(masks.adcPunctaLabels, width, height, x, y)) {
            const isSel = selectedPunctumId !== null && masks.adcPunctaLabels[p] === selectedPunctumId;
            rgba[o] = isSel ? 250 : 74;
            rgba[o + 1] = isSel ? 204 : 222;
            rgba[o + 2] = isSel ? 21 : 128;
          }
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);

    // 4. Vector overlays: object association lines, IDs, scribbles, active polygon/split line
    if (bundle && overlays.associations) {
      const primaryAssoc = Object.values(bundle.objectColocByOrganelle)[0];
      const primaryOrgs = Object.values(bundle.organellesByChannel)[0] ?? [];
      const orgMap = new Map(primaryOrgs.map((o) => [o.id, o]));
      const punctaMap = new Map(bundle.adcPuncta.map((p) => [p.id, p]));

      if (primaryAssoc) {
        ctx.save();
        ctx.lineWidth = 1;
        for (const rec of primaryAssoc.associations) {
          if (!rec.isAssociatedOverall || rec.primaryOrganelleId === null) continue;
          const pt = punctaMap.get(rec.adcPunctumId);
          const org = orgMap.get(rec.primaryOrganelleId);
          if (!pt || !org) continue;
          if (viewMode === 'split_wipe' && pt.centroidX < splitPixelX) continue;
          ctx.strokeStyle = rec.adcPunctumId === selectedPunctumId ? '#facc15' : 'rgba(250, 204, 21, 0.85)';
          ctx.beginPath();
          ctx.moveTo(pt.centroidX, pt.centroidY);
          ctx.lineTo(org.centroidX, org.centroidY);
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    if (bundle && overlays.objectIds) {
      ctx.save();
      ctx.font = 'bold 9px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const cell of bundle.cells) {
        if (viewMode === 'split_wipe' && cell.centroidX < splitPixelX) continue;
        ctx.fillStyle = cell.id === selectedCellId ? '#2dd4bf' : 'rgba(248, 250, 252, 0.9)';
        ctx.fillText(`C${cell.id}`, cell.centroidX, cell.centroidY);
      }
      ctx.restore();
    }

    // Draw AI scribble strokes for current image
    const imgScribbles = scribbles.filter((s) => s.imageId === dataset.id);
    if (imgScribbles.length > 0) {
      ctx.save();
      for (const stroke of imgScribbles) {
        const cls = aiClasses.find((c) => c.id === stroke.classId);
        ctx.fillStyle = cls?.color ?? '#14b8a6';
        ctx.globalAlpha = 0.72;
        for (const pt of stroke.points) {
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, Math.max(1, stroke.radiusPx), 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // Active polygon draft
    if (polyPoints.length > 0) {
      ctx.save();
      ctx.strokeStyle = '#2dd4bf';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(polyPoints[0].x, polyPoints[0].y);
      for (let i = 1; i < polyPoints.length; i++) ctx.lineTo(polyPoints[i].x, polyPoints[i].y);
      ctx.stroke();
      ctx.restore();
    }

    // Active split line draft
    if (splitStart) {
      ctx.save();
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath();
      ctx.arc(splitStart.x, splitStart.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Split wipe line
    if (viewMode === 'split_wipe') {
      ctx.save();
      ctx.strokeStyle = '#14b8a6';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(splitPixelX, 0);
      ctx.lineTo(splitPixelX, height);
      ctx.stroke();
      ctx.restore();
    }
  }, [
    dataset,
    activePlanes,
    bundle,
    overlays,
    viewMode,
    splitRatio,
    selectedCellId,
    selectedPunctumId,
    scribbles,
    aiClasses,
    aiProbabilityMap,
    polyPoints,
    splitStart,
  ]);

  // Convert client mouse event to image pixel coordinate
  const eventToImageCoords = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * dataset.width;
      const y = ((e.clientY - rect.top) / rect.height) * dataset.height;
      return {
        x: Math.max(0, Math.min(dataset.width - 1, x)),
        y: Math.max(0, Math.min(dataset.height - 1, y)),
      };
    },
    [dataset.width, dataset.height]
  );

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = eventToImageCoords(e);
    if (!pt) return;

    if (activeTool === 'inspect') {
      setIsDragging(true);
      setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
      // Click-to-inspect cell or punctum
      if (bundle) {
        const ix = Math.round(pt.x);
        const iy = Math.round(pt.y);
        const idx = iy * dataset.width + ix;
        const pid = bundle.masks.adcPunctaLabels[idx];
        const cid = bundle.masks.cellLabels[idx];
        if (pid > 0) {
          onSelectPunctum(pid);
          if (cid > 0) onSelectCell(cid);
        } else if (cid > 0) {
          onSelectCell(cid);
          onSelectPunctum(null);
        }
      }
      return;
    }

    if (activeTool === 'brush' || activeTool === 'eraser') {
      setIsDragging(true);
      onApplyBrush(pt.x, pt.y, activeTool === 'eraser');
      return;
    }

    if (activeTool === 'ai_scribble') {
      setIsDragging(true);
      currentScribbleRef.current = [pt];
      return;
    }

    if (activeTool === 'polygon') {
      setPolyPoints((prev) => [...prev, pt]);
      return;
    }

    if (activeTool === 'split') {
      if (!splitStart) {
        setSplitStart(pt);
      } else {
        onApplySplitLine(splitStart, pt);
        setSplitStart(null);
      }
      return;
    }

    if (activeTool === 'merge' && activeMaskForEdit) {
      const id = activeMaskForEdit[Math.round(pt.y) * dataset.width + Math.round(pt.x)];
      if (id <= 0) return;
      if (mergeFirstId === null) {
        setMergeFirstId(id);
      } else {
        onApplyMerge(mergeFirstId, id);
        setMergeFirstId(null);
      }
      return;
    }

    if (activeTool === 'delete' && activeMaskForEdit) {
      const id = activeMaskForEdit[Math.round(pt.y) * dataset.width + Math.round(pt.x)];
      if (id > 0) onApplyDelete(id);
      return;
    }

    if (activeTool === 'relabel' && activeMaskForEdit) {
      const id = activeMaskForEdit[Math.round(pt.y) * dataset.width + Math.round(pt.x)];
      if (id > 0) {
        const target = window.prompt(`Relabel object #${id} to new integer ID:`, String(id));
        const parsed = target ? Number(target) : NaN;
        if (Number.isInteger(parsed) && parsed > 0) {
          onApplyRelabel(id, parsed);
        }
      }
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = eventToImageCoords(e);
    if (pt) {
      const ix = Math.round(pt.x);
      const iy = Math.round(pt.y);
      const idx = iy * dataset.width + ix;
      setCursorInfo({
        x: ix,
        y: iy,
        values: activePlanes.map(({ ch, plane }) => ({
          name: ch.name,
          color: ch.color,
          value: plane[idx] ?? 0,
        })),
        cellId: bundle && bundle.masks.cellLabels[idx] > 0 ? bundle.masks.cellLabels[idx] : null,
        punctumId: bundle && bundle.masks.adcPunctaLabels[idx] > 0 ? bundle.masks.adcPunctaLabels[idx] : null,
      });
    }

    if (!isDragging) return;
    if (activeTool === 'inspect') {
      setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
    } else if ((activeTool === 'brush' || activeTool === 'eraser') && pt) {
      onApplyBrush(pt.x, pt.y, activeTool === 'eraser');
    } else if (activeTool === 'ai_scribble' && pt) {
      currentScribbleRef.current.push(pt);
    }
  };

  const handleMouseUp = () => {
    if (isDragging && activeTool === 'ai_scribble' && currentScribbleRef.current.length > 0) {
      onAddScribble({
        id: `scr_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        imageId: dataset.id,
        classId: activeAiClassId,
        radiusPx: brushRadius,
        points: [...currentScribbleRef.current],
      });
      currentScribbleRef.current = [];
    }
    setIsDragging(false);
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    setZoom((z) => Math.max(0.4, Math.min(12, z * factor)));
  };

  const handleExportOverlayPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${dataset.name.replace(/\.[^.]+$/, '')}_overlay.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  };

  // Scale bar geometry (choose nice physical length: 5, 10, 20, or 50 µm)
  const pxUm = dataset.metadata.pixelSizeUm;
  const scaleBarUm = pxUm ? (dataset.width * pxUm > 150 ? 25 : 10) : null;
  const scaleBarScreenPx = scaleBarUm && pxUm ? (scaleBarUm / pxUm) * zoom : null;

  return (
    <div className="flex flex-col h-full bg-slate-950 text-slate-100 select-none overflow-hidden">
      {/* Top Viewer Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 bg-slate-900/95 border-b border-slate-800 text-xs">
        <div className="flex items-center gap-1">
          <button
            onClick={() => setViewMode('composite')}
            className={`px-2 py-1 rounded flex items-center gap-1 ${viewMode === 'composite' ? 'bg-teal-600 text-white' : 'bg-slate-800 hover:bg-slate-700 text-slate-300'}`}
            title="Multichannel Composite View"
          >
            <Layers className="w-3.5 h-3.5" /> Composite
          </button>
          <button
            onClick={() => setViewMode('side_by_side')}
            className={`px-2 py-1 rounded flex items-center gap-1 ${viewMode === 'side_by_side' ? 'bg-teal-600 text-white' : 'bg-slate-800 hover:bg-slate-700 text-slate-300'}`}
            title="Side-by-Side Channel Grid"
          >
            <Columns className="w-3.5 h-3.5" /> Channels
          </button>
          <button
            onClick={() => setViewMode('split_wipe')}
            className={`px-2 py-1 rounded flex items-center gap-1 ${viewMode === 'split_wipe' ? 'bg-teal-600 text-white' : 'bg-slate-800 hover:bg-slate-700 text-slate-300'}`}
            title="Split-Screen Before/After Comparison"
          >
            <SplitSquareHorizontal className="w-3.5 h-3.5" /> Split Wipe
          </button>
          {viewMode === 'split_wipe' && (
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.01}
              value={splitRatio}
              onChange={(e) => setSplitRatio(Number(e.target.value))}
              className="w-20 accent-teal-500 ml-1"
              title="Wipe Position"
            />
          )}
        </div>

        {/* Interactive Editing & Scribble Tools */}
        <div className="flex items-center gap-1 border-l border-slate-800 pl-2">
          {(
            [
              ['inspect', MousePointer2, 'Inspect / Pan'],
              ['brush', Paintbrush, 'Mask Brush'],
              ['eraser', Eraser, 'Mask Eraser'],
              ['polygon', Pentagon, 'Draw Polygon'],
              ['split', Scissors, 'Split Object (2 clicks)'],
              ['merge', Combine, 'Merge 2 Objects'],
              ['delete', Trash2, 'Delete Object'],
              ['relabel', Tag, 'Relabel Object'],
              ['ai_scribble', Sparkles, 'AI Pixel Scribble'],
            ] as const
          ).map(([toolId, Icon, label]) => (
            <button
              key={toolId}
              onClick={() => {
                onChangeTool(toolId);
                setPolyPoints([]);
                setSplitStart(null);
                setMergeFirstId(null);
              }}
              className={`p-1.5 rounded ${activeTool === toolId ? 'bg-teal-600 text-white' : 'bg-slate-800 hover:bg-slate-700 text-slate-300'}`}
              title={label}
            >
              <Icon className="w-3.5 h-3.5" />
            </button>
          ))}

          {activeTool === 'polygon' && polyPoints.length >= 3 && (
            <button
              onClick={() => {
                onApplyPolygon(polyPoints);
                setPolyPoints([]);
              }}
              className="px-2 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium ml-1"
            >
              Finish Polygon ({polyPoints.length})
            </button>
          )}

          {activeTool !== 'inspect' && activeTool !== 'ai_scribble' && (
            <select
              value={editTarget}
              onChange={(e) => onChangeEditTarget(e.target.value as EditableMaskTarget)}
              className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-xs text-slate-200 ml-1"
              title="Editable mask layer"
            >
              <option value="cells">Cells Mask</option>
              <option value="nuclei">Nuclei Mask</option>
              <option value="adc_puncta">ADC Puncta</option>
              <option value="primary_organelle">Primary Organelle</option>
            </select>
          )}

          {(activeTool === 'brush' || activeTool === 'eraser' || activeTool === 'ai_scribble') && (
            <label className="flex items-center gap-1 ml-1 text-slate-400">
              R:
              <input
                type="range"
                min={1}
                max={12}
                value={brushRadius}
                onChange={(e) => onChangeBrushRadius(Number(e.target.value))}
                className="w-14 accent-teal-500"
              />
              <span className="tabular-nums w-4">{brushRadius}</span>
            </label>
          )}

          <button
            onClick={onUndo}
            disabled={!canUndo}
            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-35 ml-1"
            title="Undo mask edit"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={onRedo}
            disabled={!canRedo}
            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-35"
            title="Redo mask edit"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Zoom & Snapshot */}
        <div className="flex items-center gap-1">
          <button onClick={() => setZoom((z) => Math.max(0.4, z * 0.8))} className="p-1 rounded bg-slate-800 hover:bg-slate-700" title="Zoom Out">
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="tabular-nums px-1 text-slate-300">{Math.round(zoom * 100)}%</span>
          <button onClick={() => setZoom((z) => Math.min(12, z * 1.25))} className="p-1 rounded bg-slate-800 hover:bg-slate-700" title="Zoom In">
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => {
              setZoom(1.6);
              setPan({ x: 0, y: 0 });
            }}
            className="p-1 rounded bg-slate-800 hover:bg-slate-700"
            title="Reset Zoom & Pan"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={handleExportOverlayPng}
            className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-teal-400"
            title="Export Overlay PNG"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Overlay Layer Toggles Bar */}
      <div className="flex flex-wrap items-center gap-1.5 px-3 py-1 bg-slate-900/70 border-b border-slate-800/80 text-[11px]">
        <span className="text-slate-400 font-medium mr-1">Overlays:</span>
        {(
          [
            ['nuclei', 'Nuclei', 'text-blue-400'],
            ['cells', 'Cells', 'text-slate-200'],
            ['membrane', 'Membrane Band', 'text-cyan-400'],
            ['organelles', 'Organelles', 'text-red-400'],
            ['adcPuncta', 'ADC Puncta', 'text-emerald-400'],
            ['colocOverlap', 'Coloc Overlap', 'text-yellow-400'],
            ['associations', 'Associations', 'text-amber-300'],
            ['objectIds', 'IDs', 'text-teal-300'],
            ['aiProbability', 'AI Prob Map', 'text-teal-400'],
          ] as const
        ).map(([key, label, colorCls]) => (
          <button
            key={key}
            onClick={() => onToggleOverlay(key)}
            className={`px-2 py-0.5 rounded border transition-colors ${
              overlays[key]
                ? `bg-slate-800 border-teal-500/60 ${colorCls} font-medium`
                : 'bg-slate-900/50 border-slate-800 text-slate-500 hover:text-slate-300'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Main Viewport Canvas or Side-by-Side Channel Grid */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        className="relative flex-1 overflow-hidden bg-slate-950 flex items-center justify-center"
      >
        {viewMode === 'side_by_side' ? (
          <div className="grid grid-cols-2 gap-3 p-4 w-full h-full overflow-auto place-items-center">
            {activePlanes.map(({ ch, plane }) => (
              <SingleChannelTile
                key={ch.id}
                name={ch.name}
                role={ch.compartmentLabel}
                color={ch.color}
                plane={plane}
                width={dataset.width}
                height={dataset.height}
                min={ch.displayMin}
                max={ch.displayMax}
                gamma={ch.gamma}
              />
            ))}
          </div>
        ) : (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: 'center center',
            }}
            className="relative"
          >
            <canvas
              ref={canvasRef}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseUp}
              style={{ imageRendering: zoom > 2 ? 'pixelated' : 'auto' }}
              className={`border border-slate-800 shadow-2xl ${
                activeTool === 'inspect' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
              }`}
            />
          </div>
        )}

        {/* Scale Bar HUD */}
        {scaleBarScreenPx && scaleBarUm && viewMode !== 'side_by_side' && (
          <div className="absolute bottom-3 left-3 bg-slate-950/80 border border-slate-800 px-2.5 py-1.5 rounded pointer-events-none">
            <div
              className="h-1 bg-white rounded-full"
              style={{ width: `${Math.max(24, Math.min(180, scaleBarScreenPx))}px` }}
            />
            <div className="text-[10px] text-slate-200 font-mono text-center mt-0.5">
              {scaleBarUm} µm ({pxUm?.toFixed(3)} µm/px)
            </div>
          </div>
        )}

        {/* Active Tool Prompt Banner */}
        {activeTool !== 'inspect' && (
          <div className="absolute top-2.5 left-3 bg-teal-950/90 border border-teal-500/50 text-teal-200 px-2.5 py-1 rounded text-[11px]">
            {activeTool === 'ai_scribble'
              ? `AI Scribble Mode: Painting "${aiClasses.find((c) => c.id === activeAiClassId)?.name ?? 'Class'}"`
              : activeTool === 'split'
                ? splitStart
                  ? 'Split Tool: Click second endpoint across object'
                  : 'Split Tool: Click first endpoint across object'
                : activeTool === 'merge'
                  ? mergeFirstId
                    ? `Merge Tool: Click second object to merge into #${mergeFirstId}`
                    : 'Merge Tool: Click first object'
                  : `Editing ${editTarget} (${activeTool})`}
          </div>
        )}
      </div>

      {/* Z-Stack / Timepoint Sliders + Live Raw Pixel Inspector Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 bg-slate-900 border-t border-slate-800 text-[11px] font-mono">
        <div className="flex items-center gap-3">
          {dataset.sizeZ > 1 && (
            <label className="flex items-center gap-1.5 text-slate-300">
              Z:
              <input
                type="range"
                min={0}
                max={dataset.sizeZ - 1}
                value={dataset.activeZ}
                onChange={(e) => onChangeZ(Number(e.target.value))}
                className="w-24 accent-teal-500"
              />
              <span className="tabular-nums">
                {dataset.activeZ + 1}/{dataset.sizeZ}
              </span>
            </label>
          )}
          {dataset.sizeT > 1 && (
            <label className="flex items-center gap-1.5 text-slate-300">
              T:
              <input
                type="range"
                min={0}
                max={dataset.sizeT - 1}
                value={dataset.activeT}
                onChange={(e) => onChangeT(Number(e.target.value))}
                className="w-24 accent-teal-500"
              />
              <span className="tabular-nums">
                {dataset.activeT + 1}/{dataset.sizeT}
              </span>
            </label>
          )}
          <span className="text-slate-400">
            {dataset.width}×{dataset.height}px • {dataset.metadata.bitDepth}-bit • Mode:{' '}
            <strong className="text-teal-400">{dataset.representationMode}</strong>
          </span>
        </div>

        <div className="flex items-center gap-3 text-slate-300 overflow-x-auto">
          {cursorInfo ? (
            <>
              <span className="text-slate-400">
                ({cursorInfo.x}, {cursorInfo.y})
              </span>
              {cursorInfo.cellId && <span className="text-teal-300">Cell #{cursorInfo.cellId}</span>}
              {cursorInfo.punctumId && <span className="text-emerald-300">Punctum #{cursorInfo.punctumId}</span>}
              {cursorInfo.values.map((v) => (
                <span key={v.name} className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: v.color }} />
                  <span>{Math.round(v.value)}</span>
                </span>
              ))}
            </>
          ) : (
            <span className="text-slate-500">Hover image to inspect native raw intensities • Click object to inspect</span>
          )}
        </div>
      </div>
    </div>
  );
};

const SingleChannelTile: React.FC<{
  name: string;
  role: string;
  color: string;
  plane: ArrayLike<number>;
  width: number;
  height: number;
  min: number;
  max: number;
  gamma: number;
}> = ({ name, role, color, plane, width, height, min, max, gamma }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(width, height);
    const [cr, cg, cb] = hexToRgb(color);
    const span = Math.max(1e-6, max - min);
    const invGamma = 1 / Math.max(0.1, gamma || 1);
    for (let i = 0; i < width * height; i++) {
      let norm = (plane[i] - min) / span;
      if (norm < 0) norm = 0;
      if (norm > 1) norm = 1;
      if (invGamma !== 1) norm = Math.pow(norm, invGamma);
      const o = i * 4;
      img.data[o] = norm * cr;
      img.data[o + 1] = norm * cg;
      img.data[o + 2] = norm * cb;
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [plane, width, height, min, max, gamma, color]);

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-lg p-2 flex flex-col items-center gap-1.5">
      <div className="w-full flex items-center justify-between text-xs">
        <span className="font-semibold text-slate-200 flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
          {name}
        </span>
        <span className="text-[10px] text-slate-400">{role}</span>
      </div>
      <canvas ref={ref} className="max-w-full max-h-60 object-contain rounded border border-slate-800" />
    </div>
  );
};
