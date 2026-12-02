import React, { useState } from 'react';
import { ChevronDown, ChevronUp, AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import type { AnalysisResultsBundle } from '../types';
import { formatNumber, formatPercent } from '../utils/math';
import { PlotlyChart } from './PlotlyChart';

export interface BottomDataDockProps {
  bundle: AnalysisResultsBundle | null;
  selectedCellId: number | null;
  selectedPunctumId: number | null;
  onSelectCell: (id: number) => void;
  onSelectPunctum: (id: number) => void;
  onToggleExcludeCell: (cellId: number) => void;
  logs: string[];
  darkMode: boolean;
}

type DockTab = 'cells' | 'puncta' | 'associations' | 'plots' | 'qc' | 'logs';

export const BottomDataDock: React.FC<BottomDataDockProps> = ({
  bundle,
  selectedCellId,
  selectedPunctumId,
  onSelectCell,
  onSelectPunctum,
  onToggleExcludeCell,
  logs,
  darkMode,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [tab, setTab] = useState<DockTab>('cells');

  const qcCount = bundle?.qcWarnings.length ?? 0;
  const primaryAssocs = bundle ? Object.values(bundle.objectColocByOrganelle)[0]?.associations ?? [] : [];

  return (
    <div
      className={`border-t border-slate-800 bg-slate-900/95 flex flex-col shrink-0 transition-all ${
        collapsed ? 'h-8' : 'h-60'
      }`}
    >
      {/* Dock Tab Bar */}
      <div className="flex items-center justify-between px-3 h-8 border-b border-slate-800 text-[11px] bg-slate-900 shrink-0">
        <div className="flex items-center gap-1">
          {(
            [
              ['cells', `Single Cells (${bundle?.cellRows.length ?? 0})`],
              ['puncta', `ADC Puncta (${bundle?.adcPuncta.length ?? 0})`],
              ['associations', `Object Associations (${primaryAssocs.length})`],
              ['plots', 'Quick Plots'],
              ['qc', `QC Warnings (${qcCount})`],
              ['logs', `Logs (${logs.length})`],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => {
                setTab(id);
                if (collapsed) setCollapsed(false);
              }}
              className={`px-2.5 py-1 rounded-t font-medium transition-colors ${
                tab === id && !collapsed
                  ? 'bg-slate-800 text-teal-300 border-b-2 border-teal-400'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          onClick={() => setCollapsed((c) => !c)}
          className="p-1 rounded hover:bg-slate-800 text-slate-400"
          title={collapsed ? 'Expand Data Dock' : 'Collapse Data Dock'}
        >
          {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Dock Content */}
      {!collapsed && (
        <div className="flex-1 overflow-auto p-2 text-xs">
          {tab === 'cells' && (
            <table className="w-full text-left border-collapse tabular-nums">
              <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 px-2">Cell</th>
                  <th className="py-1.5 px-2">Area (µm²)</th>
                  <th className="py-1.5 px-2">Whole-Cell ADC</th>
                  <th className="py-1.5 px-2">Membrane ADC</th>
                  <th className="py-1.5 px-2">Intracellular ADC</th>
                  <th className="py-1.5 px-2">Apparent Int.</th>
                  <th className="py-1.5 px-2">Organelle Deliv.</th>
                  <th className="py-1.5 px-2">Trafficking Eff.</th>
                  <th className="py-1.5 px-2">Int. Enrich.</th>
                  <th className="py-1.5 px-2">Occ. Enrich.</th>
                  <th className="py-1.5 px-2">Puncta</th>
                  <th className="py-1.5 px-2">QC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {bundle?.cellRows.map((c) => (
                  <tr
                    key={c.cellId}
                    onClick={() => onSelectCell(c.cellId)}
                    className={`cursor-pointer hover:bg-slate-800/60 ${
                      selectedCellId === c.cellId ? 'bg-teal-950/50 text-teal-200' : 'text-slate-200'
                    } ${c.excludedByQc ? 'opacity-45 line-through' : ''}`}
                  >
                    <td className="py-1 px-2 font-mono font-semibold">C{c.cellId}</td>
                    <td className="py-1 px-2">{c.cellAreaUm2?.toFixed(1) ?? c.cellAreaPx}</td>
                    <td className="py-1 px-2">{c.adcWholeCellIntegrated.toFixed(0)}</td>
                    <td className="py-1 px-2">{c.adcMembraneIntegrated.toFixed(0)}</td>
                    <td className="py-1 px-2">{c.adcIntracellularIntegrated.toFixed(0)}</td>
                    <td className="py-1 px-2 font-medium text-teal-300">
                      {formatPercent(c.apparentInternalizationFraction.value)}
                    </td>
                    <td className="py-1 px-2">{formatPercent(c.organelleDeliveryFraction.value)}</td>
                    <td className="py-1 px-2">{formatPercent(c.traffickingEfficiency.value)}</td>
                    <td className="py-1 px-2">{formatNumber(c.intensityEnrichment.value, 2)}×</td>
                    <td className="py-1 px-2">{formatNumber(c.occupancyAdjustedEnrichment.value, 2)}×</td>
                    <td className="py-1 px-2">{c.adcPunctaCount}</td>
                    <td className="py-1 px-2">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleExcludeCell(c.cellId);
                        }}
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          c.excludedByQc
                            ? 'bg-rose-900/60 text-rose-200'
                            : 'bg-slate-800 hover:bg-slate-700 text-slate-300'
                        }`}
                      >
                        {c.excludedByQc ? 'Excluded' : 'Include'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {tab === 'puncta' && (
            <table className="w-full text-left border-collapse tabular-nums">
              <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 px-2">ID</th>
                  <th className="py-1.5 px-2">Cell</th>
                  <th className="py-1.5 px-2">Compartment</th>
                  <th className="py-1.5 px-2">Area (µm²)</th>
                  <th className="py-1.5 px-2">Mean Int.</th>
                  <th className="py-1.5 px-2">Integrated Int.</th>
                  <th className="py-1.5 px-2">SBR</th>
                  <th className="py-1.5 px-2">Circularity</th>
                  <th className="py-1.5 px-2">Cluster Flag</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {bundle?.adcPuncta.map((p) => (
                  <tr
                    key={p.id}
                    onClick={() => onSelectPunctum(p.id)}
                    className={`cursor-pointer hover:bg-slate-800/60 ${
                      selectedPunctumId === p.id ? 'bg-teal-950/50 text-teal-200' : 'text-slate-200'
                    }`}
                  >
                    <td className="py-1 px-2 font-mono font-semibold">P{p.id}</td>
                    <td className="py-1 px-2">{p.cellId ? `C${p.cellId}` : 'Unassigned'}</td>
                    <td className="py-1 px-2 capitalize">{p.compartment ?? '—'}</td>
                    <td className="py-1 px-2">{p.areaUm2?.toFixed(2) ?? p.areaPx}</td>
                    <td className="py-1 px-2">{p.meanIntensity.toFixed(0)}</td>
                    <td className="py-1 px-2">{p.integratedIntensity.toFixed(0)}</td>
                    <td className="py-1 px-2">{p.sbr.toFixed(2)}×</td>
                    <td className="py-1 px-2">{p.circularity.toFixed(2)}</td>
                    <td className="py-1 px-2">
                      {p.isUnresolvedCluster ? (
                        <span className="text-amber-300 font-medium">Unresolved Cluster</span>
                      ) : (
                        <span className="text-slate-500">Single</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {tab === 'associations' && (
            <table className="w-full text-left border-collapse tabular-nums">
              <thead className="sticky top-0 bg-slate-900 text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 px-2">ADC Punctum</th>
                  <th className="py-1.5 px-2">Cell</th>
                  <th className="py-1.5 px-2">Status</th>
                  <th className="py-1.5 px-2">Overlap %</th>
                  <th className="py-1.5 px-2">IoU / Dice</th>
                  <th className="py-1.5 px-2">Min Dist (µm)</th>
                  <th className="py-1.5 px-2">Classification Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {primaryAssocs.map((a) => (
                  <tr
                    key={a.adcPunctumId}
                    onClick={() => onSelectPunctum(a.adcPunctumId)}
                    className={`cursor-pointer hover:bg-slate-800/60 ${
                      selectedPunctumId === a.adcPunctumId ? 'bg-teal-950/50' : ''
                    }`}
                  >
                    <td className="py-1 px-2 font-mono font-semibold text-emerald-300">P{a.adcPunctumId}</td>
                    <td className="py-1 px-2">{a.cellId ? `C${a.cellId}` : '—'}</td>
                    <td className="py-1 px-2">
                      {a.isAssociatedOverall ? (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-500/40 text-[10px]">
                          Associated
                        </span>
                      ) : a.isAssociatedByDistance ? (
                        <span className="px-1.5 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-500/40 text-[10px]">
                          Proximate Only
                        </span>
                      ) : (
                        <span className="text-slate-500 text-[10px]">Unassociated</span>
                      )}
                    </td>
                    <td className="py-1 px-2">{(a.adcOverlapFraction * 100).toFixed(1)}%</td>
                    <td className="py-1 px-2">
                      {a.iou.toFixed(2)} / {a.dice.toFixed(2)}
                    </td>
                    <td className="py-1 px-2">{a.minBoundaryDistUm?.toFixed(2) ?? '—'}</td>
                    <td className="py-1 px-2 text-slate-300 text-[11px]">{a.explanation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {tab === 'plots' && bundle && (
            <div className="grid grid-cols-2 gap-3 h-full">
              <PlotlyChart
                height={185}
                darkMode={darkMode}
                data={[
                  {
                    type: 'bar',
                    name: 'Internalization',
                    x: bundle.cellRows.map((c) => `C${c.cellId}`),
                    y: bundle.cellRows.map((c) => (c.apparentInternalizationFraction.value ?? 0) * 100),
                    marker: { color: '#14b8a6' },
                  },
                  {
                    type: 'bar',
                    name: 'Organelle Delivery',
                    x: bundle.cellRows.map((c) => `C${c.cellId}`),
                    y: bundle.cellRows.map((c) => (c.organelleDeliveryFraction.value ?? 0) * 100),
                    marker: { color: '#f97316' },
                  },
                ]}
                layout={{
                  title: { text: 'Per-Cell Internalization & Organelle Delivery (%)', font: { size: 11 } },
                  barmode: 'group',
                  margin: { l: 42, r: 10, t: 28, b: 30 },
                }}
              />
              {(() => {
                const pix = Object.values(bundle.pixelColocByOrganelle)[0];
                return pix ? (
                  <PlotlyChart
                    height={185}
                    darkMode={darkMode}
                    data={[
                      {
                        type: 'scattergl',
                        mode: 'markers',
                        x: pix.scatterSample.a,
                        y: pix.scatterSample.b,
                        marker: { size: 3, color: '#2dd4bf', opacity: 0.45 },
                        name: 'ROI Pixels',
                      },
                    ]}
                    layout={{
                      title: {
                        text: `Cytofluorogram (r=${pix.pearsonR?.toFixed(2) ?? 'N/A'}, M1=${pix.mandersM1.value?.toFixed(2) ?? 'N/A'})`,
                        font: { size: 11 },
                      },
                      xaxis: { title: { text: pix.channelAName, font: { size: 10 } } },
                      yaxis: { title: { text: pix.channelBName, font: { size: 10 } } },
                      margin: { l: 46, r: 12, t: 28, b: 34 },
                    }}
                  />
                ) : (
                  <div className="flex items-center justify-center text-slate-500">No organelle channel assigned</div>
                );
              })()}
            </div>
          )}

          {tab === 'qc' && (
            <div className="space-y-1.5">
              {qcCount === 0 ? (
                <div className="flex items-center gap-2 text-emerald-400 p-2">
                  <CheckCircle2 className="w-4 h-4" /> All automated QC checks passed without warnings.
                </div>
              ) : (
                bundle?.qcWarnings.map((w) => (
                  <div
                    key={w.id}
                    className={`flex items-start gap-2 p-2 rounded border text-[11px] ${
                      w.severity === 'error'
                        ? 'bg-rose-950/40 border-rose-500/40 text-rose-200'
                        : w.severity === 'warning'
                          ? 'bg-amber-950/35 border-amber-500/40 text-amber-200'
                          : 'bg-slate-800/50 border-slate-700 text-slate-300'
                    }`}
                  >
                    {w.severity === 'info' ? (
                      <Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-teal-400" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                    )}
                    <div>
                      <span className="font-mono uppercase text-[10px] mr-1.5 opacity-75">[{w.category}]</span>
                      {w.message}
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {tab === 'logs' && (
            <div className="font-mono text-[11px] space-y-1 text-slate-300">
              {logs.map((line, i) => (
                <div key={i} className="border-b border-slate-800/50 pb-0.5">
                  {line}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
