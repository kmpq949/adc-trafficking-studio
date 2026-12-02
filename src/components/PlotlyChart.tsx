import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

export interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  height?: number;
  darkMode?: boolean;
  exportFilename?: string;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout,
  config,
  className = '',
  height = 300,
  darkMode = true,
  exportFilename = 'adc_trafficking_figure',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const textColor = darkMode ? '#cbd5e1' : '#1e293b';
    const gridColor = darkMode ? 'rgba(148,163,184,0.14)' : 'rgba(15,23,42,0.12)';
    const bgColor = darkMode ? '#0f172a' : '#ffffff';

    const mergedLayout: Partial<Plotly.Layout> = {
      autosize: true,
      height,
      paper_bgcolor: bgColor,
      plot_bgcolor: bgColor,
      font: {
        family: 'Inter, system-ui, sans-serif',
        size: 11,
        color: textColor,
      },
      margin: { l: 52, r: 22, t: 36, b: 44 },
      xaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...layout?.xaxis,
      },
      yaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        ...layout?.yaxis,
      },
      legend: {
        bgcolor: 'rgba(0,0,0,0)',
        font: { size: 10, color: textColor },
        ...layout?.legend,
      },
      ...layout,
    };

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      toImageButtonOptions: {
        format: 'svg',
        filename: exportFilename,
        scale: 2,
      },
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);
    return () => {
      Plotly.purge(el);
    };
  }, [data, layout, config, height, darkMode, exportFilename]);

  return <div ref={containerRef} className={`w-full ${className}`} style={{ minHeight: height }} />;
};
