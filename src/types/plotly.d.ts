declare namespace Plotly {
  type Data = Record<string, unknown>;
  interface Layout extends Record<string, unknown> {
    xaxis?: Record<string, unknown>;
    yaxis?: Record<string, unknown>;
    legend?: Record<string, unknown>;
  }
  type Config = Record<string, unknown>;
}

declare module 'plotly.js-dist-min' {
  const PlotlyLib: {
    react: (
      root: HTMLElement,
      data: Plotly.Data[],
      layout?: Partial<Plotly.Layout>,
      config?: Partial<Plotly.Config>
    ) => Promise<void>;
    purge: (root: HTMLElement) => void;
  };
  export default PlotlyLib;
}
