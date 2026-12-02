import type {
  ChannelConfig,
  ChannelRole,
  MicroscopyDataset,
  RepresentationMode,
  TypedPixelArray,
} from '../types';
import { getDisplayPercentiles, sha256Hex } from '../utils/math';
import { parseOmeXml, parseTiff } from './tiffCodec';

export const ORGANELLE_MARKER_PRESETS: Array<{ marker: string; defaultLabel: string; color: string }> = [
  { marker: 'LysoTracker', defaultLabel: 'Acidic Compartments (LysoTracker)', color: '#ef4444' },
  { marker: 'LAMP1', defaultLabel: 'LAMP1+ Late Endosome / Lysosome', color: '#f97316' },
  { marker: 'LAMP2', defaultLabel: 'LAMP2+ Lysosomal Membrane', color: '#fb923c' },
  { marker: 'EEA1', defaultLabel: 'EEA1+ Early Endosomes', color: '#eab308' },
  { marker: 'Rab5', defaultLabel: 'Rab5+ Early Endosomes', color: '#facc15' },
  { marker: 'Rab7', defaultLabel: 'Rab7+ Late Endosomes', color: '#f59e0b' },
  { marker: 'Rab11', defaultLabel: 'Rab11+ Recycling Endosomes', color: '#38bdf8' },
  { marker: 'TOM20', defaultLabel: 'TOM20+ Mitochondria', color: '#ec4899' },
  { marker: 'MitoTracker', defaultLabel: 'MitoTracker+ Mitochondria', color: '#f43f5e' },
  { marker: 'LC3B', defaultLabel: 'LC3B+ Autophagosomes', color: '#a855f7' },
  { marker: 'Calnexin', defaultLabel: 'Calnexin+ Endoplasmic Reticulum', color: '#14b8a6' },
  { marker: 'GM130', defaultLabel: 'GM130+ cis-Golgi', color: '#06b6d4' },
  { marker: 'TGN46', defaultLabel: 'TGN46+ trans-Golgi Network', color: '#22d3ee' },
  { marker: 'Custom', defaultLabel: 'User-Defined Organelle', color: '#c084fc' },
];

export interface ParsedFilenameMetadata {
  plate: string;
  well: string;
  field: number;
  channelHint?: number;
  zPlane?: number;
  timePoint?: number;
  channelNameHint?: string;
}

/**
 * Configurable filename metadata parser supporting:
 * - Operetta/Harmony: r02c03f01p01-ch1sk1fk1fl1.tiff
 * - ImageXpress: Plate1_A01_s1_w2.tif
 * - Standard well/channel tokens: B04_f2_ch3_ADC.tif
 */
export function parseFilenameMetadata(filename: string, customRegex?: string): ParsedFilenameMetadata {
  const base = filename.replace(/\.[^.]+$/, '');
  const result: ParsedFilenameMetadata = {
    plate: 'Plate1',
    well: 'A01',
    field: 1,
  };

  if (customRegex) {
    try {
      const m = base.match(new RegExp(customRegex, 'i'));
      if (m?.groups) {
        if (m.groups.plate) result.plate = m.groups.plate;
        if (m.groups.well) result.well = m.groups.well.toUpperCase();
        if (m.groups.field) result.field = Number(m.groups.field) || 1;
        if (m.groups.channel) result.channelHint = Number(m.groups.channel);
        if (m.groups.z) result.zPlane = Number(m.groups.z);
        if (m.groups.t) result.timePoint = Number(m.groups.t);
        return result;
      }
    } catch {
      // Fall back to built-in patterns if user regex is malformed
    }
  }

  // Operetta Harmony pattern: r02c03f01p01-ch1sk1fk1fl1
  const operetta = base.match(/r(\d{2})c(\d{2})f(\d{2})p(\d{2})-ch(\d+)(?:sk(\d+))?/i);
  if (operetta) {
    const rowIdx = Number(operetta[1]) - 1;
    const colIdx = Number(operetta[2]);
    const rowLetter = String.fromCharCode(65 + Math.max(0, Math.min(15, rowIdx)));
    result.well = `${rowLetter}${String(colIdx).padStart(2, '0')}`;
    result.field = Number(operetta[3]) || 1;
    result.zPlane = Math.max(0, Number(operetta[4]) - 1);
    result.channelHint = Number(operetta[5]);
    if (operetta[6]) result.timePoint = Math.max(0, Number(operetta[6]) - 1);
    return result;
  }

  // Generic well token e.g. A01, B12, P24
  let remainder = base;
  const wellMatch = base.match(/(?:^|[_\-\s])([A-P])(\d{1,2})(?=[_\-\s]|$)/i);
  if (wellMatch) {
    result.well = `${wellMatch[1].toUpperCase()}${wellMatch[2].padStart(2, '0')}`;
    remainder = base.replace(wellMatch[0], '_');
  }

  const fieldMatch = remainder.match(/(?:^|[_\-\s])(?:f|field|s|site)(\d+)/i);
  if (fieldMatch) result.field = Number(fieldMatch[1]) || 1;

  const chMatch =
    remainder.match(/(?:^|[_\-\s])(?:ch|channel|w)(\d+)/i) ??
    remainder.match(/(?:^|[_\-\s])c(\d+)/i);
  if (chMatch) result.channelHint = Number(chMatch[1]);

  const zMatch = base.match(/(?:^|[_\-\s])(?:z|p)(\d+)/i);
  if (zMatch) result.zPlane = Math.max(0, Number(zMatch[1]) - 1);

  const tMatch = base.match(/(?:^|[_\-\s])(?:t|tp)(\d+)/i);
  if (tMatch) result.timePoint = Math.max(0, Number(tMatch[1]) - 1);

  // Detect marker keywords in filename
  const lower = base.toLowerCase();
  if (lower.includes('hoechst') || lower.includes('dapi')) result.channelNameHint = 'Hoechst / DAPI';
  else if (lower.includes('cellbrite') || lower.includes('membrane') || lower.includes('wga')) result.channelNameHint = 'CellBrite Membrane';
  else if (lower.includes('adc') || lower.includes('mab') || lower.includes('antibody')) result.channelNameHint = 'Labeled ADC';
  else if (lower.includes('lyso')) result.channelNameHint = 'LysoTracker';
  else if (lower.includes('eea1')) result.channelNameHint = 'EEA1';
  else if (lower.includes('lamp1')) result.channelNameHint = 'LAMP1';
  else if (lower.includes('rab7')) result.channelNameHint = 'Rab7';
  else if (lower.includes('mito') || lower.includes('tom20')) result.channelNameHint = 'MitoTracker';

  return result;
}

/** Parse Operetta Harmony Index.idx.xml metadata when available */
export function parseOperettaIndexXml(xmlText: string): {
  plateName?: string;
  pixelSizeUm?: number;
  entries: Array<{ filename: string; well: string; field: number; plane: number; channelId: number; channelName?: string }>;
} {
  const plateMatch = xmlText.match(/<Name>([^<]+)<\/Name>/i);
  const resXMatch = xmlText.match(/<ImageResolutionX[^>]*>([^<]+)<\/ImageResolutionX>/i);
  let pixelSizeUm: number | undefined;
  if (resXMatch) {
    const meters = Number(resXMatch[1]);
    if (Number.isFinite(meters) && meters > 0) {
      pixelSizeUm = meters < 1e-3 ? meters * 1e6 : meters;
    }
  }

  const entries: Array<{ filename: string; well: string; field: number; plane: number; channelId: number; channelName?: string }> = [];
  const imageBlocks = xmlText.match(/<Image>[\s\S]*?<\/Image>/gi) ?? [];
  for (const block of imageBlocks) {
    const url = block.match(/<URL>([^<]+)<\/URL>/i)?.[1];
    const row = Number(block.match(/<Row>(\d+)<\/Row>/i)?.[1] ?? '1');
    const col = Number(block.match(/<Col>(\d+)<\/Col>/i)?.[1] ?? '1');
    const field = Number(block.match(/<FieldID>(\d+)<\/FieldID>/i)?.[1] ?? '1');
    const plane = Number(block.match(/<PlaneID>(\d+)<\/PlaneID>/i)?.[1] ?? '1');
    const channelId = Number(block.match(/<ChannelID>(\d+)<\/ChannelID>/i)?.[1] ?? '1');
    const channelName = block.match(/<ChannelName>([^<]+)<\/ChannelName>/i)?.[1];
    if (url) {
      const rowLetter = String.fromCharCode(65 + Math.max(0, Math.min(15, row - 1)));
      entries.push({
        filename: url,
        well: `${rowLetter}${String(col).padStart(2, '0')}`,
        field,
        plane,
        channelId,
        channelName,
      });
    }
  }
  return { plateName: plateMatch?.[1], pixelSizeUm, entries };
}

export function inferDefaultChannelConfig(index: number, nameHint?: string, sampleData?: TypedPixelArray): ChannelConfig {
  const lower = (nameHint ?? '').toLowerCase();
  let role: ChannelRole = 'custom';
  let compartmentLabel = nameHint || `Channel ${index + 1}`;
  let markerPreset = 'Custom';
  let color = '#94a3b8';

  if (lower.includes('hoechst') || lower.includes('dapi') || lower.includes('nuc') || (!nameHint && index === 0)) {
    role = 'nucleus';
    compartmentLabel = 'Nucleus (Hoechst / DAPI)';
    markerPreset = 'Hoechst 33342';
    color = '#3b82f6';
  } else if (lower.includes('cellbrite') || lower.includes('mem') || lower.includes('wga') || (!nameHint && index === 1)) {
    role = 'membrane';
    compartmentLabel = 'Plasma Membrane (CellBrite)';
    markerPreset = 'CellBrite';
    color = '#06b6d4';
  } else if (lower.includes('adc') || lower.includes('mab') || lower.includes('antibody') || (!nameHint && index === 2)) {
    role = 'adc';
    compartmentLabel = 'Labeled ADC';
    markerPreset = 'ADC';
    color = '#22c55e';
  } else {
    const matchedPreset = ORGANELLE_MARKER_PRESETS.find((p) => lower.includes(p.marker.toLowerCase()));
    if (matchedPreset) {
      role = 'organelle';
      compartmentLabel = matchedPreset.defaultLabel;
      markerPreset = matchedPreset.marker;
      color = matchedPreset.color;
    } else if (!nameHint && index === 3) {
      role = 'organelle';
      compartmentLabel = 'Acidic Compartments (LysoTracker)';
      markerPreset = 'LysoTracker';
      color = '#ef4444';
    } else {
      role = 'organelle';
      compartmentLabel = nameHint || `Organelle Marker ${index + 1}`;
      markerPreset = 'Custom';
      const fallbackColors = ['#f59e0b', '#ec4899', '#a855f7', '#eab308'];
      color = fallbackColors[index % fallbackColors.length];
    }
  }

  const range = sampleData ? getDisplayPercentiles(sampleData, 0.5, 99.5) : { min: 0, max: 65535 };

  return {
    id: `ch_${index}`,
    index,
    name: nameHint || compartmentLabel,
    role,
    compartmentLabel,
    markerPreset,
    color,
    displayMin: range.min,
    displayMax: range.max,
    gamma: 1.0,
    visible: true,
    backgroundOffset: 0,
  };
}

/** Import a single multi-page TIFF / OME-TIFF buffer into a MicroscopyDataset */
export function importTiffBuffer(
  buffer: ArrayBuffer,
  filename: string,
  options?: {
    sizeC?: number;
    sizeZ?: number;
    sizeT?: number;
    pixelSizeUm?: number | null;
    zSpacingUm?: number | null;
    customRegex?: string;
  }
): MicroscopyDataset {
  const pages = parseTiff(buffer);
  if (pages.length === 0) {
    throw new Error(`No readable image planes found in TIFF "${filename}"`);
  }

  const ome = parseOmeXml(pages[0].imageDescription);
  const parsedName = parseFilenameMetadata(filename, options?.customRegex);

  const width = pages[0].width;
  const height = pages[0].height;
  let sizeC = options?.sizeC ?? ome?.sizeC ?? Math.min(pages.length, 4);
  let sizeZ = options?.sizeZ ?? ome?.sizeZ ?? 1;
  let sizeT = options?.sizeT ?? ome?.sizeT ?? 1;

  if (sizeC * sizeZ * sizeT !== pages.length) {
    // Reconcile if total pages doesn't match OME hint
    if (pages.length % sizeC === 0) {
      sizeZ = pages.length / sizeC;
      sizeT = 1;
    } else {
      sizeC = pages.length;
      sizeZ = 1;
      sizeT = 1;
    }
  }

  const order = ome?.dimensionOrder ?? 'XYCZT';
  const planes: Record<string, TypedPixelArray> = {};
  let pageIdx = 0;

  if (order === 'XYZCT') {
    for (let t = 0; t < sizeT; t++) {
      for (let c = 0; c < sizeC; c++) {
        for (let z = 0; z < sizeZ; z++) {
          if (pageIdx < pages.length) planes[`${t}_${c}_${z}`] = pages[pageIdx++].data;
        }
      }
    }
  } else {
    // Default XYCZT: C varies fastest, then Z, then T
    for (let t = 0; t < sizeT; t++) {
      for (let z = 0; z < sizeZ; z++) {
        for (let c = 0; c < sizeC; c++) {
          if (pageIdx < pages.length) planes[`${t}_${c}_${z}`] = pages[pageIdx++].data;
        }
      }
    }
  }

  const channels: ChannelConfig[] = [];
  for (let c = 0; c < sizeC; c++) {
    const sample = planes[`0_${c}_0`];
    channels.push(inferDefaultChannelConfig(c, ome?.channelNames[c], sample));
  }

  const bits = pages[0].bitsPerSample;
  const bitDepth: 8 | 12 | 16 | 32 = bits >= 32 ? 32 : bits >= 16 ? 16 : bits >= 12 ? 12 : 8;
  const sha = sha256Hex(new Uint8Array(buffer));

  return {
    id: `ds_${sha.slice(0, 12)}`,
    name: filename,
    width,
    height,
    sizeZ,
    sizeT,
    sizeC,
    channels,
    planes,
    representationMode: sizeZ > 1 ? 'mip' : 'single_slice',
    activeZ: Math.floor(sizeZ / 2),
    activeT: 0,
    metadata: {
      plate: parsedName.plate,
      well: parsedName.well,
      field: parsedName.field,
      pixelSizeUm: options?.pixelSizeUm ?? ome?.physicalSizeXUm ?? null,
      zSpacingUm: options?.zSpacingUm ?? ome?.physicalSizeZUm ?? null,
      acquisitionDate: ome?.acquisitionDate,
      objective: ome?.objective,
      exposureTimesMs: ome?.exposureTimesMs,
      bitDepth,
      sourceFormat: ome ? 'OME-TIFF' : 'TIFF',
      isQuantitativelyQualified: true,
      sha256: sha,
    },
  };
}

/** Combine separate monochrome TIFF channel files into a single multichannel MicroscopyDataset */
export function combineSeparateChannelBuffers(
  files: Array<{ name: string; buffer: ArrayBuffer }>,
  datasetName: string,
  pixelSizeUm: number | null = null
): MicroscopyDataset {
  if (files.length === 0) throw new Error('No channel files provided');
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name));
  const planes: Record<string, TypedPixelArray> = {};
  const channels: ChannelConfig[] = [];
  let width = 0;
  let height = 0;
  let bitDepth: 8 | 12 | 16 | 32 = 16;
  const hashParts: string[] = [];

  for (let i = 0; i < sorted.length; i++) {
    const pages = parseTiff(sorted[i].buffer);
    if (pages.length === 0) throw new Error(`File "${sorted[i].name}" has no TIFF pages`);
    const p0 = pages[0];
    if (i === 0) {
      width = p0.width;
      height = p0.height;
      bitDepth = p0.bitsPerSample >= 32 ? 32 : p0.bitsPerSample >= 16 ? 16 : 8;
    } else if (p0.width !== width || p0.height !== height) {
      throw new Error(
        `Channel dimension mismatch: "${sorted[i].name}" is ${p0.width}x${p0.height}, expected ${width}x${height}`
      );
    }
    planes[`0_${i}_0`] = p0.data;
    const meta = parseFilenameMetadata(sorted[i].name);
    channels.push(inferDefaultChannelConfig(i, meta.channelNameHint ?? sorted[i].name, p0.data));
    hashParts.push(sha256Hex(new Uint8Array(sorted[i].buffer)));
  }

  const parsed = parseFilenameMetadata(sorted[0].name);
  const combinedHash = sha256Hex(hashParts.join(':'));

  return {
    id: `ds_${combinedHash.slice(0, 12)}`,
    name: datasetName,
    width,
    height,
    sizeZ: 1,
    sizeT: 1,
    sizeC: sorted.length,
    channels,
    planes,
    representationMode: 'single_slice',
    activeZ: 0,
    activeT: 0,
    metadata: {
      plate: parsed.plate,
      well: parsed.well,
      field: parsed.field,
      pixelSizeUm,
      zSpacingUm: null,
      bitDepth,
      sourceFormat: 'Separate Monochrome TIFFs',
      isQuantitativelyQualified: true,
      sha256: combinedHash,
    },
  };
}

/**
 * Retrieve the quantitative 2D plane for channel `c` according to the dataset's
 * explicitly selected RepresentationMode (single_slice, mip, mean_ip, or active slice of full_3d).
 * Preserves full numeric precision (Float32Array for projections, native TypedArray for single_slice).
 */
export function getActiveChannelPlane(
  dataset: MicroscopyDataset,
  channelIndex: number,
  overrideMode?: RepresentationMode
): TypedPixelArray {
  const mode = overrideMode ?? dataset.representationMode;
  const t = Math.max(0, Math.min(dataset.sizeT - 1, dataset.activeT));
  const z = Math.max(0, Math.min(dataset.sizeZ - 1, dataset.activeZ));

  if (dataset.sizeZ <= 1 || mode === 'single_slice' || mode === 'full_3d') {
    const plane = dataset.planes[`${t}_${channelIndex}_${z}`] ?? dataset.planes[`0_${channelIndex}_0`];
    if (!plane) {
      return new Float32Array(dataset.width * dataset.height);
    }
    return plane;
  }

  const n = dataset.width * dataset.height;
  const out = new Float32Array(n);
  if (mode === 'mip') {
    out.fill(-Infinity);
    for (let zi = 0; zi < dataset.sizeZ; zi++) {
      const slice = dataset.planes[`${t}_${channelIndex}_${zi}`];
      if (!slice) continue;
      for (let i = 0; i < n; i++) {
        if (slice[i] > out[i]) out[i] = slice[i];
      }
    }
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(out[i])) out[i] = 0;
    }
    return out;
  }

  // mean_ip
  let count = 0;
  for (let zi = 0; zi < dataset.sizeZ; zi++) {
    const slice = dataset.planes[`${t}_${channelIndex}_${zi}`];
    if (!slice) continue;
    count++;
    for (let i = 0; i < n; i++) out[i] += slice[i];
  }
  if (count > 0) {
    for (let i = 0; i < n; i++) out[i] /= count;
  }
  return out;
}

/** Retrieve full 3D Z-stack planes for channel `c` at current timepoint `t` */
export function getChannelZStack(dataset: MicroscopyDataset, channelIndex: number): TypedPixelArray[] {
  const t = Math.max(0, Math.min(dataset.sizeT - 1, dataset.activeT));
  const slices: TypedPixelArray[] = [];
  for (let z = 0; z < dataset.sizeZ; z++) {
    const plane = dataset.planes[`${t}_${channelIndex}_${z}`];
    if (plane) slices.push(plane);
  }
  return slices;
}

/** Parse CSV / TSV / Harmony TXT tabular external export */
export interface ParsedExternalTable {
  headers: string[];
  rows: Array<Record<string, string | number>>;
  delimiter: string;
  sourceFormat: 'Harmony TXT' | 'CSV' | 'TSV';
}

export function parseExternalTabularText(text: string, filename: string): ParsedExternalTable {
  const rawLines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  // Harmony TXT files often have [Data] header block before column headers
  let startIdx = 0;
  for (let i = 0; i < Math.min(rawLines.length, 40); i++) {
    if (rawLines[i].trim() === '[Data]') {
      startIdx = i + 1;
      break;
    }
  }
  const lines = rawLines.slice(startIdx).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error(`Tabular file "${filename}" has fewer than 2 non-empty rows`);
  }

  const headerLine = lines[0];
  const tabCount = (headerLine.match(/\t/g) ?? []).length;
  const commaCount = (headerLine.match(/,/g) ?? []).length;
  const delimiter = tabCount >= commaCount && tabCount > 0 ? '\t' : ',';
  const sourceFormat: 'Harmony TXT' | 'CSV' | 'TSV' =
    startIdx > 0 || filename.toLowerCase().endsWith('.txt')
      ? 'Harmony TXT'
      : delimiter === '\t'
        ? 'TSV'
        : 'CSV';

  const splitRow = (line: string): string[] => {
    if (delimiter === '\t') return line.split('\t').map((s) => s.trim().replace(/^"|"$/g, ''));
    const cols: string[] = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        cols.push(cur.trim());
        cur = '';
      } else {
        cur += ch;
      }
    }
    cols.push(cur.trim());
    return cols;
  };

  const headers = splitRow(headerLine);
  const rows: Array<Record<string, string | number>> = [];
  for (let i = 1; i < lines.length; i++) {
    const vals = splitRow(lines[i]);
    if (vals.length === 0) continue;
    const row: Record<string, string | number> = {};
    for (let c = 0; c < headers.length; c++) {
      const raw = vals[c] ?? '';
      const num = raw !== '' && !Number.isNaN(Number(raw)) ? Number(raw) : raw;
      row[headers[c]] = num;
    }
    rows.push(row);
  }

  return { headers, rows, delimiter, sourceFormat };
}
