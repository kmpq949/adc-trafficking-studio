import { inflateSync } from 'fflate';
import type { TypedPixelArray } from '../types';

export interface TiffPage {
  width: number;
  height: number;
  bitsPerSample: number;
  sampleFormat: number; // 1 = uint, 2 = int, 3 = float
  samplesPerPixel: number;
  compression: number;
  imageDescription?: string;
  xResolution?: number;
  yResolution?: number;
  resolutionUnit?: number;
  data: TypedPixelArray;
}

export interface OmeMetadata {
  sizeX?: number;
  sizeY?: number;
  sizeZ?: number;
  sizeC?: number;
  sizeT?: number;
  dimensionOrder?: string;
  physicalSizeXUm?: number;
  physicalSizeYUm?: number;
  physicalSizeZUm?: number;
  acquisitionDate?: string;
  channelNames: string[];
  exposureTimesMs: Record<number, number>;
  objective?: string;
}

const TYPE_SIZES: Record<number, number> = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  6: 1, // SBYTE
  7: 1, // UNDEFINED
  8: 2, // SSHORT
  9: 4, // SLONG
  10: 8, // SRATIONAL
  11: 4, // FLOAT
  12: 8, // DOUBLE
};

function decodePackBits(src: Uint8Array, expectedBytes: number): Uint8Array {
  const out = new Uint8Array(expectedBytes);
  let sp = 0;
  let dp = 0;
  while (sp < src.length && dp < expectedBytes) {
    let n = src[sp++];
    if (n > 127) n -= 256;
    if (n >= 0) {
      const count = Math.min(n + 1, expectedBytes - dp, src.length - sp);
      out.set(src.subarray(sp, sp + count), dp);
      sp += n + 1;
      dp += count;
    } else if (n !== -128) {
      const count = Math.min(-n + 1, expectedBytes - dp);
      const val = src[sp++];
      out.fill(val, dp, dp + count);
      dp += count;
    }
  }
  return out;
}

/** TIFF LZW decompression (MSB-first bit order, Clear=256, EOI=257, early-change TIFF convention) */
function decodeTiffLzw(src: Uint8Array, expectedBytes: number): Uint8Array {
  const out = new Uint8Array(expectedBytes);
  let outPos = 0;
  let bitPos = 0;
  const totalBits = src.length * 8;

  let codeSize = 9;
  let nextCode = 258;
  const table: Uint8Array[] = new Array(4096);
  for (let i = 0; i < 256; i++) {
    table[i] = new Uint8Array([i]);
  }

  const readCode = (bits: number): number => {
    if (bitPos + bits > totalBits) return 257;
    let code = 0;
    for (let i = 0; i < bits; i++) {
      const byteIdx = bitPos >> 3;
      const bitInByte = 7 - (bitPos & 7);
      code = (code << 1) | ((src[byteIdx] >> bitInByte) & 1);
      bitPos++;
    }
    return code;
  };

  let prevEntry: Uint8Array | null = null;
  while (outPos < expectedBytes) {
    const code = readCode(codeSize);
    if (code === 257) break;
    if (code === 256) {
      codeSize = 9;
      nextCode = 258;
      prevEntry = null;
      continue;
    }
    let entry: Uint8Array;
    if (code < nextCode && table[code]) {
      entry = table[code];
    } else if (code === nextCode && prevEntry) {
      entry = new Uint8Array(prevEntry.length + 1);
      entry.set(prevEntry);
      entry[prevEntry.length] = prevEntry[0];
    } else {
      break;
    }

    const writeLen = Math.min(entry.length, expectedBytes - outPos);
    out.set(entry.subarray(0, writeLen), outPos);
    outPos += writeLen;

    if (prevEntry && nextCode < 4096) {
      const newEntry = new Uint8Array(prevEntry.length + 1);
      newEntry.set(prevEntry);
      newEntry[prevEntry.length] = entry[0];
      table[nextCode++] = newEntry;
      if (nextCode === 511) codeSize = 10;
      else if (nextCode === 1023) codeSize = 11;
      else if (nextCode === 2047) codeSize = 12;
    }
    prevEntry = entry;
  }
  return out;
}

function undoHorizontalDifferencing(
  raw: Uint8Array,
  width: number,
  height: number,
  bitsPerSample: number,
  samplesPerPixel: number,
  littleEndian: boolean
): void {
  if (bitsPerSample === 8) {
    const stride = width * samplesPerPixel;
    for (let y = 0; y < height; y++) {
      const rowStart = y * stride;
      for (let x = samplesPerPixel; x < stride; x++) {
        raw[rowStart + x] = (raw[rowStart + x] + raw[rowStart + x - samplesPerPixel]) & 0xff;
      }
    }
  } else if (bitsPerSample === 16) {
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const stride = width * samplesPerPixel;
    for (let y = 0; y < height; y++) {
      const rowBase = y * stride;
      for (let x = samplesPerPixel; x < stride; x++) {
        const cur = dv.getUint16((rowBase + x) * 2, littleEndian);
        const prev = dv.getUint16((rowBase + x - samplesPerPixel) * 2, littleEndian);
        dv.setUint16((rowBase + x) * 2, (cur + prev) & 0xffff, littleEndian);
      }
    }
  }
}

/** Parse standard single-page or multi-page TIFF (8-bit, 16-bit, 32-bit float) preserving native intensities */
export function parseTiff(buffer: ArrayBuffer): TiffPage[] {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (bytes.length < 8) {
    throw new Error('Invalid TIFF: file too small');
  }
  const byteOrder = String.fromCharCode(bytes[0], bytes[1]);
  const littleEndian = byteOrder === 'II';
  if (!littleEndian && byteOrder !== 'MM') {
    throw new Error(`Invalid TIFF byte order header: "${byteOrder}"`);
  }
  const magic = view.getUint16(2, littleEndian);
  if (magic !== 42) {
    throw new Error(`Unsupported TIFF magic number ${magic} (BigTIFF 43 requires local Python engine)`);
  }

  let ifdOffset = view.getUint32(4, littleEndian);
  const pages: TiffPage[] = [];
  const visitedOffsets = new Set<number>();

  while (ifdOffset !== 0 && ifdOffset < bytes.length && !visitedOffsets.has(ifdOffset)) {
    visitedOffsets.add(ifdOffset);
    const numEntries = view.getUint16(ifdOffset, littleEndian);
    const tags = new Map<number, { type: number; count: number; values: number[]; text?: string }>();

    let cursor = ifdOffset + 2;
    for (let i = 0; i < numEntries; i++) {
      const tag = view.getUint16(cursor, littleEndian);
      const type = view.getUint16(cursor + 2, littleEndian);
      const count = view.getUint32(cursor + 4, littleEndian);
      const typeSize = TYPE_SIZES[type] ?? 1;
      const totalBytes = typeSize * count;
      const valueOffset = totalBytes <= 4 ? cursor + 8 : view.getUint32(cursor + 8, littleEndian);

      const values: number[] = [];
      let text: string | undefined;

      if (type === 2) {
        // ASCII
        const end = Math.min(bytes.length, valueOffset + count);
        let str = '';
        for (let b = valueOffset; b < end; b++) {
          if (bytes[b] === 0) break;
          str += String.fromCharCode(bytes[b]);
        }
        text = str;
      } else {
        for (let k = 0; k < count; k++) {
          const p = valueOffset + k * typeSize;
          if (p + typeSize > bytes.length) break;
          if (type === 1 || type === 7) values.push(view.getUint8(p));
          else if (type === 3) values.push(view.getUint16(p, littleEndian));
          else if (type === 4) values.push(view.getUint32(p, littleEndian));
          else if (type === 5) {
            const num = view.getUint32(p, littleEndian);
            const den = view.getUint32(p + 4, littleEndian);
            values.push(den !== 0 ? num / den : 0);
          } else if (type === 11) values.push(view.getFloat32(p, littleEndian));
          else if (type === 12) values.push(view.getFloat64(p, littleEndian));
          else values.push(view.getUint8(p));
        }
      }
      tags.set(tag, { type, count, values, text });
      cursor += 12;
    }

    const nextIfdOffset = view.getUint32(cursor, littleEndian);

    const width = tags.get(256)?.values[0] ?? 0;
    const height = tags.get(257)?.values[0] ?? 0;
    const bitsArr = tags.get(258)?.values ?? [8];
    const bitsPerSample = bitsArr[0] ?? 8;
    const compression = tags.get(259)?.values[0] ?? 1;
    const samplesPerPixel = tags.get(277)?.values[0] ?? 1;
    const rowsPerStrip = tags.get(278)?.values[0] ?? height;
    const stripOffsets = tags.get(273)?.values ?? [];
    const stripByteCounts = tags.get(279)?.values ?? [];
    const predictor = tags.get(317)?.values[0] ?? 1;
    const sampleFormat = tags.get(339)?.values[0] ?? 1;
    const imageDescription = tags.get(270)?.text;
    const xResolution = tags.get(282)?.values[0];
    const yResolution = tags.get(283)?.values[0];
    const resolutionUnit = tags.get(296)?.values[0];

    if (width > 0 && height > 0 && stripOffsets.length > 0) {
      const bytesPerSample = Math.ceil(bitsPerSample / 8);
      const rowBytes = width * samplesPerPixel * bytesPerSample;
      const rawImage = new Uint8Array(height * rowBytes);
      let destOffset = 0;

      for (let s = 0; s < stripOffsets.length; s++) {
        const start = stripOffsets[s];
        const rowsInStrip = Math.min(rowsPerStrip, height - s * rowsPerStrip);
        const expectedStripBytes = rowsInStrip * rowBytes;
        const byteCount = stripByteCounts[s] ?? expectedStripBytes;
        const chunk = bytes.subarray(start, Math.min(bytes.length, start + byteCount));

        let decoded: Uint8Array;
        if (compression === 1) {
          decoded = chunk;
        } else if (compression === 5) {
          decoded = decodeTiffLzw(chunk, expectedStripBytes);
        } else if (compression === 8 || compression === 32946) {
          decoded = inflateSync(chunk);
        } else if (compression === 32773) {
          decoded = decodePackBits(chunk, expectedStripBytes);
        } else {
          throw new Error(`Unsupported TIFF compression code: ${compression}`);
        }

        const copyLen = Math.min(decoded.length, rawImage.length - destOffset, expectedStripBytes);
        rawImage.set(decoded.subarray(0, copyLen), destOffset);
        destOffset += expectedStripBytes;
      }

      if (predictor === 2) {
        undoHorizontalDifferencing(rawImage, width, height, bitsPerSample, samplesPerPixel, littleEndian);
      }

      const numPixels = width * height;
      const rawDv = new DataView(rawImage.buffer, rawImage.byteOffset, rawImage.byteLength);

      // If multichannel interleaved RGB inside one IFD, split into separate monochrome pages
      const channelPlanes: TypedPixelArray[] = [];
      for (let c = 0; c < samplesPerPixel; c++) {
        if (bitsPerSample === 32 && sampleFormat === 3) {
          const arr = new Float32Array(numPixels);
          for (let p = 0; p < numPixels; p++) {
            arr[p] = rawDv.getFloat32((p * samplesPerPixel + c) * 4, littleEndian);
          }
          channelPlanes.push(arr);
        } else if (bitsPerSample === 16 || bitsPerSample === 12) {
          const arr = new Uint16Array(numPixels);
          for (let p = 0; p < numPixels; p++) {
            arr[p] = rawDv.getUint16((p * samplesPerPixel + c) * 2, littleEndian);
          }
          channelPlanes.push(arr);
        } else {
          const arr = new Uint8Array(numPixels);
          for (let p = 0; p < numPixels; p++) {
            arr[p] = rawImage[p * samplesPerPixel + c];
          }
          channelPlanes.push(arr);
        }
      }

      for (const plane of channelPlanes) {
        pages.push({
          width,
          height,
          bitsPerSample,
          sampleFormat,
          samplesPerPixel: 1,
          compression,
          imageDescription,
          xResolution,
          yResolution,
          resolutionUnit,
          data: plane,
        });
      }
    }

    ifdOffset = nextIfdOffset;
  }

  return pages;
}

/** Parse OME-XML embedded inside TIFF ImageDescription tag */
export function parseOmeXml(xml?: string): OmeMetadata | null {
  if (!xml || !xml.includes('OME')) return null;

  const attr = (tag: string, name: string): string | undefined => {
    const regex = new RegExp(`<[^>]*${tag}[^>]*\\b${name}="([^"]+)"`, 'i');
    return xml.match(regex)?.[1];
  };

  const toNum = (v?: string): number | undefined => {
    if (!v) return undefined;
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  };

  const unitScaleToUm = (unit?: string): number => {
    if (!unit) return 1;
    if (unit === 'nm') return 0.001;
    if (unit === 'mm') return 1000;
    if (unit === 'cm') return 10000;
    return 1; // µm / um default
  };

  const sizeX = toNum(attr('Pixels', 'SizeX'));
  const sizeY = toNum(attr('Pixels', 'SizeY'));
  const sizeZ = toNum(attr('Pixels', 'SizeZ'));
  const sizeC = toNum(attr('Pixels', 'SizeC'));
  const sizeT = toNum(attr('Pixels', 'SizeT'));
  const dimensionOrder = attr('Pixels', 'DimensionOrder');

  const physXRaw = toNum(attr('Pixels', 'PhysicalSizeX'));
  const physYRaw = toNum(attr('Pixels', 'PhysicalSizeY'));
  const physZRaw = toNum(attr('Pixels', 'PhysicalSizeZ'));
  const physXUnit = attr('Pixels', 'PhysicalSizeXUnit');
  const physYUnit = attr('Pixels', 'PhysicalSizeYUnit');
  const physZUnit = attr('Pixels', 'PhysicalSizeZUnit');

  const acqDateMatch = xml.match(/<AcquisitionDate>([^<]+)<\/AcquisitionDate>/i);
  const channelNames: string[] = [];
  const channelRegex = /<Channel\b[^>]*>/gi;
  let match: RegExpExecArray | null;
  while ((match = channelRegex.exec(xml)) !== null) {
    const nameMatch = match[0].match(/\bName="([^"]+)"/i);
    channelNames.push(nameMatch ? nameMatch[1] : `Channel ${channelNames.length + 1}`);
  }

  const exposureTimesMs: Record<number, number> = {};
  const planeRegex = /<Plane\b[^>]*>/gi;
  while ((match = planeRegex.exec(xml)) !== null) {
    const cMatch = match[0].match(/\bTheC="(\d+)"/i);
    const expMatch = match[0].match(/\bExposureTime="([^"]+)"/i);
    if (cMatch && expMatch) {
      const cIdx = Number(cMatch[1]);
      const expVal = Number(expMatch[1]);
      if (Number.isFinite(expVal)) {
        exposureTimesMs[cIdx] = expVal < 5 ? expVal * 1000 : expVal;
      }
    }
  }

  const mag = attr('Objective', 'NominalMagnification');
  const na = attr('Objective', 'LensNA');
  const objective = mag ? `${mag}x${na ? ` / NA ${na}` : ''}` : undefined;

  return {
    sizeX,
    sizeY,
    sizeZ,
    sizeC,
    sizeT,
    dimensionOrder,
    physicalSizeXUm: physXRaw !== undefined ? physXRaw * unitScaleToUm(physXUnit) : undefined,
    physicalSizeYUm: physYRaw !== undefined ? physYRaw * unitScaleToUm(physYUnit) : undefined,
    physicalSizeZUm: physZRaw !== undefined ? physZRaw * unitScaleToUm(physZUnit) : undefined,
    acquisitionDate: acqDateMatch?.[1],
    channelNames,
    exposureTimesMs,
    objective,
  };
}

/** Write one or more monochrome 16-bit or 32-bit float planes into a standard multi-page (OME-)TIFF ArrayBuffer */
export function encodeMultiPageTiff(
  planes: Array<{ width: number; height: number; data: Uint16Array | Uint8Array | Float32Array }>,
  omeXmlDescription?: string
): ArrayBuffer {
  if (planes.length === 0) throw new Error('Cannot encode empty TIFF');

  const descBytes = omeXmlDescription ? new TextEncoder().encode(omeXmlDescription + '\0') : null;
  const pageEntries: Array<{
    width: number;
    height: number;
    bitsPerSample: number;
    sampleFormat: number;
    rawBytes: Uint8Array;
    descBytes: Uint8Array | null;
  }> = planes.map((p, idx) => {
    let bitsPerSample = 16;
    let sampleFormat = 1;
    let rawBytes: Uint8Array;
    if (p.data instanceof Uint8Array) {
      bitsPerSample = 8;
      sampleFormat = 1;
      rawBytes = p.data;
    } else if (p.data instanceof Float32Array) {
      bitsPerSample = 32;
      sampleFormat = 3;
      rawBytes = new Uint8Array(p.data.buffer, p.data.byteOffset, p.data.byteLength);
    } else {
      bitsPerSample = 16;
      sampleFormat = 1;
      rawBytes = new Uint8Array(p.data.buffer, p.data.byteOffset, p.data.byteLength);
    }
    return {
      width: p.width,
      height: p.height,
      bitsPerSample,
      sampleFormat,
      rawBytes,
      descBytes: idx === 0 ? descBytes : null,
    };
  });

  // Compute total byte size: 8-byte header + for each page (IFD + extra desc + pixel strip)
  let totalSize = 8;
  const layout = pageEntries.map((entry) => {
    const numTags = entry.descBytes ? 11 : 10;
    const ifdOffset = totalSize;
    const ifdSize = 2 + numTags * 12 + 4;
    totalSize += ifdSize;
    const descOffset = entry.descBytes && entry.descBytes.length > 4 ? totalSize : 0;
    if (descOffset > 0 && entry.descBytes) totalSize += entry.descBytes.length + (entry.descBytes.length % 2);
    const dataOffset = totalSize;
    totalSize += entry.rawBytes.length + (entry.rawBytes.length % 2);
    return { entry, numTags, ifdOffset, descOffset, dataOffset };
  });

  const out = new ArrayBuffer(totalSize);
  const outBytes = new Uint8Array(out);
  const view = new DataView(out);

  // Header: Little-endian "II", magic 42, first IFD offset = 8
  outBytes[0] = 0x49;
  outBytes[1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, layout[0].ifdOffset, true);

  const writeTag = (pos: number, tag: number, type: number, count: number, value: number) => {
    view.setUint16(pos, tag, true);
    view.setUint16(pos + 2, type, true);
    view.setUint32(pos + 4, count, true);
    if (type === 3 && count === 1) {
      view.setUint16(pos + 8, value, true);
      view.setUint16(pos + 10, 0, true);
    } else {
      view.setUint32(pos + 8, value, true);
    }
  };

  for (let i = 0; i < layout.length; i++) {
    const { entry, numTags, ifdOffset, descOffset, dataOffset } = layout[i];
    const nextIfd = i + 1 < layout.length ? layout[i + 1].ifdOffset : 0;
    let pos = ifdOffset;
    view.setUint16(pos, numTags, true);
    pos += 2;

    // Tags MUST be sorted in ascending tag ID order per TIFF 6.0 spec
    writeTag(pos, 256, 4, 1, entry.width); pos += 12; // ImageWidth
    writeTag(pos, 257, 4, 1, entry.height); pos += 12; // ImageLength
    writeTag(pos, 258, 3, 1, entry.bitsPerSample); pos += 12; // BitsPerSample
    writeTag(pos, 259, 3, 1, 1); pos += 12; // Compression = Uncompressed
    writeTag(pos, 262, 3, 1, 1); pos += 12; // PhotometricInterpretation = BlackIsZero
    if (entry.descBytes) {
      const val =
        entry.descBytes.length <= 4
          ? entry.descBytes.reduce((acc, b, idx) => acc | (b << (8 * idx)), 0)
          : descOffset;
      writeTag(pos, 270, 2, entry.descBytes.length, val);
      pos += 12;
    }
    writeTag(pos, 273, 4, 1, dataOffset); pos += 12; // StripOffsets
    writeTag(pos, 277, 3, 1, 1); pos += 12; // SamplesPerPixel
    writeTag(pos, 278, 4, 1, entry.height); pos += 12; // RowsPerStrip
    writeTag(pos, 279, 4, 1, entry.rawBytes.length); pos += 12; // StripByteCounts
    writeTag(pos, 339, 3, 1, entry.sampleFormat); pos += 12; // SampleFormat

    view.setUint32(pos, nextIfd, true);

    if (entry.descBytes && descOffset > 0) {
      outBytes.set(entry.descBytes, descOffset);
    }
    outBytes.set(entry.rawBytes, dataOffset);
  }

  return out;
}
