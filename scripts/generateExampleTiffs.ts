import fs from 'node:fs';
import path from 'node:path';
import { generateSyntheticAdcDataset, generateSyntheticHcsPlateDemo } from '../src/importers/syntheticGenerator';
import { encodeMultiPageTiff } from '../src/importers/tiffCodec';

const outDir = path.resolve(process.cwd(), 'examples');
fs.mkdirSync(outDir, { recursive: true });

function writeSyntheticOmeTiff(
  scenario: 'internalized_adc' | 'membrane_bound_4c' | 'multi_organelle_5ch',
  filename: string
) {
  const gt = generateSyntheticAdcDataset({ scenario, width: 256, height: 256, seed: 42 });
  const ds = gt.dataset;
  const planes = ds.channels.map((ch) => ({
    width: ds.width,
    height: ds.height,
    data: ds.planes[`0_${ch.index}_0`] as Uint16Array,
  }));
  const channelXml = ds.channels
    .map((ch, idx) => `      <Channel ID="Channel:${idx}" Name="${ch.name}"/>`)
    .join('\n');
  const omeXml = `<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="${filename}">
    <AcquisitionDate>2026-01-15T10:00:00Z</AcquisitionDate>
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" SizeX="${ds.width}" SizeY="${ds.height}" SizeZ="1" SizeC="${ds.sizeC}" SizeT="1" PhysicalSizeX="${ds.metadata.pixelSizeUm}" PhysicalSizeXUnit="µm" PhysicalSizeY="${ds.metadata.pixelSizeUm}" PhysicalSizeYUnit="µm">
${channelXml}
    </Pixels>
  </Image>
</OME>`;
  const buf = encodeMultiPageTiff(planes, omeXml);
  fs.writeFileSync(path.join(outDir, filename), new Uint8Array(buf));
  console.log(`Generated ${filename} (${(buf.byteLength / 1024).toFixed(1)} KB, ${ds.sizeC}ch, 16-bit OME-TIFF)`);
}

writeSyntheticOmeTiff('internalized_adc', 'synthetic_adc_internalized_37C_4ch_16bit.ome.tif');
writeSyntheticOmeTiff('membrane_bound_4c', 'synthetic_adc_membrane_bound_4C_4ch_16bit.ome.tif');
writeSyntheticOmeTiff('multi_organelle_5ch', 'synthetic_adc_multi_organelle_5ch_16bit.ome.tif');

// Export example 96-well plate map CSV
const hcs = generateSyntheticHcsPlateDemo();
const csvLines = [
  'Well,CellLine,Compound,ADC_ID,Concentration,Unit,TimeMin,BioRep,TechRep,ControlType',
  ...Object.values(hcs.plateMap.wells)
    .filter((w) => w.controlType !== 'empty')
    .map(
      (w) =>
        `${w.well},${w.cellLine},${w.compound},${w.adcId},${w.concentration ?? ''},${w.concentrationUnit},${w.treatmentDurationMin ?? ''},${w.biologicalReplicate},${w.technicalReplicate},${w.controlType}`
    ),
];
fs.writeFileSync(path.join(outDir, 'synthetic_96well_plate_map.csv'), csvLines.join('\n'), 'utf-8');
console.log('Generated synthetic_96well_plate_map.csv');

// Export example Harmony object-level TXT export
const harmonyTxt = `[Header]
AssayName\tSynthetic_ADC_Internalization
PlateName\tDemoPlate96

[Data]
Row\tColumn\tWellName\tCell_ID\tCell_Area_um2\tWholeCell_ADC_Intensity\tMembrane_ADC_Intensity\tIntracellular_ADC_Intensity\tAcidic_Organelle_ADC_Intensity\tADC_Puncta_Count\tAcidic_Organelle_Count
1\t1\tA01\t1\t412.5\t1842000\t295000\t1547000\t985000\t11\t9
1\t1\tA01\t2\t389.2\t1625000\t271000\t1354000\t862000\t9\t8
1\t2\tA02\t1\t405.1\t1410000\t1120000\t290000\t54000\t1\t7
`;
fs.writeFileSync(path.join(outDir, 'synthetic_harmony_objects_export.txt'), harmonyTxt, 'utf-8');
console.log('Generated synthetic_harmony_objects_export.txt');
