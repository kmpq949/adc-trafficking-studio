import type {
  CellSegmentationParams,
  ChannelConfig,
  CompartmentParams,
  NuclearSegmentationParams,
  PixelColocalizationConfig,
  PlateMapConfig,
  PreprocessingConfig,
  PunctaDetectionParams,
  TrainedRandomForestModel,
} from '../types';

export interface SavedAnalysisProject {
  id: string;
  name: string;
  softwareVersion: string;
  savedAt: string;
  datasetChecksum: string;
  datasetName: string;
  pixelSizeUm: number | null;
  channels: ChannelConfig[];
  preprocessing: PreprocessingConfig;
  nuclearParams: NuclearSegmentationParams;
  cellParams: CellSegmentationParams;
  adcPunctaParams: PunctaDetectionParams;
  organellePunctaParams: PunctaDetectionParams;
  compartmentParams: CompartmentParams;
  pixelColocConfig: PixelColocalizationConfig;
  plateMap: PlateMapConfig;
  trainedAdcModel: TrainedRandomForestModel | null;
  trainedOrganelleModel: TrainedRandomForestModel | null;
  qcExcludedCellIds: number[];
  randomizationSeed: number;
  randomizationIterations: number;
}

const DB_NAME = 'adc_trafficking_studio_db';
const DB_VERSION = 1;
const STORE_PROJECTS = 'projects';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this environment'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_PROJECTS)) {
        db.createObjectStore(STORE_PROJECTS, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export async function saveProjectToIndexedDb(project: SavedAnalysisProject): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_PROJECTS, 'readwrite');
    tx.objectStore(STORE_PROJECTS).put(project);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save project'));
  });
}

export async function listSavedProjectsFromIndexedDb(): Promise<SavedAnalysisProject[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_PROJECTS, 'readonly');
    const req = tx.objectStore(STORE_PROJECTS).getAll();
    req.onsuccess = () => {
      const list = (req.result as SavedAnalysisProject[]).sort((a, b) =>
        b.savedAt.localeCompare(a.savedAt)
      );
      resolve(list);
    };
    req.onerror = () => reject(req.error ?? new Error('Failed to list projects'));
  });
}

export async function deleteProjectFromIndexedDb(projectId: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_PROJECTS, 'readwrite');
    tx.objectStore(STORE_PROJECTS).delete(projectId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete project'));
  });
}

export function serializeProjectPackage(project: SavedAnalysisProject): string {
  return JSON.stringify(project, null, 2);
}

export function parseProjectPackage(jsonText: string): SavedAnalysisProject {
  const parsed = JSON.parse(jsonText) as SavedAnalysisProject;
  if (!parsed || !parsed.id || !parsed.preprocessing || !parsed.nuclearParams) {
    throw new Error('Invalid ADC Trafficking Studio project package JSON');
  }
  return parsed;
}
