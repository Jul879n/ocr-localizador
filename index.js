// @jul879n/ocr-localizador — API simple (experimental).
import { createReader } from "@jul879n/ocr-lector";
import { loadLoc, findSheetsLoc } from "./locator.js";
import locJson from "./loc.js";

let L = null;
const model = () => (L ||= loadLoc(locJson));

/**
 * Ubica las hojas de una foto: esquinas, centro y si están cortadas.
 * @returns {Promise<Array<{corners:number[][], center:number[], cut:number}>>}
 */
export async function locate(source, reader = shared(), L = model()) {
  const d = await reader.decode(source);
  return findSheetsLoc(L, d.gray, {}).map(({ corners, center, cut }) => ({ corners, center, cut }));
}

/** Ubica y lee todas las hojas de la foto (varias por foto, giradas, etc.). */
export async function readSheets(source, reader = shared(), L = model()) {
  const d = await reader.decode(source), out = [];
  for (const s of findSheetsLoc(L, d.gray, {})) out.push(await reader.read(d, { corners: s.corners, located: s }));
  return out;
}

/**
 * Localizador con modelo y lector propios.
 * @param {{ model?: object, reader?: object }} [opts] model: pesos del localizador; reader: lector de createReader().
 */
export function createLocator(opts = {}) {
  let L = null;
  const own = () => (opts.model ? (L ||= loadLoc(opts.model)) : model()), reader = () => opts.reader || shared();
  return { locate: (source) => locate(source, reader(), own()), readSheets: (source) => readSheets(source, reader(), own()) };
}

let sharedReader = null;
const shared = () => (sharedReader ||= createReader());
