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
export async function locate(source, reader = shared()) {
  const d = await reader.decode(source);
  return findSheetsLoc(model(), d.gray, {}).map(({ corners, center, cut }) => ({ corners, center, cut }));
}

/** Ubica y lee todas las hojas de la foto (varias por foto, giradas, etc.). */
export async function readSheets(source, reader = shared()) {
  const d = await reader.decode(source), out = [];
  for (const s of findSheetsLoc(model(), d.gray, {})) out.push(await reader.read(d, { corners: s.corners, located: s }));
  return out;
}

let sharedReader = null;
const shared = () => (sharedReader ||= createReader());
