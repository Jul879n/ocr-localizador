import type { Source, Sheet, Reader } from "@jul879n/ocr-lector";
export interface Located { corners: number[][]; center: number[]; cut: number; }
export function locate(source: Source, reader?: Reader): Promise<Located[]>;
export function readSheets(source: Source, reader?: Reader): Promise<Sheet[]>;
/** Locator with its own weights and/or reader (e.g. a reader created with a different cell model). */
export function createLocator(opts?: { model?: unknown; reader?: Reader }): {
  locate(source: Source): Promise<Located[]>;
  readSheets(source: Source): Promise<Sheet[]>;
};
