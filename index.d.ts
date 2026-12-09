import type { Source, Sheet, Reader } from "@jul879n/ocr-lector";
export interface Located { corners: number[][]; center: number[]; cut: number; }
export function locate(source: Source, reader?: Reader): Promise<Located[]>;
export function readSheets(source: Source, reader?: Reader): Promise<Sheet[]>;
