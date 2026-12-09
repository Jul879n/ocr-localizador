# @jul879n/ocr-localizador

[![npm](https://img.shields.io/npm/v/@jul879n/ocr-localizador.svg)](https://www.npmjs.com/package/@jul879n/ocr-localizador) [![license](https://img.shields.io/npm/l/@jul879n/ocr-localizador.svg)](LICENSE)

**Experimental.** AI locator for packing sheets in photos: finds every sheet (rotated, several per photo, partly cut off) and reads them with [`@jul879n/ocr-lector`](https://github.com/Jul879n/ocr-lector). Small int8 U-Net bundled in the package (~99 KB), 100 % in the browser, trained only on synthetic data.

> Current accuracy is **not yet better than the classic table detection** of `@jul879n/ocr-lector` on simple, upright sheets (corner error is larger). It finds more sheets on hard photos. Use it for experiments, not as a replacement.

```sh
npm install @jul879n/ocr-localizador
```

```js
import { readSheets } from "@jul879n/ocr-localizador";

const sheets = await readSheets(file);   // one result per sheet found in the photo
```

Only locate (corners, center, cut-off flag), without reading:

```js
import { locate } from "@jul879n/ocr-localizador";
const found = await locate(file);        // [{ corners, center, cut }]
```

Same inputs as the reader (`File`, `Blob`, URL, `<img>`, `<canvas>`, `ImageBitmap`, `ImageData`). TypeScript types included.

## License

MIT
