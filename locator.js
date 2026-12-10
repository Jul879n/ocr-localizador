// Localizador por IA (spike): red totalmente convolucional (loc.json, contrato en synth/LOC-SPEC.md).
// Pasada A: foto 512×512 -> centro, esquinas y «cortada» de cada hoja. Pasada B: hoja enderezada a rect½ (864×528)
// -> mapas de líneas verticales/horizontales, ocupación y círculos -> rejilla G (misma forma que snapGrid) + ocupación.
import { RW, RH, MX, MT, loadModel, rectify, homography, sample } from "@jul879n/ocr-lector/advanced";

const HDR = 70, ROW_H = (780 - 70) / 12, S0 = 0.447 * 1600, S1 = 0.94 * 1600, SW = (S1 - S0) / 14;
const LPN_X = [0.18 * 1600, 0.358 * 1600], TOTAL_ROW_Y = 990 - 214, ORDEN = [1375, 1591, -125, -64];
const CAJA_X = [0.358 * 1600, 0.447 * 1600]; // «Nro. Caja»
export const HY = [0, HDR, ...Array.from({ length: 12 }, (_, k) => HDR + (k + 1) * ROW_H), RH]; // 15 líneas horizontales
const A_SIDE = 512, B_W = 864, B_H = 528, CW = RW + 2 * MX, CH = RH + MT + 40;
const sig = (v) => 1 / (1 + Math.exp(-v));
// Líneas reales de la plantilla (tabla, res. 1; de synth/gen.py VL-100 y HL-214) para refinar las esquinas.
const TPL_X = [715.5, 772.5, 828.5, 884.5, 941.5, 997.5, 1053.5, 1110.5, 1166.5, 1222.5, 1279.5, 1335.5, 1391.5, 1448.5, 1504.5];
const TPL_Y = [2, 70.5, 129.5, 188.5, 248.5, 307.5, 366.5, 425.5, 484.5, 543.5, 603.5, 662.5, 721.5, 779, 848];

// ---------- red ----------
// Pesos decuantizados una vez (loadModel de reader.js); las salidas de cada conv se rellenan a múltiplo de 4
// con filtros nulos para que el núcleo procese siempre 4 salidas por pasada.
export function loadLoc(json) {
  const T = loadModel(json.tensors);
  for (const t of Object.values(T)) {
    const [O, C, k] = t.shape, Op = Math.ceil(O / 4) * 4;
    if (Op === O) continue;
    const w = new Float32Array(Op * C * k * k); w.set(t.w); t.w = w;
    const b = new Float32Array(Op); b.set(t.b); t.b = b;
  }
  return { ...json, T };
}

// Conv 3×3 (pad 1, stride s) de 4 salidas o0..o0+3 sobre la entrada con borde xp (C×(H+2)×(W+2)) -> out (4×Ho×Wo).
// Ventana deslizante en x como conv4 de reader.js.
function conv3x4(xp, C, PW, PHW, Ho, Wo, s, k, o0, out, ob) {
  const PW2 = 2 * PW, HW = Ho * Wo, C9 = C * 9;
  for (let c = 0; c < C; c++) {
    const qa = (o0 * C + c) * 9, qb = qa + C9, qc = qb + C9, qd = qc + C9, cb = c * PHW;
    const a0 = k[qa], a1 = k[qa + 1], a2 = k[qa + 2], a3 = k[qa + 3], a4 = k[qa + 4], a5 = k[qa + 5], a6 = k[qa + 6], a7 = k[qa + 7], a8 = k[qa + 8];
    const b0 = k[qb], b1 = k[qb + 1], b2 = k[qb + 2], b3 = k[qb + 3], b4 = k[qb + 4], b5 = k[qb + 5], b6 = k[qb + 6], b7 = k[qb + 7], b8 = k[qb + 8];
    const c0 = k[qc], c1 = k[qc + 1], c2 = k[qc + 2], c3 = k[qc + 3], c4 = k[qc + 4], c5 = k[qc + 5], c6 = k[qc + 6], c7 = k[qc + 7], c8 = k[qc + 8];
    const d0 = k[qd], d1 = k[qd + 1], d2 = k[qd + 2], d3 = k[qd + 3], d4 = k[qd + 4], d5 = k[qd + 5], d6 = k[qd + 6], d7 = k[qd + 7], d8 = k[qd + 8];
    for (let y = 0; y < Ho; y++) {
      let p = cb + y * s * PW, r = ob + y * Wo;
      let t0 = xp[p], m0 = xp[p + PW], u0 = xp[p + PW2];
      for (let xx = 0; xx < Wo; xx++, p += s, r++) {
        const t1 = xp[p + 1], m1 = xp[p + PW + 1], u1 = xp[p + PW2 + 1], t2 = xp[p + 2], m2 = xp[p + PW + 2], u2 = xp[p + PW2 + 2];
        out[r] += a0 * t0 + a1 * t1 + a2 * t2 + a3 * m0 + a4 * m1 + a5 * m2 + a6 * u0 + a7 * u1 + a8 * u2;
        out[r + HW] += b0 * t0 + b1 * t1 + b2 * t2 + b3 * m0 + b4 * m1 + b5 * m2 + b6 * u0 + b7 * u1 + b8 * u2;
        out[r + 2 * HW] += c0 * t0 + c1 * t1 + c2 * t2 + c3 * m0 + c4 * m1 + c5 * m2 + c6 * u0 + c7 * u1 + c8 * u2;
        out[r + 3 * HW] += d0 * t0 + d1 * t1 + d2 * t2 + d3 * m0 + d4 * m1 + d5 * m2 + d6 * u0 + d7 * u1 + d8 * u2;
        if (s === 1) { t0 = t1; m0 = m1; u0 = u1; } else { t0 = t2; m0 = m2; u0 = u2; }
      }
    }
  }
}

function conv(a, t, s, relu) {
  const { d, C, H, W } = a, [O, , k] = t.shape, Op = t.b.length;
  const ho = s === 2 ? (H + 1) >> 1 : H, wo = s === 2 ? (W + 1) >> 1 : W, HW = ho * wo; // = PyTorch con pad k//2
  const out = new Float32Array(Op * HW);
  for (let o = 0; o < Op; o++) out.fill(t.b[o], o * HW, (o + 1) * HW);
  if (k === 3) {
    const PW = W + 2, PHW = (H + 2) * PW, xp = new Float32Array(C * PHW + PW); // +1 fila: stride 2 con H impar
    for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) xp.set(d.subarray((c * H + y) * W, (c * H + y + 1) * W), c * PHW + (y + 1) * PW + 1);
    for (let o0 = 0; o0 < Op; o0 += 4) conv3x4(xp, C, PW, PHW, ho, wo, s, t.w, o0, out, o0 * HW);
  } else { // 1×1
    let x = d;
    if (s === 2) { x = new Float32Array(C * HW); for (let c = 0; c < C; c++) for (let y = 0; y < ho; y++) for (let i = 0; i < wo; i++) x[(c * ho + y) * wo + i] = d[(c * H + 2 * y) * W + 2 * i]; }
    const w = t.w;
    for (let o0 = 0; o0 < Op; o0 += 4) {
      const ra = o0 * HW, rb = ra + HW, rc = rb + HW, rd = rc + HW;
      let c = 0;
      for (; c + 3 < C; c += 4) { // 4 entradas × 4 salidas por pasada: 4 veces menos lecturas/escrituras de `out`
        const qa = o0 * C + c, qb = qa + C, qc = qb + C, qd = qc + C, x0 = c * HW, x1 = x0 + HW, x2 = x1 + HW, x3 = x2 + HW;
        const a0 = w[qa], a1 = w[qa + 1], a2 = w[qa + 2], a3 = w[qa + 3], b0 = w[qb], b1 = w[qb + 1], b2 = w[qb + 2], b3 = w[qb + 3];
        const c0 = w[qc], c1 = w[qc + 1], c2 = w[qc + 2], c3 = w[qc + 3], d0 = w[qd], d1 = w[qd + 1], d2 = w[qd + 2], d3 = w[qd + 3];
        for (let i = 0; i < HW; i++) {
          const v0 = x[x0 + i], v1 = x[x1 + i], v2 = x[x2 + i], v3 = x[x3 + i];
          out[ra + i] += a0 * v0 + a1 * v1 + a2 * v2 + a3 * v3; out[rb + i] += b0 * v0 + b1 * v1 + b2 * v2 + b3 * v3;
          out[rc + i] += c0 * v0 + c1 * v1 + c2 * v2 + c3 * v3; out[rd + i] += d0 * v0 + d1 * v1 + d2 * v2 + d3 * v3;
        }
      }
      for (; c < C; c++) {
        const wa = w[o0 * C + c], wb = w[(o0 + 1) * C + c], wc = w[(o0 + 2) * C + c], wd = w[(o0 + 3) * C + c], xb = c * HW;
        for (let i = 0; i < HW; i++) { const v = x[xb + i]; out[ra + i] += wa * v; out[rb + i] += wb * v; out[rc + i] += wc * v; out[rd + i] += wd * v; }
      }
    }
  }
  if (relu) for (let i = 0; i < O * HW; i++) if (out[i] < 0) out[i] = 0;
  return { d: out.subarray(0, O * HW), C: O, H: ho, W: wo };
}

function maxpool({ d, C, H, W }) {
  const h = H >> 1, w = W >> 1, out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) for (let y = 0; y < h; y++) {
    const r0 = (c * H + 2 * y) * W, r1 = r0 + W, o = (c * h + y) * w;
    for (let x = 0; x < w; x++) out[o + x] = Math.max(d[r0 + 2 * x], d[r0 + 2 * x + 1], d[r1 + 2 * x], d[r1 + 2 * x + 1]);
  }
  return { d: out, C, H: h, W: w };
}

function up({ d, C, H, W }) {
  const h = 2 * H, w = 2 * W, out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) for (let y = 0; y < h; y++) {
    const src = (c * H + (y >> 1)) * W, o = (c * h + y) * w;
    for (let x = 0; x < w; x++) out[o + x] = d[src + (x >> 1)];
  }
  return { d: out, C, H: h, W: w };
}

// x: Float32 H×W ya normalizada -> salida {d, C, H, W}.
export function forward(L, x, H, W) {
  const env = { x: { d: x, C: 1, H, W } };
  for (const op of L.ops) {
    const a = Array.isArray(op.in) ? op.in.map((n) => env[n]) : env[op.in];
    let r;
    if (op.op === "conv") r = conv(a, L.T[op.w], op.stride || 1, !!op.relu);
    else if (op.op === "maxpool") r = maxpool(a);
    else if (op.op === "up") r = up(a);
    else if (op.op === "cat") {
      const d = new Float32Array(a.reduce((s, t) => s + t.d.length, 0)); let o = 0;
      for (const t of a) { d.set(t.d, o); o += t.d.length; }
      r = { d, C: a.reduce((s, t) => s + t.C, 0), H: a[0].H, W: a[0].W };
    } else if (op.op === "add") {
      const d = Float32Array.from(a[0].d); for (const t of a.slice(1)) for (let i = 0; i < d.length; i++) d[i] += t.d[i];
      r = { ...a[0], d };
    } else throw new Error("op desconocida: " + op.op);
    env[op.out] = r;
  }
  return env[L.out];
}

// Gris uint8 (o float 0..255) -> entrada normalizada del contrato: (255-g)/255, luego (x-media)/(desv+0,05) por imagen.
export function normalize(g) {
  const x = new Float32Array(g.length); let m = 0;
  for (let i = 0; i < g.length; i++) { x[i] = (255 - g[i]) / 255; m += x[i]; }
  m /= x.length; let v = 0;
  for (let i = 0; i < x.length; i++) v += (x[i] - m) ** 2;
  const sd = Math.sqrt(v / x.length) + 0.05;
  for (let i = 0; i < x.length; i++) x[i] = (x[i] - m) / sd;
  return x;
}

// Celda i de la salida a stride s <-> coordenada continua s·i + 0,5 de la entrada (centro del píxel s·i; convención PIL
// de loc.py/gen.py, la misma de las esquinas que recibe rectify y de las coordenadas de G).
const pos = (i, s) => i * s + 0.5;
const idx = (p, s) => (p - 0.5) / s;

// ---------- pasada A ----------
function toA512(gray, side = A_SIDE) { // promedio por área (lado mayor -> side, 512 por omisión), arriba a la izquierda, relleno 0
  const sc = side / Math.max(gray.w, gray.h), w = Math.min(side, Math.round(gray.w * sc)), h = Math.min(side, Math.round(gray.h * sc));
  const out = new Float32Array(side * side), G = gray.g, GW = gray.w;
  const xb = Array.from({ length: w + 1 }, (_, i) => Math.min(GW, Math.round(i / sc)));
  for (let y = 0; y < h; y++) {
    const y0 = Math.round(y / sc), y1 = Math.max(y0 + 1, Math.min(gray.h, Math.round((y + 1) / sc)));
    for (let x = 0; x < w; x++) {
      const x0 = xb[x], x1 = Math.max(x0 + 1, xb[x + 1]); let s = 0;
      for (let yy = y0; yy < y1; yy++) for (let o = yy * GW + x0, e = yy * GW + x1; o < e; o++) s += G[o];
      out[y * side + x] = s / ((y1 - y0) * (x1 - x0));
    }
  }
  return { g: out, sc };
}

export function passA(L, gray) {
  const { g, sc } = toA512(gray), s = L.stride, os = L.offset_scale, hd = L.heads;
  const Y = forward(L, normalize(g), A_SIDE, A_SIDE), { H, W } = Y, ch = (c) => Y.d.subarray(c * H * W, (c + 1) * H * W);
  const cen = ch(hd.center), found = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = cen[y * W + x]; if (v <= 0) continue; // sigmoide > 0,5
    let peak = true;
    for (let dy = -1; dy <= 1 && peak; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx; if ((!dx && !dy) || yy < 0 || xx < 0 || yy >= H || xx >= W) continue;
      const u = cen[yy * W + xx]; if (u > v || (u === v && (dy < 0 || (dy === 0 && dx < 0)))) { peak = false; break; }
    }
    if (!peak) continue;
    const corners = [0, 1, 2, 3].map((k) => [(pos(x, s) + ch(hd.corners[2 * k])[y * W + x] * os) / sc, (pos(y, s) + ch(hd.corners[2 * k + 1])[y * W + x] * os) / sc]);
    const cx = pos(x, s), cy = pos(y, s), o = y * W + x;
    found.push({ score: sig(v), center: [cx / sc, cy / sc], corners, cut: sig(ch(hd.cut)[o]) });
  }
  // Dos máximos de la misma hoja (más cerca que un cuarto de su tamaño): se queda el más fuerte.
  found.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of found.slice(0, 50)) {
    const size = Math.hypot(f.corners[0][0] - f.corners[2][0], f.corners[0][1] - f.corners[2][1]);
    if (!keep.some((k) => Math.hypot(k.center[0] - f.center[0], k.center[1] - f.center[1]) < 0.25 * size)) keep.push(f);
  }
  return { sheets: keep, map: { center: cen, H, W, sc, s } };
}

// Pasada A del modelo A separado (loca.json, synth/loca.py): foto a LA.side px -> mapas a stride 4: centro, una cresta por
// esquina (TL, TR, BR, BL de la hoja), desplazamiento fino por esquina (subpíxel), desplazamiento grueso centro -> esquinas y «cortada».
// Cada centro agrupa sus esquinas: el pico de la cresta de esquina más fuerte dentro de un radio de la esquina gruesa.
export function passA2(LA, gray, th = 0.5) {
  const side = LA.side, { g, sc } = toA512(gray, side), s = LA.stride, hd = LA.heads, of = LA.offset_fine, oc = LA.offset_coarse;
  const Y = forward(LA, normalize(g), side, side), { H, W } = Y, ch = (c) => Y.d.subarray(c * H * W, (c + 1) * H * W);
  const peaksOf = (m, th) => { // máximos locales 3×3 con logit > th (en empate gana el primero en orden de lectura)
    const out = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const v = m[y * W + x]; if (v <= th) continue;
      let ok = true;
      for (let dy = -1; dy <= 1 && ok; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx; if ((!dx && !dy) || yy < 0 || xx < 0 || yy >= H || xx >= W) continue;
        const u = m[yy * W + xx]; if (u > v || (u === v && (dy < 0 || (dy === 0 && dx < 0)))) { ok = false; break; }
      }
      if (ok) out.push([x, y, v]);
    }
    return out;
  };
  const cen = ch(hd.center), kp = hd.corner.map((c) => peaksOf(ch(c), Math.log(0.1 / 0.9)));
  const found = [];
  for (const [x, y, v] of peaksOf(cen, Math.log(th / (1 - th)))) {
    const o = y * W + x, cx = pos(x, s), cy = pos(y, s);
    const coarse = [0, 1, 2, 3].map((k) => [cx + ch(hd.coarse[2 * k])[o] * oc, cy + ch(hd.coarse[2 * k + 1])[o] * oc]);
    const size = Math.hypot(coarse[2][0] - coarse[0][0], coarse[2][1] - coarse[0][1]), rad = Math.max(24, 0.2 * size);
    const hit = [false, false, false, false];
    const corners = coarse.map((c, k) => {
      let best = null, bd = Infinity;
      for (const [px, py, pv] of kp[k]) {
        const d = Math.hypot(pos(px, s) - c[0], pos(py, s) - c[1]);
        if (d < rad && d / (0.5 + sig(pv)) < bd) { bd = d / (0.5 + sig(pv)); best = [px, py]; }
      }
      if (!best) return [c[0] / sc, c[1] / sc];
      hit[k] = true;
      const p = best[1] * W + best[0];
      return [(pos(best[0], s) + ch(hd.coff[2 * k])[p] * of) / sc, (pos(best[1], s) + ch(hd.coff[2 * k + 1])[p] * of) / sc];
    });
    found.push({ score: sig(v), center: [cx / sc, cy / sc], corners, cornersCoarse: coarse.map((c) => [c[0] / sc, c[1] / sc]), hit, cut: sig(ch(hd.cut)[o]) });
  }
  found.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of found.slice(0, 50)) {
    const size = Math.hypot(f.corners[0][0] - f.corners[2][0], f.corners[0][1] - f.corners[2][1]);
    if (!keep.some((k) => Math.hypot(k.center[0] - f.center[0], k.center[1] - f.center[1]) < 0.25 * size)) keep.push(f);
  }
  return { sheets: keep, map: { center: cen, H, W, sc, s } };
}

// ---------- pasada B ----------
// Hoja enderezada directo a rect½ (864×528, relleno 255): igual que gen.py (transformación de la foto a 860×525).
export function rectHalf(gray, corners) {
  const h = homography([[MX / 2, MT / 2], [(MX + RW) / 2, MT / 2], [(MX + RW) / 2, (MT + RH) / 2], [MX / 2, (MT + RH) / 2]], corners);
  const out = new Float32Array(B_W * B_H).fill(255);
  for (let v = 0; v < 525; v++) for (let u = 0; u < 860; u++) {
    const uu = u + 0.5, vv = v + 0.5, z = h[6] * uu + h[7] * vv + 1;
    out[v * B_W + u] = sample(gray, (h[0] * uu + h[1] * vv + h[2]) / z - 0.5, (h[3] * uu + h[4] * vv + h[5]) / z - 0.5);
  }
  return out;
}

// Máximo de f(i) para i en [a, b] con refinamiento parabólico -> {i (fraccionario), v}.
function peak(f, a, b) {
  a = Math.ceil(a); b = Math.floor(b);
  let bi = a, bv = -Infinity;
  for (let i = a; i <= b; i++) { const v = f(i); if (v > bv) { bv = v; bi = i; } }
  if (bi > a && bi < b) {
    const l = f(bi - 1), r = f(bi + 1), den = l - 2 * bv + r;
    if (den < 0) return { i: bi + Math.max(-0.5, Math.min(0.5, (l - r) / (2 * den))), v: bv };
  }
  return { i: bi, v: bv };
}

// half: rect½ 864×528 (rectHalf, o toHalf de un lienzo res. 1).
export function passB(L, half) {
  const hd = L.heads, Y = forward(L, normalize(half), B_H, B_W), { H, W } = Y;
  const ch = (c) => Y.d.subarray(c * H * W, (c + 1) * H * W);
  return decodeB(ch(hd.vline), ch(hd.hline), ch(hd.occ), ch(hd.circ), W, H, L.stride);
}

// Lectura de máximos sobre los mapas (logits H×W, stride s) -> rejilla G, ocupación, círculos, nº de cajas.
export function decodeB(V, Hm, OC, CI, W, H, s) {
  const at = (m, x, y) => (x < 0 || y < 0 || x >= W || y >= H ? -Infinity : m[y * W + x]);
  // Coordenadas continuas: lienzo res. 1 (u, v) = 2 · rect½ <-> índice de salida i: rect½ = pos(i).
  const toI = (u) => idx(u / 2, s), toU = (i) => 2 * pos(i, s);
  // Corrimiento vertical global (esquinas de la pasada A con hasta ~1 fila de error): la plantilla de 15 líneas se
  // desliza sobre el perfil medio del mapa horizontal y se queda con el mejor calce (cada línea sin cresta resta).
  const x0i = Math.max(0, Math.round(toI(MX + 100))), x1i = Math.min(W - 1, Math.round(toI(MX + 1500))), hp = new Float32Array(H);
  for (let y = 0; y < H; y++) { let t = 0; for (let x = x0i; x <= x1i; x++) t += sig(Hm[y * W + x]); hp[y] = t / (x1i - x0i + 1); }
  let dyI = 0, bestS = -Infinity;
  for (let d = Math.round(toI(1.2 * ROW_H) - toI(0)); d >= -Math.round(toI(1.2 * ROW_H) - toI(0)); d--) {
    let t = 0; for (const ty of HY) { const y = Math.round(toI(ty + MT)) + d; t += (y >= 0 && y < H ? hp[y] : 0) - 0.2; }
    if (t > bestS) { bestS = t; dyI = d; }
  }
  // Líneas horizontales: 15 × 17 muestras.
  const hx = HY.map(() => Array.from({ length: 17 }, (_, k) => MX + (k * RW) / 16));
  let qSum = 0, qN = 0; // calidad: probabilidad media en las crestas encontradas
  const h = HY.map((ty, i) => hx[i].map((u) => {
    const xi = Math.min(W - 1, Math.max(0, Math.round(toI(u)))), c = toI(ty + MT) + dyI, r = toI(0.3 * ROW_H) - toI(0);
    const f = (y) => (at(Hm, xi - 1, y) + 2 * at(Hm, xi, y) + at(Hm, xi + 1, y)) / 4;
    const pk = peak((y) => (y < 0 || y >= H ? -Infinity : f(y)), c - r, c + r); qSum += sig(pk.v); qN++;
    return toU(pk.i);
  }));
  const hAt = (i, u) => { // y de la línea horizontal i en x = u (interpolación lineal entre muestras)
    const t = Math.max(0, Math.min(16, ((u - MX) / RW) * 16)), k = Math.min(15, Math.floor(t)), f = t - k;
    return h[i][k] * (1 - f) + h[i][k + 1] * f;
  };
  // Líneas verticales por fila (0..13): corrimiento común de la fila, luego máximo por línea y por altura,
  // recta x = x0 + pendiente·(y - yc) por mínimos cuadrados ponderados.
  const v = [], vy = [], rx = {}, rs = {}, yc = {};
  for (let row = 0; row < 14; row++) {
    const top = hAt(row, MX + 320), bot = hAt(row + 1, MX + 320); vy.push([top, bot]);
    const yt = Math.ceil(toI(top) + 0.5), yb = Math.floor(toI(bot) - 0.5), ys = [];
    for (let y = Math.max(0, yt); y <= Math.min(H - 1, yb); y++) ys.push(y);
    if (!ys.length) ys.push(Math.max(0, Math.min(H - 1, Math.round(toI((top + bot) / 2)))));
    const prof = (x) => (x < 0 || x >= W ? 0 : ys.reduce((a, y) => a + sig(at(V, x, y)), 0) / ys.length);
    const r12 = Math.round(toI(1.2 * SW) - toI(0)), r30 = toI(0.3 * SW) - toI(0);
    let sh = 0, bs = -Infinity; // corrimiento de la fila: 15 líneas de la plantilla contra el perfil medio de la franja
    for (let d = -r12; d <= r12; d++) { let t = 0; for (let j = 0; j < 15; j++) t += prof(Math.round(toI(MX + S0 + j * SW)) + d) - 0.2; if (t > bs) { bs = t; sh = d; } }
    const vRow = [], xRow = [], sRow = [], yMid = (top + bot) / 2;
    for (let j = 0; j < 15; j++) {
      const c = toI(MX + S0 + j * SW) + sh;
      let sw = 0, sy = 0, sx = 0, syy = 0, sxy = 0;
      for (const y of ys) {
        const p = peak((x) => at(V, x, y), c - r30, c + r30), w = Math.max(1e-3, sig(p.v)), yy = toU(y), xx = toU(p.i);
        sw += w; if (row >= 1 && row <= 12) { qSum += w / ys.length; if (y === ys[0]) qN++; } sy += w * yy; sx += w * xx; syy += w * yy * yy; sxy += w * xx * yy;
      }
      const my = sy / sw, mx = sx / sw, vyy = syy / sw - my * my;
      const sl = ys.length > 2 && vyy > 1e-6 ? Math.max(-0.3, Math.min(0.3, (sxy / sw - mx * my) / vyy)) : 0;
      const xAt = (y) => mx + sl * (y - my);
      vRow.push([xAt(top), xAt(bot)]); xRow.push(xAt(yMid) - MX); sRow.push(sl);
    }
    v.push(vRow);
    if (row >= 1) { rx[row] = xRow; rs[row] = sRow; yc[row] = yMid - MT; }
  }
  const inQty = (u) => u >= MX + S0 && u <= MX + S1;
  const ys = Array.from({ length: 13 }, (_, i) => { const p = hx[i + 1].map((u, k) => [u, h[i + 1][k]]).filter(([u]) => inQty(u)); return p.reduce((a, q) => a + q[1], 0) / p.length - MT; });
  const xs = Array.from({ length: 15 }, (_, j) => { let t = 0; for (let r = 1; r <= 12; r++) t += rx[r][j]; return t / 12; });
  const G = { xs, ys, rx, rs, yc, grid: { v, vy, h, hx } };
  // Promedio de un mapa (sigmoide) en un rectángulo de la tabla (res. 1), achicado 15 % por lado.
  const mean = (m, x0, x1, y0, y1) => {
    const dx = 0.15 * (x1 - x0), dy = 0.15 * (y1 - y0);
    let i0 = Math.ceil(toI(x0 + dx + MX)), i1 = Math.floor(toI(x1 - dx + MX)), j0 = Math.ceil(toI(y0 + dy + MT)), j1 = Math.floor(toI(y1 - dy + MT));
    if (i1 < i0) i0 = i1 = Math.round(toI((x0 + x1) / 2 + MX));
    if (j1 < j0) j0 = j1 = Math.round(toI((y0 + y1) / 2 + MT));
    let t = 0, n = 0;
    for (let j = Math.max(0, j0); j <= Math.min(H - 1, j1); j++) for (let i = Math.max(0, i0); i <= Math.min(W - 1, i1); i++) { t += sig(m[j * W + i]); n++; }
    return n ? t / n : 0;
  };
  const band = (row) => (row === 13 ? [hAt(13, MX + S0) - MT, hAt(14, MX + S0) - MT] : [ys[row - 1], ys[row]]);
  const occ = {}, occP = {};
  const put = (k, p) => { occP[k] = p; occ[k] = p > 0.5; };
  for (let row = 1; row <= 13; row++) {
    const [y0, y1] = band(row);
    for (let c = 0; c < 14; c++) put(`${row}:${c}`, mean(OC, rx[row][c], rx[row][c + 1], y0, y1));
    put(`${row}:total`, mean(OC, rx[row][14], RW, y0, y1));
    if (row <= 12) put(`${row}:lpn`, mean(OC, LPN_X[0], LPN_X[1], y0, y1));
  }
  { const [y0, y1] = band(13); put("13:cajas", mean(OC, 280, 540, y0, y1)); }
  put("-1:orden", mean(OC, ORDEN[0], ORDEN[1], ORDEN[2], ORDEN[3]));
  const circP = Array.from({ length: 12 }, (_, i) => mean(CI, CAJA_X[0], CAJA_X[1], ys[i], ys[i + 1]));
  const circled = circP.map((p, i) => (p > 0.5 ? i + 1 : 0)).filter(Boolean);
  let nBoxes = 0;
  for (let r = 1; r <= 12; r++) if (occ[`${r}:total`] || occ[`${r}:lpn`] || Array.from({ length: 14 }, (_, c) => occ[`${r}:${c}`]).some(Boolean)) nBoxes = r;
  if (circled.length) nBoxes = Math.max(nBoxes, circled[circled.length - 1]);
  // Cruces línea horizontal i × vertical j (i = 1..13) leídos en el mapa, con su posición en la plantilla (para refinar esquinas).
  const pts = [];
  for (let i = 1; i <= 13; i++) for (let j = 0; j < 15; j++) {
    const x = v[i][j][0];
    pts.push({ t: [MX + TPL_X[j] + (i === 13 && j === 0 ? 1 : 0), MT + TPL_Y[i]], d: [x, hAt(i, x)] });
  }
  return { G, occ, occP, circled, circP, nBoxes, pts, q: qSum / qN, maps: { V, H: Hm, occ: OC, circ: CI, w: W, h: H, s } };
}

// -> [{corners, G, occ, nBoxes, circled, rect, ...}] ordenadas como findSheets (arriba abajo, izquierda a derecha).
// info (opcional) recibe {cut: hojas descartadas, A: mapa del centro, msA, msB}.
export function findSheetsLoc(L, gray, info = {}, maxB = 4) {
  const t0 = performance.now(), A = L.A ? passA2(L.A, gray) : passA(L, gray), t1 = performance.now();
  info.cut = A.sheets.filter((f) => f.cut > 0.5); info.A = A.map; info.msA = t1 - t0;
  const out = A.sheets.filter((f) => f.cut <= 0.5).map((f) => {
    // Pasada B a rect½ con las esquinas de A; con las líneas leídas se corrigen las esquinas y se repite hasta que
    // dejan de moverse (< 2 px) o se acaban las pasadas.
    let corners = f.corners, B = passB(L, rectHalf(gray, corners)), n = 1, move = Infinity;
    while (n < maxB) {
      // (affine = true daba peores resultados en las pruebas: ver informe; se deja la homografía completa.)
      const next = refineCorners(corners, B.pts);
      move = Math.max(...next.map((q, i) => Math.hypot(q[0] - corners[i][0], q[1] - corners[i][1])));
      if (move < 2) break;
      corners = next; B = passB(L, rectHalf(gray, corners)); n++;
    }
    return { ...f, corners, cornersA: f.corners, passesB: n, rect: rectify(gray, corners), ...B };
  });
  info.msB = performance.now() - t1;
  return out.sort((a, b) => (Math.abs(a.center[1] - b.center[1]) > gray.h * 0.2 ? a.center[1] - b.center[1] : a.center[0] - b.center[0]));
}

// Resuelve las ecuaciones normales (n×n, aumentada) por eliminación gaussiana con pivote.
function gauss(A, n) {
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < n + 1; k++) A[r][k] -= f * A[c][k]; }
  }
  const h = new Array(n);
  for (let r = n - 1; r >= 0; r--) { let t = A[r][n]; for (let k = r + 1; k < n; k++) t -= A[r][k] * h[k]; h[r] = t / A[r][r]; }
  return h;
}
// Ajuste por mínimos cuadrados plantilla -> detectado (coordenadas escaladas a ~1): afín (6 parámetros, estable cuando
// las esquinas todavía están lejos) u homografía (8). Devuelve la función que lleva un punto de la plantilla al lienzo leído.
function lsqMap(pairs, affine) {
  const S = 1000, n = affine ? 3 : 8, A = Array.from({ length: n }, () => new Float64Array(n + 1)), B = Array.from({ length: n }, () => new Float64Array(n + 1));
  for (const { t: [x0, y0], d: [u0, v0] } of pairs) {
    const x = x0 / S, y = y0 / S, u = u0 / S, v = v0 / S;
    if (affine) { const r = [x, y, 1]; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) { A[i][j] += r[i] * r[j]; B[i][j] += r[i] * r[j]; } A[i][3] += r[i] * u; B[i][3] += r[i] * v; } continue; }
    for (const [r, b] of [[[x, y, 1, 0, 0, 0, -u * x, -u * y], u], [[0, 0, 0, x, y, 1, -v * x, -v * y], v]])
      for (let i = 0; i < 8; i++) { for (let j = 0; j < 8; j++) A[i][j] += r[i] * r[j]; A[i][8] += r[i] * b; }
  }
  if (affine) { const a = gauss(A, 3), b = gauss(B, 3); return (q) => { const x = q[0] / S, y = q[1] / S; return [S * (a[0] * x + a[1] * y + a[2]), S * (b[0] * x + b[1] * y + b[2])]; }; }
  const h = gauss(A, 8);
  return (q) => { const x = q[0] / S, y = q[1] / S, z = h[6] * x + h[7] * y + 1; return [(S * (h[0] * x + h[1] * y + h[2])) / z, (S * (h[3] * x + h[4] * y + h[5])) / z]; };
}

// Esquinas corregidas: la plantilla debe caer sobre las líneas leídas; se lleva por la homografía lienzo->foto vigente.
export function refineCorners(corners, pts, affine = false) {
  const T = lsqMap(pts, affine), C = [[MX, MT], [MX + RW, MT], [MX + RW, MT + RH], [MX, MT + RH]], H = homography(C, corners);
  return C.map((c) => {
    const [x, y] = T(c), z = H[6] * x + H[7] * y + 1;
    return [(H[0] * x + H[1] * y + H[2]) / z, (H[3] * x + H[4] * y + H[5]) / z];
  });
}

// Rejilla de geometría clásica (snapGrid) en el formato de labels.grid (lienzo res. 1), para medir y dibujar igual.
export function gridOf(G) {
  if (G.grid) return G.grid;
  const hy = [0, ...G.ys, RH], hx = hy.map(() => Array.from({ length: 17 }, (_, k) => MX + (k * RW) / 16));
  const v = [], vy = [];
  for (let row = 0; row < 14; row++) {
    const top = (row === 13 ? TOTAL_ROW_Y : hy[row]) + MT, bot = hy[row + 1] + MT; vy.push([top, bot]);
    const xs = row >= 1 ? G.rx[row] : G.xs, sl = row >= 1 ? G.rs[row] : xs.map(() => 0), yc = (row >= 1 ? G.yc[row] : (top + bot) / 2 - MT) + MT;
    v.push(xs.map((x, j) => [MX + x + sl[j] * (top - yc), MX + x + sl[j] * (bot - yc)]));
  }
  return { v, vy, h: hy.map((y, i) => hx[i].map(() => y + MT)), hx };
}

export const LOC_CANVAS = { w: CW, h: CH };

// Cuadrilátero (lienzo res. 1) de una celda "fila:col" según una rejilla en formato labels.grid; col también "caja"
// (columna «Nro. Caja», donde va el número encerrado).
export function cellQuad(grid, key) {
  const [r, c] = key.split(":"), row = +r;
  if (c === "orden") return [[ORDEN[0], ORDEN[2]], [ORDEN[1], ORDEN[2]], [ORDEN[1], ORDEN[3]], [ORDEN[0], ORDEN[3]]].map(([x, y]) => [x + MX, y + MT]);
  const [t, b] = grid.vy[row];
  if (/^\d+$/.test(c)) { const a = grid.v[row][+c], d = grid.v[row][+c + 1]; return [[a[0], t], [d[0], t], [d[1], b], [a[1], b]]; }
  const [x0, x1] = c === "lpn" ? LPN_X.map((x) => x + MX) : c === "caja" ? CAJA_X.map((x) => x + MX) : c === "cajas" ? [280 + MX, 540 + MX]
    : [(grid.v[row][14][0] + grid.v[row][14][1]) / 2, MX + RW];
  return [[x0, t], [x1, t], [x1, b], [x0, b]];
}
