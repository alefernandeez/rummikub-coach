// Visión offline: detector (centros + "arriba" + tamaño) y clasificador (número, color, girada).
// Misma lógica que ml/infer.py.
(function (root) {
  const CW = 48, CH = 64, MARGIN = 1.12, DET_SIZE = 960, THR = 0.35;
  let det = null, cls = null, ready = null;

  function init(base) {
    if (ready) return ready;
    ort.env.wasm.wasmPaths = base + 'vendor/';
    ort.env.wasm.numThreads = 1;
    ready = (async () => {
      const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
      det = await ort.InferenceSession.create(base + 'models/det.onnx', opt);
      cls = await ort.InferenceSession.create(base + 'models/cls.onnx', opt);
    })();
    return ready;
  }

  const sigmoid = x => 1 / (1 + Math.exp(-x));
  function softmax(arr, off, n) {
    let m = -Infinity; for (let i = 0; i < n; i++) m = Math.max(m, arr[off + i]);
    const e = []; let s = 0; for (let i = 0; i < n; i++) { e.push(Math.exp(arr[off + i] - m)); s += e[i]; }
    return e.map(v => v / s);
  }
  function toLab(r, g, b) {
    const f = c => { c /= 255; return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92; };
    const R = f(r), G = f(g), B = f(b);
    const X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047, Y = R * 0.2126 + G * 0.7152 + B * 0.0722, Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    const h = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
    return [116 * h(Y) - 16, 500 * (h(X) - h(Y)), 200 * (h(Y) - h(Z))];
  }
  const median = a => { const b = a.slice().sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };
  const argmax = a => a.reduce((bi, v, i, ar) => v > ar[bi] ? i : bi, 0);

  // src: canvas con la imagen a resolución completa
  async function detect(src) {
    const W = src.width, H = src.height, sc = DET_SIZE / Math.max(W, H);
    const w2 = Math.ceil(W * sc / 32) * 32, h2 = Math.ceil(H * sc / 32) * 32;
    const cv = document.createElement('canvas'); cv.width = w2; cv.height = h2;
    const cx = cv.getContext('2d', { willReadFrequently: true });
    cx.fillStyle = 'rgb(128,128,128)'; cx.fillRect(0, 0, w2, h2);
    cx.imageSmoothingQuality = 'high';
    cx.drawImage(src, 0, 0, Math.round(W * sc), Math.round(H * sc));
    const px = cx.getImageData(0, 0, w2, h2).data;
    const N = w2 * h2, data = new Float32Array(3 * N);
    for (let i = 0; i < N; i++) { data[i] = px[4 * i] / 255 - 0.5; data[N + i] = px[4 * i + 1] / 255 - 0.5; data[2 * N + i] = px[4 * i + 2] / 255 - 0.5; }
    const out = (await det.run({ x: new ort.Tensor('float32', data, [1, 3, h2, w2]) })).y;
    const [, , oh, ow] = out.dims, o = out.data, P = oh * ow;
    const hm = new Float32Array(P); for (let i = 0; i < P; i++) hm[i] = sigmoid(o[i]);
    const dets = [];
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      const v = hm[y * ow + x]; if (v < THR) continue;
      let isMax = true, sw = 0, sx = 0, sy = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= oh || xx >= ow) continue;
        const u = hm[yy * ow + xx]; if (u > v) isMax = false; sw += u; sx += u * xx; sy += u * yy;
      }
      if (!isMax) continue;
      let ux = o[P + y * ow + x], uy = o[2 * P + y * ow + x]; const n = Math.hypot(ux, uy) + 1e-6; ux /= n; uy /= n;
      const w = Math.exp(o[3 * P + y * ow + x]) * 4;
      dets.push({ cx: (sx / sw) * 4 / sc, cy: (sy / sw) * 4 / sc, ux, uy, w: w / sc, score: v });
    }
    // supresión de duplicados: dos centros dentro de la misma ficha
    dets.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of dets) if (!keep.some(k => {
      const dx = d.cx - k.cx, dy = d.cy - k.cy, w = Math.max(k.w, d.w);
      return Math.abs(dx * k.ux + dy * k.uy) < 0.8 * w && Math.abs(dx * k.uy - dy * k.ux) < 0.45 * w;   // ficha 1,4 veces más alta que ancha
    })) keep.push(d);
    return keep;
  }

  function cropInto(ctx, src, d, k) {
    const h = d.w * 1.4, sw = d.w * MARGIN, sh = h * MARGIN;
    const rx = -d.uy, ry = d.ux, dx = -d.ux, dy = -d.uy;
    const tlx = d.cx - rx * sw / 2 - dx * sh / 2, tly = d.cy - ry * sw / 2 - dy * sh / 2;
    // forward: img = tl + u*(r*sw/CW) + v*(dn*sh/CH)  -> invert
    const a = rx * sw / CW, b = ry * sw / CW, c = dx * sh / CH, e = dy * sh / CH;
    const det_ = a * e - b * c;
    const ia = e / det_, ib = -b / det_, ic = -c / det_, ie = a / det_;
    const itx = -(ia * tlx + ic * tly), ity = -(ib * tlx + ie * tly);
    ctx.save();
    ctx.beginPath(); ctx.rect(k * CW, 0, CW, CH); ctx.clip();
    ctx.setTransform(ia, ib, ic, ie, itx + k * CW, ity);
    ctx.drawImage(src, 0, 0);
    ctx.restore();
  }

  async function runCls(src, ds) {
    const cv = document.createElement('canvas'); cv.width = CW * ds.length; cv.height = CH;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingQuality = 'high';
    ds.forEach((d, k) => cropInto(ctx, src, d, k));
    const px = ctx.getImageData(0, 0, cv.width, CH).data;
    const n = ds.length, S = CW * CH, data = new Float32Array(n * 3 * S);
    for (let k = 0; k < n; k++) for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
      const p = 4 * (y * cv.width + k * CW + x), q = k * 3 * S + y * CW + x;
      data[q] = px[p] / 255 - 0.5; data[q + S] = px[p + 1] / 255 - 0.5; data[q + 2 * S] = px[p + 2] / 255 - 0.5;
    }
    const r = await cls.run({ x: new ort.Tensor('float32', data, [n, 3, CH, CW]) });
    // color medio (Lab) de la zona del hueco redondo: en una ficha real siempre es crema
    const base = ds.map((_, k) => {
      let R = 0, G = 0, B = 0, m = 0;
      for (let y = Math.floor(CH * 0.62); y < Math.floor(CH * 0.9); y++) for (let x = Math.floor(CW * 0.15); x < Math.floor(CW * 0.85); x++) {
        const p = 4 * (y * cv.width + k * CW + x); R += px[p]; G += px[p + 1]; B += px[p + 2]; m++;
      }
      return toLab(R / m, G / m, B / m);
    });
    return ds.map((_, k) => ({ num: softmax(r.num.data, k * 15, 15), col: softmax(r.col.data, k * 6, 6), flip: softmax(r.flip.data, k * 2, 2), lab: base[k] }));
  }

  async function classify(src, dets) {
    if (!dets.length) return [];
    const res = [];
    for (let i = 0; i < dets.length; i += 32) res.push(...await runCls(src, dets.slice(i, i + 32)));
    const flipped = dets.map((d, i) => i).filter(i => res[i].flip[1] > 0.5);
    if (flipped.length) {
      const r2 = await runCls(src, flipped.map(i => ({ ...dets[i], ux: -dets[i].ux, uy: -dets[i].uy })));
      const best = a => Math.max(...a.slice(0, 14));
      flipped.forEach((i, k) => {
        // solo se gira si la lectura girada es más segura (fichas casi simétricas como 11 confunden al detector de giro)
        if (best(r2[k].num) > best(res[i].num) + 0.05) { dets[i].ux *= -1; dets[i].uy *= -1; res[i] = r2[k]; }
      });
    }
    const out = [];
    const mL = median(res.map(r => r.lab[0])), mA = median(res.map(r => r.lab[1])), mB = median(res.map(r => r.lab[2]));
    dets.forEach((d, i) => {
      const k = argmax(res[i].num); if (k === 14) return;
      if (dets.length >= 4) {
        const [L, A, B] = res[i].lab;
        if (L - mL < -16 || Math.hypot(A - mA, B - mB) > 15) return;   // no es una ficha (piel, ropa, objetos)
      }
      const c = argmax(res[i].col), pn = res[i].num[k], pc = res[i].col[c];
      out.push({ ...d, num: k, color: c, pn, pc, pnum: res[i].num, pcol: res[i].col, unsure: pn < 0.7 || (k !== 0 && pc < 0.7) });
    });
    return out;
  }

  function groupSets(tiles) {
    const n = tiles.length, parent = [...Array(n).keys()];
    const find = a => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = tiles[i], b = tiles[j], wm = (a.w + b.w) / 2;
      const dx = b.cx - a.cx, dy = b.cy - a.cy, rx = -a.uy, ry = a.ux;
      const along = Math.abs(dx * rx + dy * ry), across = Math.abs(dx * a.ux + dy * a.uy);
      // paralelas u opuestas: una ficha leída del revés sigue siendo del mismo set
      const same = Math.abs(a.ux * b.ux + a.uy * b.uy) > 0.7;
      if (same && along < wm * 1.45 && across < wm * 0.6) parent[find(i)] = find(j);
    }
    const groups = new Map();
    tiles.forEach((t, i) => { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(t); });
    return [...groups.values()].map(g => { const rx = -g[0].uy, ry = g[0].ux; return g.sort((p, q) => (p.cx * rx + p.cy * ry) - (q.cx * rx + q.cy * ry)); });
  }

  // fracción de píxeles azules (plástico del atril) justo debajo de la ficha
  function blueBelow(src, t) {
    const h = t.w * 1.4, dx = -t.ux, dy = -t.uy, pts = [];
    for (let i = 0; i < 5; i++) for (let j = 0; j < 7; j++) {
      const a = 0.55 + 0.1 * i, b = -0.45 + 0.15 * j;
      pts.push([t.cx + dx * a * h - dy * b * t.w, t.cy + dy * a * h + dx * b * t.w]);
    }
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const x0 = Math.max(0, Math.floor(Math.min(...xs))), y0 = Math.max(0, Math.floor(Math.min(...ys)));
    const x1 = Math.min(src.width - 1, Math.ceil(Math.max(...xs))), y1 = Math.min(src.height - 1, Math.ceil(Math.max(...ys)));
    if (x1 <= x0 || y1 <= y0) return 0;
    const d = src.getContext('2d', { willReadFrequently: true }).getImageData(x0, y0, x1 - x0 + 1, y1 - y0 + 1), W = x1 - x0 + 1;
    let blue = 0, n = 0;
    for (const [x, y] of pts) {
      const xi = Math.round(x) - x0, yi = Math.round(y) - y0; if (xi < 0 || yi < 0 || xi >= W || yi > y1 - y0) continue;
      const k = 4 * (yi * W + xi), r = d.data[k] / 255, g = d.data[k + 1] / 255, bb = d.data[k + 2] / 255;
      const mx = Math.max(r, g, bb), mn = Math.min(r, g, bb), s = mx ? (mx - mn) / mx : 0;
      let hue = 0; if (mx !== mn) hue = mx === r ? 60 * (((g - bb) / (mx - mn)) % 6) : mx === g ? 60 * ((bb - r) / (mx - mn) + 2) : 60 * ((r - g) / (mx - mn) + 4);
      if (hue < 0) hue += 360;
      n++; if (hue >= 190 && hue <= 260 && s >= 0.35 && mx >= 0.2) blue++;
    }
    return n ? blue / n : 0;
  }

  function rackFilter(tiles, H, W, src) {
    // el atril queda en la parte de abajo y sus fichas están de pie sobre el plástico azul
    if (H) tiles = tiles.filter(t => t.cy > 0.5 * H);
    if (src) {
      const up = tiles.filter(t => t.uy < -0.7), seeds = up.filter(t => blueBelow(src, t) >= 0.15);
      let changed = true;
      while (changed && seeds.length) {   // vecinas de pie alineadas con fichas del atril también cuentan
        changed = false;
        for (const t of up) if (!seeds.includes(t) && seeds.some(s => Math.abs(t.cx - s.cx) < 1.8 * s.w && Math.abs(t.cy - s.cy) < 1.5 * s.w * 1.4 && t.w / s.w > 0.7 && t.w / s.w < 1.4)) { seeds.push(t); changed = true; }
      }
      const mw = Math.max(1, ...seeds.map(s => s.w));
      return seeds.sort((a, b) => Math.round(a.cy / mw) - Math.round(b.cy / mw) || a.cx - b.cx);
    }
    if (!tiles.length) return tiles;
    const up = tiles.filter(t => t.uy < -0.7 && t.pn >= 0.5), pool = up.length ? up : tiles.filter(t => t.uy < -0.7).length ? tiles.filter(t => t.uy < -0.7) : tiles;
    const ref = pool.reduce((a, b) => b.w > a.w ? b : a), h = ref.w * 1.4;
    const r = tiles.filter(t => t.w >= 0.62 * ref.w && t.uy < -0.7 && Math.abs(t.cy - ref.cy) < 1.5 * h);
    return r.sort((a, b) => Math.abs(a.cy - b.cy) > h * 0.6 ? a.cy - b.cy : a.cx - b.cx);
  }

  // Corrección por reglas (Vandevelde et al., 2024): para cada set se busca la lectura VÁLIDA
  // (escalera o grupo, con comodines) más probable según el modelo. Si no es mucho menos probable
  // que la lectura ficha a ficha (margen en log-probabilidad), se aplica y las fichas cambiadas
  // quedan marcadas como dudosas para que el usuario las confirme.
  function correctSet(g, C, maxJ, margin) {
    const k = g.length; if (k < 3 || !g[0].pnum) return null;
    const eps = 1e-4;
    const LN = g.map(t => { const s = t.pnum.slice(0, 14).reduce((a, b) => a + b, 0) || eps; return t.pnum.slice(0, 14).map(p => Math.log(p / s + eps)); });
    const LC = g.map(t => t.pcol.slice(0, C).map(p => Math.log(p + eps)));
    let indep = 0;
    for (let i = 0; i < k; i++) indep += Math.max(Math.max(...LN[i].slice(1)) + Math.max(...LC[i]), LN[i][0]);
    let best = -1e9, bestA = null;
    if (k <= C) for (let n = 1; n <= 13; n++) {
      let dp = new Map([['0,0', { s: 0, a: [] }]]);
      for (let i = 0; i < k; i++) {
        const nd = new Map();
        for (const [key, { s, a }] of dp) {
          const [mask, j] = key.split(',').map(Number);
          const put = (kk, val, as) => { const e = nd.get(kk); if (!e || e.s < val) nd.set(kk, { s: val, a: as }); };
          if (j < maxJ) put(mask + ',' + (j + 1), s + LN[i][0], a.concat([[0, 0]]));
          for (let c = 0; c < C; c++) if (!(mask >> c & 1)) put((mask | 1 << c) + ',' + j, s + LN[i][n] + LC[i][c], a.concat([[n, c]]));
        }
        dp = nd;
      }
      for (const [key, { s, a }] of dp) if (+key.split(',')[0] && s > best) { best = s; bestA = a; }
    }
    for (let c = 0; c < C; c++) for (const rev of [false, true]) for (let s0 = 1; s0 <= 14 - k; s0++) {
      const vals = g.map((_, i) => s0 + (rev ? k - 1 - i : i));
      const real = vals.map((v, i) => LN[i][v] + LC[i][c]);
      const delta = real.map((r, i) => [LN[i][0] - r, i]).sort((a, b) => b[0] - a[0]);
      const jk = new Set(delta.slice(0, maxJ).filter(d => d[0] > 0).map(d => d[1]));
      if (jk.size === k) jk.delete(delta[k - 1][1]);
      let tot = 0; for (let i = 0; i < k; i++) tot += jk.has(i) ? LN[i][0] : real[i];
      if (tot > best) { best = tot; bestA = vals.map((v, i) => jk.has(i) ? [0, 0] : [v, c]); }
    }
    if (!bestA || best < indep - margin) return null;
    return bestA;
  }
  function applyCorrections(sets, C, maxJ, margin = 10) {
    let changed = 0;
    for (const g of sets) {
      const a = correctSet(g, C, maxJ, margin); if (!a) continue;
      g.forEach((t, i) => {
        const [n, c] = a[i];
        if (t.num !== n || (n !== 0 && t.color !== c)) { changed++; t.corrected = true; t.unsure = true; }
        t.num = n; t.color = c;
      });
    }
    return changed;
  }

  async function analyze(src, mode) {
    await ready;
    const t0 = performance.now();
    const tiles = await classify(src, await detect(src));
    const ms = Math.round(performance.now() - t0);
    if (mode === 'rack') return { rack: rackFilter(tiles, src.height, src.width, src), all: tiles, ms };
    // fuera detecciones dudosas y aisladas (suelen ser falsos positivos fuera de la mesa)
    const rk = new Set(rackFilter(tiles, src.height, src.width, src));   // el atril no es mesa
    const sets = groupSets(tiles.filter(t => !rk.has(t))).filter(g => !(g.length === 1 && g[0].pn < 0.7));
    return { sets, all: sets.flat(), ms };
  }

  root.Vision = { init, analyze, detect, classify, groupSets, correctSet, applyCorrections };
})(this);
