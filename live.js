// Escaneo continuo: acumula fichas de muchos fotogramas en un "mapa" (coordenadas del primer fotograma).
// Cada fotograma se alinea con el mapa usando las fichas ya conocidas (RANSAC de similitud:
// escala + giro + desplazamiento) y cada ficha va sumando votos hasta quedar fijada.
(function (root) {
  const FIX_SCORE = 1.8, FIX_RATIO = 0.7; let MIN_W = 24, DEDUPE = 0.6;   // px de ficha en el fotograma para poder leerla bien

  const keyOf = d => d.num === 0 ? 'J' : d.num + '-' + d.color;
  const median = a => { const b = a.slice().sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };

  // similitud como número complejo: q = a*p + t
  const cmul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const cdiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1] + 1e-9; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
  const apply = (T, x, y) => {
    if (T.H) { const H = T.H, w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; }
    const r = cmul(T.a, [x, y]); return [r[0] + T.t[0], r[1] + T.t[1]];
  };
  // dirección y escala local (con homografía dependen del punto)
  const rotateAt = (T, x, y, ux, uy) => { const p = apply(T, x, y), q = apply(T, x + ux * 10, y + uy * 10), n = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1; return [(q[0] - p[0]) / n, (q[1] - p[1]) / n]; };
  const scaleAt = (T, x, y) => { const p = apply(T, x, y), q = apply(T, x + 10, y), r = apply(T, x, y + 10); return (Math.hypot(q[0] - p[0], q[1] - p[1]) + Math.hypot(r[0] - p[0], r[1] - p[1])) / 20; };
  const rotate = (T, ux, uy) => { const s = Math.hypot(T.a[0], T.a[1]) + 1e-9; const r = cmul([T.a[0] / s, T.a[1] / s], [ux, uy]); return r; };

  // Homografía (plano de la mesa visto desde otro punto): DLT normalizado por mínimos cuadrados
  function fitH(pairs) {
    const norm = pts => { let mx = 0, my = 0; for (const p of pts) { mx += p[0]; my += p[1]; } mx /= pts.length; my /= pts.length;
      let d = 0; for (const p of pts) d += Math.hypot(p[0] - mx, p[1] - my); const s = Math.SQRT2 / (d / pts.length || 1); return [s, mx, my]; };
    const [sp, px, py] = norm(pairs.map(p => p[0])), [sq, qx, qy] = norm(pairs.map(p => p[1]));
    const A = Array.from({ length: 8 }, () => Array(9).fill(0));
    for (const [p, q] of pairs) {
      const x = (p[0] - px) * sp, y = (p[1] - py) * sp, u = (q[0] - qx) * sq, v = (q[1] - qy) * sq;
      const rows = [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]];
      for (const r of rows) for (let i = 0; i < 8; i++) { for (let j = 0; j < 8; j++) A[i][j] += r[i] * r[j]; A[i][8] += r[i] * r[8]; }
    }
    for (let c = 0; c < 8; c++) {   // Gauss con pivote
      let piv = c; for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
      if (Math.abs(A[piv][c]) < 1e-12) return null; [A[c], A[piv]] = [A[piv], A[c]];
      for (let r = 0; r < 8; r++) if (r !== c) { const f = A[r][c] / A[c][c]; for (let k = c; k < 9; k++) A[r][k] -= f * A[c][k]; }
    }
    const h = A.map((r, i) => r[8] / r[i]).concat([1]);
    // deshacer normalización: H = Tq^-1 * Hn * Tp
    const Tp = [sp, 0, -sp * px, 0, sp, -sp * py, 0, 0, 1], Tqi = [1 / sq, 0, qx, 0, 1 / sq, qy, 0, 0, 1];
    const mul = (a, b) => { const o = Array(9).fill(0); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += a[3 * i + k] * b[3 * k + j]; return o; };
    const H = mul(Tqi, mul(h, Tp)); return { H: H.map(x => x / H[8]) };
  }

  function fit(pairs) {
    let px = 0, py = 0, qx = 0, qy = 0;
    for (const [p, q] of pairs) { px += p[0]; py += p[1]; qx += q[0]; qy += q[1]; }
    const n = pairs.length; px /= n; py /= n; qx /= n; qy /= n;
    let num = [0, 0], den = 0;
    for (const [p, q] of pairs) {
      const dp = [p[0] - px, p[1] - py], dq = [q[0] - qx, q[1] - qy];
      num = [num[0] + dq[0] * dp[0] + dq[1] * dp[1], num[1] + dq[1] * dp[0] - dq[0] * dp[1]];
      den += dp[0] * dp[0] + dp[1] * dp[1];
    }
    const a = [num[0] / (den + 1e-9), num[1] / (den + 1e-9)];
    const ap = cmul(a, [px, py]);
    return { a, t: [qx - ap[0], qy - ap[1]] };
  }

  class World {
    constructor(kind) { this.kind = kind; this.tiles = []; this.frames = 0; this.lost = 0; }
    reset() { this.tiles = []; this.frames = 0; this.lost = 0; }

    status(t) {
      let best = null, bs = 0, tot = 0;
      for (const [k, v] of t.votes) { tot += v; if (v > bs) { bs = v; best = k; } }
      return { key: best, score: bs, fixed: bs >= FIX_SCORE && bs / (tot + 1e-9) >= FIX_RATIO, total: tot };
    }

    vote(t, d) {
      const k = keyOf(d), s = d.num === 0 ? d.pn : d.pn * d.pc;
      t.votes.set(k, (t.votes.get(k) || 0) + s);
      t.seen++;
      // media de probabilidades (para la corrección por reglas al final)
      if (d.pnum) {
        if (!t.sn) { t.sn = d.pnum.map(() => 0); t.sc = d.pcol.map(() => 0); t.np = 0; }
        d.pnum.forEach((p, i) => t.sn[i] += p); d.pcol.forEach((p, i) => t.sc[i] += p); t.np++;
      }
    }

    newTile(d, x, y, ux, uy, w) {
      const t = { x, y, ux, uy, w, votes: new Map(), seen: 0, small: false, id: Math.random().toString(36).slice(2, 8) };
      if (d.w >= MIN_W) this.vote(t, d); else t.small = true;
      this.tiles.push(t); return t;
    }

    // Alinea el fotograma con el mapa SIN depender de que los números estén bien leídos:
    // cada hipótesis empareja una detección con una ficha del mapa (tamaño y giro dan escala y rotación)
    // y se cuentan cuántas detecciones caen encima de fichas del mapa con la misma orientación.
    // Coincidir también en número suma un poco. Devuelve T (fotograma -> mapa) o null.
    register(dets) {
      const D = dets.slice().sort((p, q) => q.pn - p.pn).slice(0, 30);
      const M = this.tiles.slice().sort((p, q) => q.seen - p.seen).slice(0, 60);
      if (D.length < 2 || M.length < 2) return null;
      const keys = M.map(t => this.status(t).key);
      const score = T => {
        let n = 0, bonus = 0; const pairs = [], used = new Set();
        for (const d of D) {
          const [x, y] = apply(T, d.cx, d.cy), u = rotate(T, d.ux, d.uy);
          let bj = -1, bd = Infinity;
          for (let j = 0; j < M.length; j++) {
            if (used.has(j)) continue;
            const t = M[j], dd = Math.hypot(t.x - x, t.y - y);
            if (dd < 0.4 * t.w && dd < bd && (t.ux * u[0] + t.uy * u[1]) > 0.8) { bd = dd; bj = j; }
          }
          if (bj >= 0) { used.add(bj); n++; if (keys[bj] === keyOf(d)) bonus += 0.5; pairs.push([[d.cx, d.cy], [M[bj].x, M[bj].y]]); }
        }
        return { s: n + bonus, n, pairs };
      };
      let best = null;
      for (const d of D) for (const t of M) {
        const s = t.w / d.w; if (s < 0.5 || s > 2.2) continue;
        const ang = Math.atan2(t.uy, t.ux) - Math.atan2(d.uy, d.ux);
        const a = [s * Math.cos(ang), s * Math.sin(ang)], ap = cmul(a, [d.cx, d.cy]);
        const T = { a, t: [t.x - ap[0], t.y - ap[1]] };
        const r = score(T);
        if (!best || r.s > best.s) best = { ...r, T };
      }
      if (!best || best.n < 2) return null;
      // refinar con todas las parejas y volver a contar
      let T = best.n >= 2 ? fit(best.pairs) : best.T, r = score(T);
      if (r.n >= 2) { T = fit(r.pairs); r = score(T); }
      const visible = Math.min(D.length, M.length);
      if (r.n < Math.max(2, Math.round(0.35 * visible))) return null;
      const sc = Math.hypot(T.a[0], T.a[1]); if (sc < 0.3 || sc > 3.5) return null;
      if (r.pairs.length >= 8) {   // con suficientes parejas, homografía (corrige la perspectiva)
        const Hm = fitH(r.pairs);
        if (Hm) {
          const err = T2 => r.pairs.reduce((a, [p, q]) => { const m = apply(T2, p[0], p[1]); return a + Math.hypot(m[0] - q[0], m[1] - q[1]); }, 0);
          if (err(Hm) < err(T)) return Hm;
        }
      }
      return T;
    }

    // Añade un fotograma. dets en coordenadas del fotograma.
    addFrame(dets) {
      if (!dets.length) return { ok: false, reason: 'vacio' };
      let T;
      if (!this.tiles.length) T = { a: [1, 0], t: [0, 0] };
      else {
        T = this.register(dets);
        if (!T) {
          this.lost++;
          const anyFixed = this.tiles.some(t => this.status(t).fixed);
          if (this.lost >= 3 && !anyFixed) { this.reset(); T = { a: [1, 0], t: [0, 0] }; }   // nada que perder: reanclar
          else return { ok: false, reason: 'perdido' };
        }
      }
      this.lost = 0; this.frames++;
      const out = [];
      const taken = new Set();
      // asociar por cercanía (primero las detecciones más seguras)
      const order = dets.map((d, i) => i).sort((i, j) => dets[j].pn - dets[i].pn);
      for (const i of order) {
        const d = dets[i];
        const [x, y] = apply(T, d.cx, d.cy), u = rotateAt(T, d.cx, d.cy, d.ux, d.uy), w = d.w * scaleAt(T, d.cx, d.cy);
        let best = null, bd = Infinity, near = Infinity, flipped = false;
        for (const t of this.tiles) {
          const dd = Math.hypot(t.x - x, t.y - y);
          if (dd >= 0.65 * Math.max(t.w, w)) continue;
          near = Math.min(near, dd);
          if (taken.has(t)) continue;
          if ((t.ux * u[0] + t.uy * u[1]) <= 0.5) { flipped = true; continue; }
          if (dd < bd) { bd = dd; best = t; }
        }
        let t;
        if (best) {
          t = best;
          if (d.w < MIN_W) { taken.add(t); out[i] = t; continue; }   // demasiado lejos para leerla: solo se marca
          this.vote(t, d); t.small = false;
          // posición media (absorbe la deriva de perspectiva)
          const k = Math.min(0.5, 1 / t.seen);
          t.x += (x - t.x) * k; t.y += (y - t.y) * k; t.w += (w - t.w) * k;
          const nx = t.ux + (u[0] - t.ux) * k, ny = t.uy + (u[1] - t.uy) * k, nn = Math.hypot(nx, ny) + 1e-9; t.ux = nx / nn; t.uy = ny / nn;
        } else if (near < Infinity || flipped) {
          continue;   // encima de una ficha ya conocida (lectura doble o girada): se ignora
        } else t = this.newTile(d, x, y, u[0], u[1], w);
        taken.add(t);
        out[i] = t;
      }
      return { ok: true, T, matched: out };
    }

    // Dos fichas reales no pueden solaparse: las que están a menos de 0,8 anchos son la misma
    dedupe() {
      const T = this.tiles.slice().sort((a, b) => b.seen - a.seen), keep = [];
      for (const t of T) {
        const k = keep.find(o => Math.hypot(o.x - t.x, o.y - t.y) < DEDUPE * Math.max(o.w, t.w));
        if (!k) { keep.push(t); continue; }
        for (const [key, v] of t.votes) k.votes.set(key, (k.votes.get(key) || 0) + v);
        if (t.sn) { if (!k.sn) { k.sn = t.sn.slice(); k.sc = t.sc.slice(); k.np = t.np; } else { t.sn.forEach((p, i) => k.sn[i] += p); t.sc.forEach((p, i) => k.sc[i] += p); k.np += t.np; } }
        k.seen += t.seen; k.small = k.small && t.small;
      }
      this.tiles = keep;
    }

    // Fichas finales (descarta las vistas pocas veces y con poca confianza)
    result() {
      this.dedupe();
      return this.tiles.map(t => ({ t, s: this.status(t) }))
        .filter(o => o.s.key && o.s.total >= 0.6 && (o.t.seen >= 2 || o.s.score >= 0.9))
        .map(({ t, s }) => {
          const [n, c] = s.key === 'J' ? [0, 0] : s.key.split('-').map(Number);
          return { cx: t.x, cy: t.y, ux: t.ux, uy: t.uy, w: t.w, num: n, color: c, pn: s.score / (s.total + 1e-9), unsure: !s.fixed,
            pnum: t.sn ? t.sn.map(p => p / t.np) : null, pcol: t.sc ? t.sc.map(p => p / t.np) : null };
        });
    }

    counts() {
      let fixed = 0, pending = 0;
      for (const t of this.tiles) { const s = this.status(t); if (t.small && !t.seen) { pending++; continue; } if (s.total < 0.6 || (t.seen < 2 && s.score < 0.9)) continue; if (s.fixed) fixed++; else pending++; }
      return { fixed, pending };
    }
  }

  const api = { World, keyOf, setMinW: w => { MIN_W = w; }, setDedupe: d => { DEDUPE = d; } };
  if (typeof module !== 'undefined') module.exports = api; else root.LiveScan = api;
})(this);
