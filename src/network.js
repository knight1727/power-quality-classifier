// A small one-dimensional neural network, written without a library.
// 640 samples -> 12 filters (16 wide, step 8) -> 24 filters (5 wide, step 2) -> highest and mean value of each -> 8 classes.
export const SHAPE = { n: 640, f1: 12, k1: 16, s1: 8, l1: 79, f2: 24, k2: 5, s2: 2, l2: 38, out: 8 }; const { f1, k1, s1, l1, f2, k2, s2, l2, out } = SHAPE;
export const SIZES = [f1 * k1, f1, f2 * f1 * k2, f2, out * 2 * f2, out], PARAMS = SIZES.reduce((a, b) => a + b, 0);
export const create = (r) => SIZES.map((n, i) => Float64Array.from({ length: n }, () => (i % 2 ? 0 : (r() * 2 - 1) * Math.sqrt([6 / k1, 0, 6 / (f1 * k2), 0, 3 / (2 * f2)][i]) * 0.7)));
export class Network {
  constructor(w) { this.w = w; this.a = new Float64Array(f1 * l1); this.b = new Float64Array(f2 * l2); this.p = new Float64Array(2 * f2); this.top = new Int32Array(f2); this.z = new Float64Array(out); this.q = new Float64Array(out); }
  forward(x) {
    const [w1, b1, w2, b2, w3, b3] = this.w, { a, b, p, top, z, q } = this; for (let f = 0; f < f1; f++) for (let t = 0; t < l1; t++) { let s = b1[f]; const o = t * s1, g = f * k1; for (let k = 0; k < k1; k++) s += w1[g + k] * x[o + k]; a[f * l1 + t] = s > 0 ? s : 0; }
    for (let f = 0; f < f2; f++) { let hi = -1, m = 0, at = 0; for (let t = 0; t < l2; t++) { let s = b2[f]; const o = t * s2; for (let c = 0; c < f1; c++) { const g = (f * f1 + c) * k2, h = c * l1 + o; for (let k = 0; k < k2; k++) s += w2[g + k] * a[h + k]; } const v = s > 0 ? s : 0; b[f * l2 + t] = v; m += v; if (v > hi) { hi = v; at = t; } } p[f] = hi; p[f2 + f] = m / l2; top[f] = at; }
    let hi = -Infinity; for (let c = 0; c < out; c++) { let s = b3[c]; for (let k = 0; k < 2 * f2; k++) s += w3[c * 2 * f2 + k] * p[k]; z[c] = s; if (s > hi) hi = s; } let sum = 0; for (let c = 0; c < out; c++) sum += q[c] = Math.exp(z[c] - hi); for (let c = 0; c < out; c++) q[c] /= sum; return q;
  }
  // Adds the gradient of the loss -log q[label] to g. Call forward first.
  backward(x, label, g) {
    const [, , w2, , w3] = this.w, [g1, h1, g2, h2, g3, h3] = g, { a, b, p, top, q } = this, dp = new Float64Array(2 * f2), da = new Float64Array(f1 * l1); for (let c = 0; c < out; c++) { const d = q[c] - (c === label ? 1 : 0); h3[c] += d; for (let k = 0; k < 2 * f2; k++) { g3[c * 2 * f2 + k] += d * p[k]; dp[k] += d * w3[c * 2 * f2 + k]; } }
    for (let f = 0; f < f2; f++) for (let t = 0; t < l2; t++) { if (b[f * l2 + t] <= 0) continue; const d = dp[f2 + f] / l2 + (t === top[f] ? dp[f] : 0), o = t * s2; h2[f] += d; for (let c = 0; c < f1; c++) { const u = (f * f1 + c) * k2, h = c * l1 + o; for (let k = 0; k < k2; k++) { g2[u + k] += d * a[h + k]; da[h + k] += d * w2[u + k]; } } }
    for (let f = 0; f < f1; f++) for (let t = 0; t < l1; t++) { if (a[f * l1 + t] <= 0) continue; const d = da[f * l1 + t], o = t * s1, u = f * k1; if (!d) continue; h1[f] += d; for (let k = 0; k < k1; k++) g1[u + k] += d * x[o + k]; } return -Math.log(Math.max(1e-300, q[label]));
  }
  guess(x) { const q = this.forward(x); let b = 0; for (let c = 1; c < out; c++) if (q[c] > q[b]) b = c; return b; }
}
export class Adam { constructor(w, rate) { this.w = w; this.rate = rate; this.t = 0; this.m = w.map((x) => new Float64Array(x.length)); this.v = w.map((x) => new Float64Array(x.length)); } step(g, n) { this.t++; const a = this.rate * Math.sqrt(1 - 0.999 ** this.t) / (1 - 0.9 ** this.t); this.w.forEach((w, i) => { const m = this.m[i], v = this.v[i], d = g[i]; for (let k = 0; k < w.length; k++) { const x = d[k] / n; m[k] = 0.9 * m[k] + 0.1 * x; v[k] = 0.999 * v[k] + 0.001 * x * x; w[k] -= a * m[k] / (Math.sqrt(v[k]) + 1e-8); d[k] = 0; } }); } }
// 8-bit weights: every filter has its own scale; the few offsets stay 32-bit.
export function shrink(w) { const rows = [f1, 0, f2, 0, out]; return w.map((x, i) => { if (i % 2) return { v: Array.from(x, (v) => Math.fround(v)) }; const n = x.length / rows[i], s = [], b = new Int8Array(x.length); for (let r = 0; r < rows[i]; r++) { let m = 0; for (let k = 0; k < n; k++) m = Math.max(m, Math.abs(x[r * n + k])); s.push(Math.fround(m / 127 || 1)); for (let k = 0; k < n; k++) b[r * n + k] = Math.round(x[r * n + k] / s[r]); } return { s, b: Array.from(b) }; }); }
export const expand = (m) => m.map((l) => (l.v ? Float64Array.from(l.v) : Float64Array.from(l.b, (v, k) => v * l.s[Math.floor(k / (l.b.length / l.s.length))])));
export const bytes = (m) => m.reduce((a, l) => a + (l.v ? l.v.length * 4 : l.b.length + l.s.length * 4), 0);
