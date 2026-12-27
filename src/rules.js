// The usual method for comparison: fixed limits for half-cycle RMS values, harmonics and sudden changes.
export function byRules(x) {
  const rms = []; for (let i = 0; i + 32 <= x.length; i += 16) { let s = 0; for (let k = 0; k < 32; k++) s += x[i + k] ** 2; rms.push(Math.sqrt(s / 16)); } const lo = Math.min(...rms), hi = Math.max(...rms);
  const d = [0, 0]; for (let i = 2; i < x.length; i++) d.push(Math.abs(x[i] - 2 * x[i - 1] + x[i - 2])); const sorted = [...d].sort((a, b) => a - b), limit = Math.max(0.14, 7.4 * sorted[320]), cycles = new Set(), many = d.filter((v, i) => { if (v > limit) cycles.add(i >> 6); return v > limit; }).length; // the limit follows the noise
  const part = (h) => { let a = 0, b = 0; for (let i = 0; i < 640; i++) { a += x[i] * Math.cos(2 * Math.PI * h * i / 64); b += x[i] * Math.sin(2 * Math.PI * h * i / 64); } return Math.hypot(a, b) / 320; }, thd = Math.hypot(part(3), part(5), part(7)) / part(1);
  if (lo < 0.12) return 3; if (cycles.size >= 7) return 7; if (lo < 0.96 && hi > 1.04 && many < 4) return 6; if (lo < 0.9) return 1; if (many >= 8) return 5; if (hi > 1.09) return 2; if (thd > 0.045) return 4; if (many >= 3) return 5; return 0;
}
