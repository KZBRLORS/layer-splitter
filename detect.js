// منطق كشف الفريمات المتجمدة والسوداء (بدون أي اعتماد على المتصفح)

// أكبر متوسط اختلاف داخل مربع 8×8: حتى لا تضيع حركة صغيرة وسط صورة ثابتة
export function difference(a, b, w, h, block = 8) {
  let max = 0;
  for (let y = 0; y < h; y += block)
    for (let x = 0; x < w; x += block) {
      let sum = 0, n = 0;
      for (let j = y; j < Math.min(h, y + block); j++)
        for (let i = x; i < Math.min(w, x + block); i++, n++) sum += Math.abs(a[j * w + i] - b[j * w + i]);
      if (sum / n > max) max = sum / n;
    }
  return max;
}

export function isBlack(g) {
  let bright = 0;
  for (let i = 0; i < g.length; i++) if (g[i] > 24) bright++;
  return bright / g.length < 0.005;
}

// frames: [{ t, d, gray }] ← يعيد مصفوفة: هل يُحذف كل فريم؟
export function analyze(frames, w, h, { threshold, minFreeze, black }) {
  const drop = new Array(frames.length).fill(false);
  let ref = 0;
  let run = []; // فريمات لا تختلف عن المرجع
  const flush = () => {
    const length = run.reduce((s, i) => s + frames[i].d, 0);
    if (run.length && length >= minFreeze - 1e-6) for (const i of run) drop[i] = true;
    run = [];
  };
  for (let i = 1; i < frames.length; i++) {
    // المقارنة مع آخر فريم متحرك، فلا تُحذف الحركة البطيئة المتراكمة
    if (difference(frames[i].gray, frames[ref].gray, w, h) <= threshold) run.push(i);
    else { flush(); ref = i; }
  }
  flush();
  if (black) frames.forEach((f, i) => { if (isBlack(f.gray)) drop[i] = true; });
  return drop;
}

// المقاطع الباقية [{ start, end, out }] حيث out = مكانها في الفيديو الجديد
export function keptRanges(frames, drop) {
  const ranges = [];
  let out = 0;
  frames.forEach((f, i) => {
    if (drop[i]) return;
    const last = ranges[ranges.length - 1];
    if (last && Math.abs(last.end - f.t) < 1e-3) last.end = f.t + f.d;
    else ranges.push({ start: f.t, end: f.t + f.d });
  });
  for (const r of ranges) { r.out = out; out += r.end - r.start; }
  return ranges;
}
