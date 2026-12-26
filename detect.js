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

// يتعلم ضوضاء الفيديو: يفصل (Otsu) بين الفريمات الساكنة والمتحركة
export function autoThreshold(frames, w, h) {
  const SAFE = 1.44;
  const v = [];
  for (let i = 1; i < frames.length; i++) v.push(Math.log(difference(frames[i].gray, frames[i - 1].gray, w, h) + 0.05));
  if (v.length < 10) return SAFE;
  v.sort((a, b) => a - b);
  const total = v.reduce((s, x) => s + x, 0);
  let sum = 0, best = 0, split = 0, low = 0, high = 0;
  for (let i = 1; i < v.length; i++) {
    sum += v[i - 1];
    const a = sum / i, b = (total - sum) / (v.length - i);
    const score = i * (v.length - i) * (a - b) ** 2;
    if (score > best) { best = score; split = i; low = Math.exp(a) - 0.05; high = Math.exp(b) - 0.05; }
  }
  // لا يُعتمد الفصل إلا إذا كانت هناك مجموعة ساكنة واضحة
  if (!split || low > 1.5 || high < Math.max(2, low * 3)) return SAFE;
  const t = Math.sqrt((Math.max(0, low) + 0.3) * high);
  return Math.min(4, Math.max(0.6, t));
}

// levels: شدة الصوت (RMS) لكل نافذة طولها step ثانية ← دالة: هل المدة صامتة؟
export function silenceDetector(levels, step, origin = 0) {
  const sorted = [...levels].sort((a, b) => a - b);
  const loud = sorted[Math.floor(sorted.length * 0.95)] || 0;
  const limit = Math.max(0.004, loud * 0.08);
  return (from, to) => {
    for (let i = Math.floor((from - origin) / step); i <= Math.floor((to - origin - 1e-6) / step); i++)
      if ((levels[i] || 0) > limit) return false;
    return true;
  };
}

function longRuns(flags, frames, min, drop, reason) {
  let start = 0;
  for (let i = 0; i <= frames.length; i++) {
    if (i < frames.length && flags[i]) continue;
    const run = frames.slice(start, i);
    if (run.reduce((s, f) => s + f.d, 0) >= min - 1e-6)
      for (let k = start; k < i; k++) drop[k] ||= reason;
    start = i + 1;
  }
}

// frames: [{ t, d, gray }] ← لكل فريم: null يبقى، أو سبب الحذف
// mode: freeze | safe (تجمد صامت فقط) | jump (تجمد أو صمت)
export function analyze(frames, w, h, { threshold, minFreeze, black, mode = 'freeze', silent = null }) {
  const drop = new Array(frames.length).fill(null);
  const still = new Array(frames.length).fill(false);
  let ref = 0;
  for (let i = 1; i < frames.length; i++) {
    // المقارنة مع آخر فريم متحرك، فلا تُحذف الحركة البطيئة المتراكمة
    if (difference(frames[i].gray, frames[ref].gray, w, h) <= threshold) still[i] = true;
    else ref = i;
    if (still[i] && mode === 'safe' && silent && !silent(frames[i].t, frames[i].t + frames[i].d)) still[i] = false;
  }
  longRuns(still, frames, minFreeze, drop, 'freeze');
  if (black) frames.forEach((f, i) => { if (isBlack(f.gray)) drop[i] = 'black'; });
  if (mode === 'jump' && silent) {
    // هامش 0.1 ثانية حتى لا تُقص بدايات ونهايات الكلمات
    const quiet = frames.map((f) => silent(f.t - 0.1, f.t + f.d + 0.1));
    longRuns(quiet, frames, 0.4, drop, 'silence');
  }
  return drop;
}

// القطوعات المتصلة [{ from, to, start, end, reason }]
export function segments(frames, drop) {
  const list = [];
  drop.forEach((reason, i) => {
    if (!reason) return;
    const last = list[list.length - 1];
    if (last && last.to === i - 1) { last.to = i; last.end = frames[i].t + frames[i].d; }
    else list.push({ from: i, to: i, start: frames[i].t, end: frames[i].t + frames[i].d, reason });
  });
  return list;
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
