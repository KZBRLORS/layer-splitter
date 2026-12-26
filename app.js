const CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@';
const MODELS = {
  base: { name: 'SAM 2.1 Base+', lib: CDN + '3.8.1', cls: 'Sam2Model', id: 'onnx-community/sam2.1-hiera-base-plus-ONNX', next: 'small' },
  small: { name: 'SAM 2.1 Small', lib: CDN + '3.8.1', cls: 'Sam2Model', id: 'onnx-community/sam2.1-hiera-small-ONNX', next: 'sam2' },
  sam2: { next: 'slim', name: 'SAM 2.1 Tiny', lib: CDN + '3.8.1', cls: 'Sam2Model', id: 'onnx-community/sam2.1-hiera-tiny-ONNX' },
  slim: { name: 'SlimSAM', lib: CDN + '3.7.5', cls: 'SamModel', id: 'Xenova/slimsam-77-uniform' },
};
const JSZIP = 'https://cdn.jsdelivr.net/npm/jszip@3.10.1/+esm';
const MAX_SIDE = 1536; // حجم العمل؛ التصدير يبقى بالدقة الأصلية
const ENC_SIDE = 1024; // حجم ما يراه النموذج في كل مرة

const $ = (id) => document.getElementById(id);
const view = $('view');
const ctx = view.getContext('2d');
const status = (t) => { $('status').textContent = t; };

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

let original, work;            // الصورة الأصلية ونسخة العمل
let aiMask, addMask, subMask;  // أقنعة التحديد الحالي (بقناة الشفافية)
let used;                      // ما تم حفظه في قطع سابقة
let points = [];
let parts = [];
let mode = 'plus';
let session = 0;               // يتغير مع كل صورة جديدة
let request = 0;               // يلغي نتائج الذكاء الاصطناعي القديمة
let ai = null;                 // { model, processor, Tensor, RawImage }
let encoded = null;            // الصورة كاملة كما حللها النموذج
let busy = false;              // الفصل التلقائي يعمل
let stopped = false;

const loaded = {};
let preparing = 0; // يلغي تحضيراً قديماً عند تغيير الصورة أو النموذج

function loadModel(key) {
  loaded[key] ??= (async () => {
    const m = MODELS[key];
    const t = await import(m.lib);
    const [model, processor] = await Promise.all([
      t[m.cls].from_pretrained(m.id),
      t.AutoProcessor.from_pretrained(m.id),
    ]);
    return { model, processor, Tensor: t.Tensor, RawImage: t.RawImage };
  })().catch((e) => { delete loaded[key]; throw e; });
  return loaded[key];
}

// يحلل الصورة بالنموذج المختار، ويرجع إلى SlimSAM إذا فشل
async function prepare(key) {
  const mine = ++preparing;
  const img = session;
  const stale = () => mine !== preparing || img !== session;
  encoded = null; request++;
  $('auto').disabled = true;
  try {
    status(`⏳ تحميل ${MODELS[key].name} (أول مرة فقط قد يطول)...`);
    const next = await loadModel(key);
    if (stale()) return;
    status('⏳ تحليل الصورة...');
    const full = await encodeRegion(next, 0, 0, work.width, work.height);
    if (stale()) return;
    ai = next;
    encoded = full;
    await decode([{ x: work.width / 2, y: work.height / 2, label: 1 }]); // تجربة
    if (stale()) return;
    $('auto').disabled = false;
    status(`✅ جاهز (${MODELS[key].name}). المس قطعة أو اضغط فصّخ تلقائياً.`);
    if (points.length) runAI();
  } catch (err) {
    console.error(err);
    if (stale()) return;
    encoded = null;
    const fallback = MODELS[key].next;
    if (fallback) {
      $('model').value = fallback;
      return prepare(fallback);
    }
    status('⚠️ الذكاء الاصطناعي لم يعمل. استخدم الفرشاة 🖌️، أو أعد تحميل الصفحة.');
  }
}

$('model').addEventListener('change', () => { if (work && !busy) prepare($('model').value); });

$('file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const mine = ++session;
  request++;
  let bmp;
  try { bmp = await createImageBitmap(file); }
  catch { status('تعذر فتح الصورة. جرّب PNG أو JPG.'); return; }
  if (mine !== session) return;

  original = canvas(bmp.width, bmp.height);
  original.getContext('2d').drawImage(bmp, 0, 0);
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  work = canvas(Math.round(bmp.width * s), Math.round(bmp.height * s));
  work.getContext('2d').drawImage(bmp, 0, 0, work.width, work.height);

  view.width = work.width; view.height = work.height;
  view.style.display = 'block';
  used = canvas(work.width, work.height);
  parts = []; encoded = null; busy = false;
  $('auto').disabled = true; $('stop').hidden = true;
  renderParts();
  resetSelection();

  $('model').disabled = false;
  await prepare($('model').value);
});

function resetSelection() {
  request++;
  points = [];
  aiMask = canvas(work.width, work.height);
  addMask = canvas(work.width, work.height);
  subMask = canvas(work.width, work.height);
  draw();
}

// القناع النهائي = (الذكاء ∪ الفرشاة) − الممحاة − القطع المحفوظة
function selection() {
  const c = canvas(work.width, work.height);
  const x = c.getContext('2d');
  x.drawImage(aiMask, 0, 0);
  x.drawImage(addMask, 0, 0);
  x.globalCompositeOperation = 'destination-out';
  x.drawImage(subMask, 0, 0);
  x.drawImage(used, 0, 0);
  return c;
}

function isEmpty(c) {
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 10) return false;
  return true;
}

function tint(mask, color) {
  const c = canvas(mask.width, mask.height);
  const x = c.getContext('2d');
  x.drawImage(mask, 0, 0);
  x.globalCompositeOperation = 'source-in';
  x.fillStyle = color;
  x.fillRect(0, 0, c.width, c.height);
  return c;
}

function draw() {
  ctx.clearRect(0, 0, view.width, view.height);
  ctx.drawImage(work, 0, 0);
  ctx.globalAlpha = 0.7;
  ctx.drawImage(tint(used, '#000'), 0, 0);
  ctx.globalAlpha = 0.55;
  const sel = selection();
  ctx.drawImage(tint(sel, '#2f7bff'), 0, 0);
  ctx.globalAlpha = 1;
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, Math.max(5, view.width / 130), 0, Math.PI * 2);
    ctx.fillStyle = p.label ? '#2ecc71' : '#e74c3c';
    ctx.fill();
  }
  const empty = isEmpty(sel);
  $('save').disabled = busy || empty;
  $('clear').disabled = busy || (empty && !points.length);
}

async function runAI() {
  if (busy || !encoded || !points.some((p) => p.label)) {
    aiMask = canvas(work.width, work.height);
    draw();
    return;
  }
  const mine = ++request;
  try {
    status('⏳ ...');
    const { data, scores } = await decode(points);
    if (mine !== request) return;
    let best = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    const { sw, sh } = encoded;
    const img = new ImageData(sw, sh);
    for (let i = 0; i < sw * sh; i++) if (data[best * sw * sh + i]) img.data[i * 4 + 3] = 255;
    const small = canvas(sw, sh);
    small.getContext('2d').putImageData(img, 0, 0);
    aiMask = canvas(work.width, work.height);
    aiMask.getContext('2d').drawImage(small, 0, 0, work.width, work.height);
    draw();
    status('✅ عدّل التحديد أو احفظ القطعة.');
  } catch (err) {
    console.error(err);
    status('⚠️ تعذر التحديد. استخدم الفرشاة 🖌️.');
  }
}

// يحلل جزءاً من الصورة بعد تصغيره إلى ENC_SIDE
async function encodeRegion(model, x, y, w, h) {
  const s = Math.min(1, ENC_SIDE / Math.max(w, h));
  const c = canvas(Math.round(w * s), Math.round(h * s));
  c.getContext('2d').drawImage(work, x, y, w, h, 0, 0, c.width, c.height);
  const inputs = await model.processor(model.RawImage.fromCanvas(c).rgb());
  const embeddings = await model.model.get_image_embeddings(inputs);
  return { x, y, w, h, sw: c.width, sh: c.height, inputs, embeddings };
}

// يعيد 3 أقنعة (بحجم sw×sh للجزء) ودرجاتها لمجموعة نقاط
async function decode(pts, region = encoded) {
  const { inputs, embeddings } = region;
  const [rh, rw] = inputs.reshaped_input_sizes?.[0] ?? [1024, 1024];
  const coords = pts.flatMap((p) => [(p.x - region.x) / region.w * rw, (p.y - region.y) / region.h * rh]);
  const out = await ai.model({
    ...embeddings,
    input_points: new ai.Tensor('float32', Float32Array.from(coords), [1, 1, pts.length, 2]),
    input_labels: new ai.Tensor('int64', BigInt64Array.from(pts.map((p) => BigInt(p.label))), [1, 1, pts.length]),
  });
  const masks = await ai.processor.post_process_masks(
    out.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes);
  return { data: masks[0].data, scores: out.iou_scores.data };
}

// الصورة كاملة، ثم أجزاء متداخلة مكبّرة لالتقاط التفاصيل الصغيرة
function tiles(n) {
  const list = [{ x: 0, y: 0, w: work.width, h: work.height }];
  if (n < 2) return list;
  const w = Math.ceil(work.width / (n - (n - 1) * 0.2));
  const h = Math.ceil(work.height / (n - (n - 1) * 0.2));
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++)
      list.push({
        x: Math.round(i * (work.width - w) / (n - 1)),
        y: Math.round(j * (work.height - h) / (n - 1)), w, h,
      });
  return list;
}

// يختار أصغر قناع موثوق، ويتجاهل القطع المبتورة عند حدود الجزء
function smallestMask(data, scores, r, minArea) {
  const { sw, sh } = r, n = sw * sh;
  const scale = (sw / r.w) * (sh / r.h);
  let best = null;
  for (let m = 0; m < scores.length; m++) {
    if (scores[m] < 0.8) continue;
    const at = m * n;
    let area = 0;
    for (let i = 0; i < n; i++) if (data[at + i]) area++;
    if (area < minArea * scale || area > n * 0.6 || (best && area >= best.area)) continue;
    let cutOff = 0;
    for (let y = 0; y < sh; y++) {
      if (r.x > 0 && data[at + y * sw]) cutOff++;
      if (r.x + r.w < work.width && data[at + y * sw + sw - 1]) cutOff++;
    }
    for (let x = 0; x < sw; x++) {
      if (r.y > 0 && data[at + x]) cutOff++;
      if (r.y + r.h < work.height && data[at + (sh - 1) * sw + x]) cutOff++;
    }
    if (cutOff > 2) continue;
    best = { at, area, score: scores[m] };
  }
  return best;
}

// يحول قناع الجزء إلى بكسلات نسخة العمل
function toWork(data, at, r, free) {
  const idx = [];
  for (let y = 0; y < r.h; y++) {
    const row = at + Math.min(r.sh - 1, Math.floor((y + 0.5) * r.sh / r.h)) * r.sw;
    for (let x = 0; x < r.w; x++) {
      if (!data[row + Math.min(r.sw - 1, Math.floor((x + 0.5) * r.sw / r.w))]) continue;
      const i = (r.y + y) * work.width + r.x + x;
      if (free(i)) idx.push(i);
    }
  }
  return idx;
}

// قطعة صغيرة مقصوصة على حدودها: { x, y, w, h, bits, area }
function piece(indices) {
  const W = work.width;
  let x0 = W, y0 = work.height, x1 = 0, y1 = 0;
  for (const i of indices) {
    const x = i % W, y = (i - x) / W;
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  const bits = new Uint8Array(w * h);
  for (const i of indices) bits[(Math.floor(i / W) - y0) * w + (i % W) - x0] = 1;
  return { x: x0, y: y0, w, h, bits, area: indices.length };
}

function overlap(a, b) { // IoU
  let n = 0;
  for (let y = Math.max(a.y, b.y); y < Math.min(a.y + a.h, b.y + b.h); y++)
    for (let x = Math.max(a.x, b.x); x < Math.min(a.x + a.w, b.x + b.w); x++)
      n += a.bits[(y - a.y) * a.w + x - a.x] & b.bits[(y - b.y) * b.w + x - b.x];
  return n / (a.area + b.area - n);
}

// يقسم البكسلات إلى جزر متصلة
function islands(indices) {
  const W = work.width, left = new Set(indices), result = [];
  for (const start of indices) {
    if (!left.delete(start)) continue;
    const group = [start];
    for (let k = 0; k < group.length; k++) {
      const i = group[k];
      for (const n of [i - W, i + W, i % W ? i - 1 : -1, i % W < W - 1 ? i + 1 : -1])
        if (left.delete(n)) group.push(n);
    }
    result.push(group);
  }
  return result;
}

$('auto').addEventListener('click', async () => {
  if (busy || !encoded) return;
  const mine = session;
  const [grid, split] = $('detail').value.split(',').map(Number);
  const W = work.width, H = work.height, size = W * H;
  const minArea = Math.max(40, Math.round(size / (grid * grid * split * split * 10)));
  const alpha = work.getContext('2d').getImageData(0, 0, W, H).data;
  const taken = used.getContext('2d').getImageData(0, 0, W, H).data;
  const free = (i) => alpha[i * 4 + 3] > 10 && taken[i * 4 + 3] <= 10;
  busy = true; stopped = false;
  $('model').disabled = true;
  resetSelection();
  $('auto').disabled = true; $('stop').hidden = false; $('zip').disabled = true;

  try {
    const found = [];
    const regions = tiles(split);
    const lock = await navigator.wakeLock?.request('screen').catch(() => null); // تبقي الشاشة مضاءة
    const full = encoded;
    for (let k = 0; k < regions.length && !stopped; k++) {
      const t = regions[k];
      status(`⏳ تحليل الجزء ${k + 1} من ${regions.length}...`);
      const r = k ? await encodeRegion(ai, t.x, t.y, t.w, t.h) : full;
      if (mine !== session) return;
      for (let n = 0; n < grid * grid && !stopped; n++) {
        const x = Math.floor(r.x + (n % grid + 0.5) * r.w / grid);
        const y = Math.floor(r.y + (Math.floor(n / grid) + 0.5) * r.h / grid);
        status(`⏳ الجزء ${k + 1}/${regions.length}: ${Math.round(n / (grid * grid) * 100)}% (وجدت ${found.length})`);
        await new Promise((ok) => setTimeout(ok)); // حتى تبقى الصفحة تستجيب
        if (!free(y * W + x)) continue;
        const { data, scores } = await decode([{ x, y, label: 1 }], r);
        if (mine !== session) return;
        const best = smallestMask(data, scores, r, minArea);
        if (!best) continue;
        const idx = toWork(data, best.at, r, free);
        if (idx.length < minArea) continue;
        const p = { ...piece(idx), score: best.score };
        if (!found.some((q) => overlap(p, q) > 0.75)) found.push(p);
      }
    }
    lock?.release();

    status('⏳ ترتيب القطع...');
    const claimed = new Uint8Array(size);
    let count = 0;
    for (const p of found.sort((a, b) => a.area - b.area)) {
      const idx = [];
      for (let j = 0; j < p.bits.length; j++) {
        const i = (p.y + Math.floor(j / p.w)) * W + p.x + (j % p.w);
        if (p.bits[j] && !claimed[i]) idx.push(i);
      }
      for (const group of islands(idx)) {
        if (group.length < minArea || parts.length >= 300) continue;
        for (const i of group) claimed[i] = 1;
        addPart(piece(group));
        count++;
      }
    }
    status(count ? `✅ خرجت ${count} قطعة. احذف ما لا تريده ثم نزّل ZIP.` : '⚠️ لم أجد قطعاً. حددها باللمس.');
  } catch (err) {
    console.error(err);
    if (mine === session) status('⚠️ توقف الفصل التلقائي. جرّب دقة أقل.');
  } finally {
    if (mine === session) {
      busy = false;
      $('model').disabled = false;
      $('auto').disabled = false; $('stop').hidden = true;
      renderParts();
      draw();
    }
  }
});

$('stop').addEventListener('click', () => { stopped = true; });

$('tools').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-mode]');
  if (!b) return;
  mode = b.dataset.mode;
  for (const x of $('tools').querySelectorAll('button')) x.classList.toggle('on', x === b);
});

function pos(e) {
  const r = view.getBoundingClientRect();
  return { x: (e.clientX - r.left) * view.width / r.width, y: (e.clientY - r.top) * view.height / r.height };
}

function stroke(a, b) {
  const [on, off] = mode === 'brush' ? [addMask, subMask] : [subMask, addMask];
  const width = +$('size').value * view.width / view.getBoundingClientRect().width;
  for (const [c, op] of [[on, 'source-over'], [off, 'destination-out']]) {
    const x = c.getContext('2d');
    x.globalCompositeOperation = op;
    x.strokeStyle = '#fff';
    x.lineCap = 'round';
    x.lineWidth = width;
    x.beginPath();
    x.moveTo(a.x, a.y);
    x.lineTo(b.x + 0.01, b.y);
    x.stroke();
  }
  draw();
}

const fingers = new Set();
let down = null; // لمسة واحدة نشطة

view.addEventListener('pointerdown', (e) => {
  fingers.add(e.pointerId);
  if (fingers.size > 1) { down = null; return; } // تكبير بإصبعين
  down = { p: pos(e), last: pos(e), cx: e.clientX, cy: e.clientY };
});
view.addEventListener('pointermove', (e) => {
  if (!down || (mode !== 'brush' && mode !== 'erase')) return;
  const p = pos(e);
  stroke(down.last, p);
  down.last = p;
});
view.addEventListener('pointerup', (e) => {
  fingers.delete(e.pointerId);
  if (!down) return;
  if (mode === 'brush' || mode === 'erase') stroke(down.last, pos(e));
  else if (Math.hypot(e.clientX - down.cx, e.clientY - down.cy) < 12) {
    points.push({ ...down.p, label: mode === 'plus' ? 1 : 0 });
    draw();
    runAI();
  }
  down = null;
});
view.addEventListener('pointercancel', (e) => { fingers.delete(e.pointerId); down = null; });

$('clear').addEventListener('click', resetSelection);

const toBlob = (c) => new Promise((ok, fail) =>
  c.toBlob((b) => (b ? ok(b) : fail(new Error('toBlob'))), 'image/png'));

function maskCanvas(p) {
  const img = new ImageData(p.w, p.h);
  for (let j = 0; j < p.bits.length; j++) if (p.bits[j]) img.data[j * 4 + 3] = 255;
  const c = canvas(p.w, p.h);
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}

// مرشح متوسط سريع (مجاميع متحركة أفقياً ثم عمودياً)
function boxBlur(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let sum = 0, n = 0;
    for (let x = 0; x < Math.min(r, w); x++) { sum += src[o + x]; n++; }
    for (let x = 0; x < w; x++) {
      if (x + r < w) { sum += src[o + x + r]; n++; }
      if (x - r - 1 >= 0) { sum -= src[o + x - r - 1]; n--; }
      tmp[o + x] = sum / n;
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0, n = 0;
    for (let y = 0; y < Math.min(r, h); y++) { sum += tmp[y * w + x]; n++; }
    for (let y = 0; y < h; y++) {
      if (y + r < h) { sum += tmp[(y + r) * w + x]; n++; }
      if (y - r - 1 >= 0) { sum -= tmp[(y - r - 1) * w + x]; n--; }
      out[y * w + x] = sum / n;
    }
  }
  return out;
}

// Guided filter: يجعل حافة القناع تتبع حدود الألوان في الصورة
function guided(rgba, mask, w, h, r) {
  const n = w * h, I = new Float32Array(n), p = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    I[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255;
    p[i] = mask[i * 4 + 3] / 255;
  }
  const mI = boxBlur(I, w, h, r), mp = boxBlur(p, w, h, r);
  const Ip = boxBlur(I.map((v, i) => v * p[i]), w, h, r);
  const II = boxBlur(I.map((v) => v * v), w, h, r);
  const a = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    a[i] = (Ip[i] - mI[i] * mp[i]) / (II[i] - mI[i] * mI[i] + 0.0005);
    b[i] = mp[i] - a[i] * mI[i];
  }
  const ma = boxBlur(a, w, h, r), mb = boxBlur(b, w, h, r);
  return I.map((v, i) => {
    const t = Math.min(1, Math.max(0, (ma[i] * v + mb[i] - 0.2) / 0.6));
    return t * t * (3 - 2 * t);
  });
}

// قناع القطعة بدقة الصورة الأصلية، مقصوصاً حول القطعة
function partAlpha(p) {
  const sx = original.width / work.width, sy = original.height / work.height;
  const r = Math.max(3, Math.round(3 * sx)), pad = r * 2;
  const x = Math.max(0, Math.floor(p.x * sx) - pad), y = Math.max(0, Math.floor(p.y * sy) - pad);
  const w = Math.min(original.width, Math.ceil((p.x + p.w) * sx) + pad) - x;
  const h = Math.min(original.height, Math.ceil((p.y + p.h) * sy) + pad) - y;
  const c = canvas(w, h);
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.drawImage(maskCanvas(p), p.x * sx - x, p.y * sy - y, p.w * sx, p.h * sy);
  if (!$('smooth').checked) return { c, x, y };

  const oc = original.getContext('2d');
  const result = new ImageData(w, h);
  const STRIP = 384; // على شرائح حتى لا تمتلئ ذاكرة الهاتف
  for (let top = 0; top < h; top += STRIP) {
    const from = Math.max(0, top - pad), to = Math.min(h, top + STRIP + pad);
    const q = guided(oc.getImageData(x, y + from, w, to - from).data,
      cx.getImageData(0, from, w, to - from).data, w, to - from, r);
    for (let yy = top; yy < Math.min(h, top + STRIP); yy++)
      for (let xx = 0; xx < w; xx++)
        result.data[(yy * w + xx) * 4 + 3] = Math.round(q[(yy - from) * w + xx] * 255);
  }
  cx.putImageData(result, 0, 0);
  return { c, x, y };
}

function addPart(p) {
  used.getContext('2d').drawImage(maskCanvas(p), p.x, p.y);
  const s = Math.min(1, 160 / Math.max(p.w, p.h));
  const thumb = canvas(Math.max(1, Math.round(p.w * s)), Math.max(1, Math.round(p.h * s)));
  const x = thumb.getContext('2d');
  x.drawImage(work, p.x, p.y, p.w, p.h, 0, 0, thumb.width, thumb.height);
  x.globalCompositeOperation = 'destination-in';
  x.drawImage(maskCanvas(p), 0, 0, thumb.width, thumb.height);
  parts.push({ ...p, name: `part-${parts.length + 1}`, thumb: thumb.toDataURL() });
}

$('save').addEventListener('click', () => {
  const mask = selection();
  const d = mask.getContext('2d').getImageData(0, 0, mask.width, mask.height).data;
  const idx = [];
  for (let i = 0; i < mask.width * mask.height; i++) if (d[i * 4 + 3] > 10) idx.push(i);
  if (!idx.length) return;
  addPart(piece(idx));
  resetSelection();
  renderParts();
  status('✅ حُفظت. حدد القطعة التالية أو نزّل ZIP.');
});

function renderParts() {
  $('zip').disabled = busy || !parts.length;
  $('parts').replaceChildren(...parts.map((part, i) => {
    const d = document.createElement('div');
    d.className = 'part';
    const img = document.createElement('img');
    img.src = part.thumb;
    const name = document.createElement('input');
    name.value = part.name;
    name.addEventListener('input', () => { part.name = name.value; });
    const del = document.createElement('button');
    del.textContent = '🗑️ حذف';
    del.addEventListener('click', () => {
      if (busy) return;
      parts.splice(i, 1);
      used = canvas(work.width, work.height);
      for (const p of parts) used.getContext('2d').drawImage(maskCanvas(p), p.x, p.y);
      renderParts();
      draw();
    });
    d.append(img, name, del);
    return d;
  }));
}

$('zip').addEventListener('click', async () => {
  try {
    status('⏳ تجهيز الملف...');
    const { default: JSZip } = await import(JSZIP);
    const zip = new JSZip();
    const background = canvas(original.width, original.height);
    const bg = background.getContext('2d');
    bg.drawImage(original, 0, 0);
    for (const [i, p] of parts.entries()) {
      status(`⏳ تجهيز القطعة ${i + 1} من ${parts.length}`);
      const safe = p.name.replace(/[\\/:*?"<>|]/g, '_').trim() || 'part';
      await new Promise((ok) => setTimeout(ok));
      const { c, x, y } = partAlpha(p);
      const layer = canvas(original.width, original.height);
      const lx = layer.getContext('2d');
      lx.drawImage(original, x, y, c.width, c.height, x, y, c.width, c.height);
      lx.globalCompositeOperation = 'destination-in';
      lx.drawImage(c, x, y);
      zip.file(`${String(i + 1).padStart(2, '0')}-${safe}.png`, await toBlob(layer));
      bg.globalCompositeOperation = 'destination-out';
      bg.drawImage(c, x, y);
    }
    zip.file('00-background.png', await toBlob(background));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await zip.generateAsync({ type: 'blob' }));
    a.download = 'layers.zip';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    status('✅ تم التنزيل.');
  } catch (err) {
    console.error(err);
    status('⚠️ فشل إنشاء ZIP، تأكد من الإنترنت.');
  }
});
