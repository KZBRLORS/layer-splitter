const CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@';
const MODELS = {
  sam2: { name: 'SAM 2.1', lib: CDN + '3.8.1', cls: 'Sam2Model', id: 'onnx-community/sam2.1-hiera-tiny-ONNX' },
  slim: { name: 'SlimSAM', lib: CDN + '3.7.5', cls: 'SamModel', id: 'Xenova/slimsam-77-uniform' },
};
const JSZIP = 'https://cdn.jsdelivr.net/npm/jszip@3.10.1/+esm';
const MAX_SIDE = 1024; // حجم العمل؛ التصدير يبقى بالدقة الأصلية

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
let encoded = null;            // { inputs, embeddings }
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
    const inputs = await next.processor(next.RawImage.fromCanvas(work).rgb());
    const embeddings = await next.model.get_image_embeddings(inputs);
    if (stale()) return;
    ai = next;
    encoded = { inputs, embeddings };
    await decode([{ x: work.width / 2, y: work.height / 2, label: 1 }]); // تجربة
    if (stale()) return;
    $('auto').disabled = false;
    status(`✅ جاهز (${MODELS[key].name}). المس قطعة أو اضغط فصّخ تلقائياً.`);
    if (points.length) runAI();
  } catch (err) {
    console.error(err);
    if (stale()) return;
    encoded = null;
    if (key !== 'slim') {
      $('model').value = 'slim';
      return prepare('slim');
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
    const size = work.width * work.height;
    const img = new ImageData(work.width, work.height);
    for (let i = 0; i < size; i++) if (data[best * size + i]) img.data[i * 4 + 3] = 255;
    aiMask = canvas(work.width, work.height);
    aiMask.getContext('2d').putImageData(img, 0, 0);
    draw();
    status('✅ عدّل التحديد أو احفظ القطعة.');
  } catch (err) {
    console.error(err);
    status('⚠️ تعذر التحديد. استخدم الفرشاة 🖌️.');
  }
}

// يعيد 3 أقنعة (بحجم نسخة العمل) ودرجاتها لمجموعة نقاط
async function decode(pts) {
  const { inputs, embeddings } = encoded;
  const [rh, rw] = inputs.reshaped_input_sizes?.[0] ?? [1024, 1024];
  const coords = pts.flatMap((p) => [p.x / work.width * rw, p.y / work.height * rh]);
  const out = await ai.model({
    ...embeddings,
    input_points: new ai.Tensor('float32', Float32Array.from(coords), [1, 1, pts.length, 2]),
    input_labels: new ai.Tensor('int64', BigInt64Array.from(pts.map((p) => BigInt(p.label))), [1, 1, pts.length]),
  });
  const masks = await ai.processor.post_process_masks(
    out.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes);
  return { data: masks[0].data, scores: out.iou_scores.data };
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
  const grid = +$('detail').value;
  const W = work.width, H = work.height, size = W * H;
  const minArea = Math.max(30, Math.round(size / (grid * grid * 12)));
  const alpha = work.getContext('2d').getImageData(0, 0, W, H).data;
  const taken = used.getContext('2d').getImageData(0, 0, W, H).data;
  const free = (i) => alpha[i * 4 + 3] > 10 && taken[i * 4 + 3] <= 10;
  busy = true; stopped = false;
  $('model').disabled = true;
  resetSelection();
  $('auto').disabled = true; $('stop').hidden = false; $('zip').disabled = true;

  try {
    const found = [];
    for (let n = 0; n < grid * grid && !stopped; n++) {
      const x = Math.floor((n % grid + 0.5) * W / grid);
      const y = Math.floor((Math.floor(n / grid) + 0.5) * H / grid);
      status(`⏳ فحص الصورة ${Math.round(n / (grid * grid) * 100)}%`);
      await new Promise((r) => setTimeout(r)); // حتى تبقى الصفحة تستجيب
      if (!free(y * W + x)) continue;
      const { data, scores } = await decode([{ x, y, label: 1 }]);
      if (mine !== session) return;
      let best = null; // أصغر قناع جيد = أدق قطعة
      for (let m = 0; m < scores.length; m++) {
        if (scores[m] < 0.75) continue;
        const idx = [];
        for (let i = 0; i < size; i++) if (data[m * size + i] && free(i)) idx.push(i);
        if (idx.length >= minArea && idx.length < size * 0.6 && (!best || idx.length < best.idx.length))
          best = { idx, score: scores[m] };
      }
      if (!best) continue;
      const p = { ...piece(best.idx), score: best.score };
      if (!found.some((q) => overlap(p, q) > 0.8)) found.push(p);
    }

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

// يقص من الصورة الأصلية بالقناع؛ invert = كل ما عدا القناع
function cut(mask, invert = false) {
  const c = canvas(original.width, original.height);
  const x = c.getContext('2d');
  x.drawImage(original, 0, 0);
  x.globalCompositeOperation = invert ? 'destination-out' : 'destination-in';
  x.drawImage(mask, 0, 0, c.width, c.height);
  return c;
}

const toBlob = (c) => new Promise((ok, fail) =>
  c.toBlob((b) => (b ? ok(b) : fail(new Error('toBlob'))), 'image/png'));

function maskCanvas(p) {
  const img = new ImageData(p.w, p.h);
  for (let j = 0; j < p.bits.length; j++) if (p.bits[j]) img.data[j * 4 + 3] = 255;
  const c = canvas(p.w, p.h);
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}

// قناع القطعة بحجم نسخة العمل
function fullMask(p) {
  const c = canvas(work.width, work.height);
  c.getContext('2d').drawImage(maskCanvas(p), p.x, p.y);
  return c;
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
    for (const [i, p] of parts.entries()) {
      status(`⏳ تجهيز القطعة ${i + 1} من ${parts.length}`);
      const safe = p.name.replace(/[\\/:*?"<>|]/g, '_').trim() || 'part';
      zip.file(`${String(i + 1).padStart(2, '0')}-${safe}.png`, await toBlob(cut(fullMask(p))));
    }
    zip.file('00-background.png', await toBlob(cut(used, true)));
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
