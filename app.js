const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5';
const JSZIP = 'https://cdn.jsdelivr.net/npm/jszip@3.10.1/+esm';
const MODEL = 'Xenova/slimsam-77-uniform';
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

function loadModel() {
  loadModel.promise ??= (async () => {
    const t = await import(TRANSFORMERS);
    const [model, processor] = await Promise.all([
      t.SamModel.from_pretrained(MODEL),
      t.AutoProcessor.from_pretrained(MODEL),
    ]);
    return { model, processor, Tensor: t.Tensor, RawImage: t.RawImage };
  })().catch((e) => { loadModel.promise = null; throw e; });
  return loadModel.promise;
}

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
  parts = []; encoded = null;
  renderParts();
  resetSelection();

  try {
    status('⏳ تحميل الذكاء الاصطناعي (أول مرة فقط قد يطول)...');
    ai = await loadModel();
    if (mine !== session) return;
    status('⏳ تحليل الصورة...');
    const image = ai.RawImage.fromCanvas(work).rgb();
    const inputs = await ai.processor(image);
    const embeddings = await ai.model.get_image_embeddings(inputs);
    if (mine !== session) return;
    encoded = { inputs, embeddings };
    status('✅ المس القطعة التي تريد فصلها.');
    if (points.length) runAI();
  } catch (err) {
    console.error(err);
    if (mine === session) status('⚠️ الذكاء الاصطناعي لم يعمل. استخدم الفرشاة 🖌️، أو أعد تحميل الصفحة.');
  }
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
  $('save').disabled = empty;
  $('clear').disabled = empty && !points.length;
}

async function runAI() {
  if (!encoded || !points.some((p) => p.label)) {
    aiMask = canvas(work.width, work.height);
    draw();
    return;
  }
  const mine = ++request;
  const { inputs, embeddings } = encoded;
  const [rh, rw] = inputs.reshaped_input_sizes[0];
  const coords = points.flatMap((p) => [p.x / work.width * rw, p.y / work.height * rh]);
  try {
    status('⏳ ...');
    const out = await ai.model({
      ...embeddings,
      input_points: new ai.Tensor('float32', Float32Array.from(coords), [1, 1, points.length, 2]),
      input_labels: new ai.Tensor('int64', BigInt64Array.from(points.map((p) => BigInt(p.label))), [1, 1, points.length]),
    });
    const masks = await ai.processor.post_process_masks(
      out.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes);
    if (mine !== request) return;
    const scores = out.iou_scores.data;
    let best = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    const size = work.width * work.height;
    const data = masks[0].data;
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

$('save').addEventListener('click', async () => {
  const mask = selection();
  if (isEmpty(mask)) return;
  const mine = session;
  used.getContext('2d').drawImage(mask, 0, 0);
  resetSelection();
  const blob = await toBlob(cut(mask));
  if (mine !== session) return;
  parts.push({ name: `part-${parts.length + 1}`, mask, blob, url: URL.createObjectURL(blob) });
  renderParts();
  status('✅ حُفظت. حدد القطعة التالية أو نزّل ZIP.');
});

function renderParts() {
  $('zip').disabled = !parts.length;
  $('parts').replaceChildren(...parts.map((part, i) => {
    const d = document.createElement('div');
    d.className = 'part';
    const img = document.createElement('img');
    img.src = part.url;
    const name = document.createElement('input');
    name.value = part.name;
    name.addEventListener('input', () => { part.name = name.value; });
    const del = document.createElement('button');
    del.textContent = '🗑️ حذف';
    del.addEventListener('click', () => {
      URL.revokeObjectURL(part.url);
      parts.splice(i, 1);
      used = canvas(work.width, work.height);
      for (const p of parts) used.getContext('2d').drawImage(p.mask, 0, 0);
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
    parts.forEach((p, i) => {
      const safe = p.name.replace(/[\\/:*?"<>|]/g, '_').trim() || 'part';
      zip.file(`${String(i + 1).padStart(2, '0')}-${safe}.png`, p.blob);
    });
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
