import { analyze, keptRanges, autoThreshold, silenceDetector, segments } from './detect.js';

const LIB = 'https://cdn.jsdelivr.net/npm/mediabunny@1/+esm';
const AW = 192; // عرض صورة التحليل
const $ = (id) => document.getElementById(id);

let M, file, input, vtrack, atrack;
let frames = [], drop = [], W = 0, H = 0, AH = 108, t0 = 0;
let job = 0, busy = false, url = '', srcUrl = '';
let auto = 1.44, silent = null, cuts = [];
const restored = new Set(); // قطوعات ألغاها المستخدم (رقم أول فريم)
const STEP = 0.02;

const fmt = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
const show = (id, on = true) => { $(id).hidden = !on; };

function progress(label, p) {
  show('progress');
  $('plabel').textContent = label;
  $('pvalue').textContent = `${Math.round(p * 100)}%`;
  $('fill').style.width = `${p * 100}%`;
}

function fail(message, err) {
  if (err) console.error(err);
  $('error').textContent = message;
  show('error');
}

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

function options() {
  const s = +$('sens').value;
  return {
    threshold: $('smart').checked ? auto : 0.4 + (s / 100) ** 2 * 11.6,
    mode: silent ? $('mode').value : 'freeze',
    silent,
    minFreeze: +$('min').value,
    black: $('black').checked,
  };
}

function labels() {
  $('sens').disabled = $('smart').checked;
  $('sensv').textContent = $('smart').checked ? 'تلقائي' : $('sens').value;
  const m = +$('min').value;
  $('minv').textContent = m ? `${m.toFixed(2)} ث` : 'كل فريم مكرر';
}

async function load(f) {
  if (!f || busy) return;
  const mine = ++job;
  busy = true; file = f; frames = []; silent = null; restored.clear();
  for (const id of ['error', 'settings', 'result']) show(id, false);
  show('cancel');
  const lock = await navigator.wakeLock?.request('screen').catch(() => null);
  try {
    progress('تجهيز المحرك...', 0);
    if (!('VideoDecoder' in window)) throw new Error('متصفحك لا يدعم معالجة الفيديو. استخدم Chrome حديثاً.');
    M = await import(LIB);
    input = new M.Input({ formats: M.ALL_FORMATS, source: new M.BlobSource(f) });
    vtrack = await input.getPrimaryVideoTrack();
    if (!vtrack) throw new Error('لا يوجد فيديو داخل الملف.');
    if (!(await vtrack.canDecode())) throw new Error('هاتفك لا يستطيع فك ترميز هذا الفيديو. جرّب MP4 (H.264).');
    atrack = await input.getPrimaryAudioTrack();
    W = vtrack.displayWidth; H = vtrack.displayHeight;
    AH = Math.max(8, Math.round(AW * H / W));
    const total = await input.computeDuration();

    const c = canvas(AW, AH);
    const x = c.getContext('2d', { willReadFrequently: true });
    let n = 0;
    for await (const s of new M.VideoSampleSink(vtrack).samples()) {
      if (mine !== job) { s.close(); return; }
      s.draw(x, 0, 0, AW, AH);
      const rgba = x.getImageData(0, 0, AW, AH).data;
      const gray = new Uint8Array(AW * AH);
      for (let i = 0; i < gray.length; i++)
        gray[i] = (rgba[i * 4] * 77 + rgba[i * 4 + 1] * 150 + rgba[i * 4 + 2] * 29) >> 8;
      frames.push({ t: s.timestamp, d: s.duration, gray });
      s.close();
      if (++n % 10 === 0) progress(`تحليل الفريمات (${n})`, Math.min(1, frames[n - 1].t / total));
      if (n > 36000) throw new Error('الفيديو طويل جداً للهاتف. قسّمه إلى مقاطع أقصر من 10 دقائق.');
    }
    if (!frames.length) throw new Error('لم أستطع قراءة أي فريم.');
    for (let i = 0; i < frames.length - 1; i++) frames[i].d = frames[i + 1].t - frames[i].t;
    if (!frames[frames.length - 1].d) frames[frames.length - 1].d = 1 / 30;
    t0 = frames[0].t;
    auto = autoThreshold(frames, AW, AH);
    if (atrack) {
      progress('الاستماع إلى الصوت...', 0);
      try {
        const levels = await loudness(total, mine);
        if (mine !== job) return;
        silent = silenceDetector(levels, STEP);
      } catch (err) { console.error(err); }
    }
    $('mode').disabled = !silent;
    $('mode').value = silent ? 'safe' : 'freeze';
    URL.revokeObjectURL(srcUrl);
    srcUrl = URL.createObjectURL(f);
    $('source').src = srcUrl;
    show('progress', false);
    show('settings');
    busy = false;
    update();
  } catch (err) {
    if (mine === job) { show('progress', false); fail(err.message || 'فشل فتح الفيديو.', err); }
  } finally {
    lock?.release();
    if (mine === job) { busy = false; show('cancel', false); }
  }
}

// شدة الصوت لكل 20 مللي ثانية
async function loudness(total, mine) {
  if (!(await atrack.canDecode())) throw new Error('audio');
  const sum = [], count = [];
  for await (const s of new M.AudioSampleSink(atrack).samples()) {
    if (mine !== job) { s.close(); break; }
    const data = new Float32Array(s.numberOfFrames);
    s.copyTo(data, { planeIndex: 0, format: 'f32-planar', frameOffset: 0, frameCount: s.numberOfFrames });
    for (let i = 0; i < data.length; i++) {
      const k = Math.floor((s.timestamp + i / s.sampleRate) / STEP);
      if (k < 0) continue;
      sum[k] = (sum[k] || 0) + data[i] ** 2;
      count[k] = (count[k] || 0) + 1;
    }
    progress('الاستماع إلى الصوت...', Math.min(1, s.timestamp / total));
    s.close();
  }
  return Array.from({ length: sum.length }, (_, k) => (count[k] ? Math.sqrt(sum[k] / count[k]) : 0));
}

// يعيد الحساب فوراً عند تغيير الإعدادات دون قراءة الفيديو من جديد
function update() {
  labels();
  if (!frames.length) return;
  drop = analyze(frames, AW, AH, options());
  cuts = segments(frames, drop);
  for (const c of cuts) if (restored.has(c.from)) drop.fill(null, c.from, c.to + 1);
  report();
  renderCuts();
  const total = frames.reduce((s, f) => s + f.d, 0);
  const cut = frames.reduce((s, f, i) => s + (drop[i] ? f.d : 0), 0);
  $('sframes').textContent = drop.filter(Boolean).length;
  $('stime').textContent = fmt(cut);
  $('snew').textContent = fmt(total - cut);
  $('export').disabled = busy || cut === 0 || cut >= total;
  $('export').textContent = cut === 0 ? 'لا يوجد ما يُحذف بهذه الإعدادات' : '✨ صدّر الفيديو النظيف';

  const tl = $('timeline'), x = tl.getContext('2d');
  x.clearRect(0, 0, tl.width, tl.height);
  frames.forEach((f, i) => {
    x.fillStyle = drop[i] ? '#ff3d71' : '#22e3a5';
    x.fillRect((f.t - t0) / total * tl.width, 0, Math.max(1, f.d / total * tl.width), tl.height);
  });
}

const NAMES = { freeze: '🧊 تجمد', black: '⬛ أسود', silence: '🔇 صمت' };

function report() {
  const notes = [];
  if ($('smart').checked) notes.push('ضبطت الحساسية حسب ضوضاء هذا الفيديو.');
  // فريمات مكررة مفردة كثيرة = معدل إطارات مرفوع، لا تجمد
  let single = 0, run = 0;
  const th = options().threshold;
  for (let i = 1; i <= frames.length; i++) {
    const same = i < frames.length && frames[i].gray.every((v, k) => Math.abs(v - frames[i - 1].gray[k]) <= th + 1);
    if (same) run++;
    else { if (run >= 1 && run <= 2) single++; run = 0; }
  }
  if (single > frames.length * 0.2) notes.push('الفيديو فيه فريمات مكررة بانتظام؛ لا تخفض "أقل مدة تجمد" كثيراً.');
  if (!silent) notes.push('لا يوجد صوت يمكن تحليله.');
  else if ($('mode').value === 'safe') notes.push('لن أقطع أي تجمد فيه كلام أو صوت.');
  $('report').textContent = '🧠 ' + notes.join(' ');
}

function renderCuts() {
  $('cuts').replaceChildren(...cuts.slice(0, 200).map((c) => {
    const row = document.createElement('div');
    row.className = 'cut' + (restored.has(c.from) ? ' off' : '');
    const view = document.createElement('button');
    view.textContent = `▶ ${fmt(c.start - t0)} ← ${fmt(c.end - t0)}  ${NAMES[c.reason]}`;
    view.addEventListener('click', () => peek(c.start));
    const keep = document.createElement('button');
    keep.textContent = restored.has(c.from) ? 'احذفه' : 'أبقِه';
    keep.addEventListener('click', () => {
      if (busy) return;
      if (!restored.delete(c.from)) restored.add(c.from);
      update();
    });
    row.append(view, keep);
    return row;
  }));
  $('found').textContent = cuts.length;
}

function peek(t) {
  const v = $('source');
  v.currentTime = Math.max(0, t - 0.3);
  v.play().catch(() => {});
  v.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

async function pickCodecs() {
  const even = { width: W - (W % 2), height: H - (H % 2) };
  const bitrate = Math.round(Math.min(20e6, Math.max(2e6, even.width * even.height * 30 * 0.14)));
  const mp4 = await M.canEncodeVideo('avc', { ...even, bitrate });
  const video = mp4 ? 'avc' : (await M.canEncodeVideo('vp9', { ...even, bitrate })) ? 'vp9' : 'vp8';
  let audio = null;
  if (atrack && (await atrack.canDecode())) {
    for (const c of mp4 ? ['aac', 'opus'] : ['opus'])
      if (await M.canEncodeAudio(c)) { audio = c; break; }
  }
  return { ...even, bitrate, mp4, video, audio };
}

async function writeAudio(source, ranges, mine) {
  for await (const s of new M.AudioSampleSink(atrack).samples()) {
    try {
      if (mine !== job) return;
      const rate = s.sampleRate, channels = s.numberOfChannels;
      const end = s.timestamp + s.numberOfFrames / rate;
      for (const r of ranges) {
        const a = Math.max(s.timestamp, r.start), b = Math.min(end, r.end);
        const from = Math.round((a - s.timestamp) * rate);
        const count = Math.min(s.numberOfFrames - from, Math.round((b - a) * rate));
        if (count <= 0) continue;
        const data = new Float32Array(count * channels);
        for (let ch = 0; ch < channels; ch++)
          s.copyTo(data.subarray(ch * count, (ch + 1) * count),
            { planeIndex: ch, format: 'f32-planar', frameOffset: from, frameCount: count });
        // تلاشٍ قصير عند أطراف القص لمنع "الطقطقة"
        const fade = Math.min(Math.round(rate * 0.004), count);
        for (let ch = 0; ch < channels; ch++)
          for (let i = 0; i < fade; i++) {
            if (Math.abs(a - r.start) < 1e-4) data[ch * count + i] *= i / fade;
            if (Math.abs(b - r.end) < 1e-4) data[ch * count + count - 1 - i] *= i / fade;
          }
        const piece = new M.AudioSample({
          data, format: 'f32-planar', numberOfChannels: channels, sampleRate: rate,
          timestamp: r.out + (a - r.start),
        });
        await source.add(piece);
        piece.close();
      }
    } finally {
      s.close();
    }
  }
}

async function exportVideo() {
  if (busy) return;
  const mine = ++job;
  busy = true;
  show('error', false); show('result', false); show('cancel');
  $('export').disabled = true;
  for (const id of ['sens', 'min', 'black', 'file', 'smart', 'mode']) $(id).disabled = true;
  const lock = await navigator.wakeLock?.request('screen').catch(() => null);
  let output;
  try {
    const ranges = keptRanges(frames, drop);
    const codec = await pickCodecs();
    const c = canvas(codec.width, codec.height);
    const x = c.getContext('2d');
    output = new M.Output({
      format: codec.mp4 ? new M.Mp4OutputFormat() : new M.WebMOutputFormat(),
      target: new M.BufferTarget(),
    });
    const vs = new M.CanvasSource(c, { codec: codec.video, bitrate: codec.bitrate });
    output.addVideoTrack(vs);
    let as = null;
    if (codec.audio) {
      as = new M.AudioSampleSource({ codec: codec.audio, bitrate: 160000 });
      output.addAudioTrack(as);
    }
    await output.start();

    const writeVideo = async () => {
      let i = 0, k = 0;
      for await (const s of new M.VideoSampleSink(vtrack).samples()) {
        if (mine !== job) { s.close(); return; }
        const f = frames[i];
        if (f && !drop[i]) {
          while (k < ranges.length - 1 && f.t >= ranges[k].end - 1e-4) k++;
          s.draw(x, 0, 0, W, H);
          s.close();
          await vs.add(ranges[k].out + (f.t - ranges[k].start), f.d);
        } else s.close();
        if (++i % 10 === 0) progress('تصدير الفيديو', Math.min(1, i / frames.length));
      }
      vs.close();
    };
    // الصوت والصورة معاً حتى لا يتوقف أحدهما بانتظار الآخر
    await Promise.all([writeVideo(), as ? writeAudio(as, ranges, mine).then(() => as.close()) : null]);
    if (mine !== job) { await output.cancel(); return; }
    progress('حفظ الملف...', 1);
    await output.finalize();

    const ext = codec.mp4 ? 'mp4' : 'webm';
    const blob = new Blob([output.target.buffer], { type: `video/${ext}` });
    URL.revokeObjectURL(url);
    url = URL.createObjectURL(blob);
    $('preview').src = url;
    $('download').href = url;
    $('download').download = `${file.name.replace(/\.[^.]+$/, '')}-clean.${ext}`;
    $('size').textContent = `${(blob.size / 1048576).toFixed(1)} MB`
      + (atrack && !codec.audio ? ' — تنبيه: تعذر ترميز الصوت فخرج الفيديو صامتاً' : '');
    show('progress', false);
    show('result');
  } catch (err) {
    await output?.cancel().catch(() => {});
    if (mine === job) { show('progress', false); fail('فشل التصدير: ' + (err.message || err), err); }
  } finally {
    lock?.release();
    for (const id of ['sens', 'min', 'black', 'file', 'smart', 'mode']) $(id).disabled = false;
    $('mode').disabled = !silent; labels();
    busy = false; show('cancel', false); $('export').disabled = false;
    renderCuts();
  }
}

$('file').addEventListener('change', (e) => load(e.target.files[0]));
$('export').addEventListener('click', exportVideo);
$('cancel').addEventListener('click', () => {
  job++;
  show('progress', false); show('cancel', false);
  if (!$('settings').hidden) return; // إلغاء التصدير: finally يعيد الأزرار
  busy = false;
});
for (const id of ['sens', 'min', 'black', 'smart', 'mode']) $(id).addEventListener('input', update);
$('timeline').addEventListener('click', (e) => {
  if (!frames.length) return;
  const r = e.currentTarget.getBoundingClientRect();
  const total = frames.reduce((s, f) => s + f.d, 0);
  peek(t0 + (e.clientX - r.left) / r.width * total);
});
const drop_ = $('drop');
drop_.addEventListener('dragover', (e) => e.preventDefault());
drop_.addEventListener('drop', (e) => { e.preventDefault(); load(e.dataTransfer.files[0]); });
labels();
