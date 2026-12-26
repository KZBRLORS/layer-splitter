import { analyze, keptRanges } from './detect.js';

const LIB = 'https://cdn.jsdelivr.net/npm/mediabunny@1/+esm';
const AW = 192; // عرض صورة التحليل
const $ = (id) => document.getElementById(id);

let M, file, input, vtrack, atrack;
let frames = [], drop = [], W = 0, H = 0, AH = 108, t0 = 0;
let job = 0, busy = false, url = '';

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
    threshold: 0.4 + (s / 100) ** 2 * 11.6,
    minFreeze: +$('min').value,
    black: $('black').checked,
  };
}

function labels() {
  $('sensv').textContent = $('sens').value;
  const m = +$('min').value;
  $('minv').textContent = m ? `${m.toFixed(2)} ث` : 'كل فريم مكرر';
}

async function load(f) {
  if (!f || busy) return;
  const mine = ++job;
  busy = true; file = f; frames = [];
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

// يعيد الحساب فوراً عند تغيير الإعدادات دون قراءة الفيديو من جديد
function update() {
  labels();
  if (!frames.length) return;
  drop = analyze(frames, AW, AH, options());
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
  for (const id of ['sens', 'min', 'black', 'file']) $(id).disabled = true;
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
    for (const id of ['sens', 'min', 'black', 'file']) $(id).disabled = false;
    busy = false; show('cancel', false); $('export').disabled = false;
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
for (const id of ['sens', 'min', 'black']) $(id).addEventListener('input', update);
const drop_ = $('drop');
drop_.addEventListener('dragover', (e) => e.preventDefault());
drop_.addEventListener('drop', (e) => { e.preventDefault(); load(e.dataTransfer.files[0]); });
labels();
