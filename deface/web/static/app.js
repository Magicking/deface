'use strict';

// ---------- state ----------
const S = {
  state: null,          // /api/state
  cur: null,            // current clip index
  tracks: null,         // /api/videos/i/tracks
  edits: null,          // /api/videos/i/edits
  frame: 0,
  sel: null,            // {kind: 'track', id, seg} | {kind: 'manual', id}
  drag: null,           // {x0, y0, x1, y1, moved}
  peopleSig: '',
  saveTimer: null,
  dirty: false,
};

const $ = (sel) => document.querySelector(sel);
const video = $('#video');
const overlay = $('#overlay');
const octx = overlay.getContext('2d');
const timeline = $('#timeline');
const tctx = timeline.getContext('2d');

const COLORS = { keep: '#34c759', blur: '#ff453a', drop: '#8e8e93', noise: '#5a5f66', manual: '#ff9f0a' };
const ROW_H = 7;

// ---------- api ----------
async function api(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

// ---------- model helpers ----------
const settings = () => S.state.settings;
const meta = () => S.tracks;
const peopleById = () => Object.fromEntries(S.state.people.map((p) => [p.id, p]));

function interp(rows, f) {
  // rows: [[frame, x1, y1, x2, y2, ...]] sorted by frame
  let lo = 0, hi = rows.length - 1;
  if (f <= rows[0][0]) return rows[0].slice(1, 5);
  if (f >= rows[hi][0]) return rows[hi].slice(1, 5);
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (rows[mid][0] <= f) lo = mid; else hi = mid;
  }
  const a = rows[lo], b = rows[hi];
  if (a[0] === f) return a.slice(1, 5);
  const t = (f - a[0]) / (b[0] - a[0]);
  return [1, 2, 3, 4].map((k) => a[k] + (b[k] - a[k]) * t);
}

function splitsOf(t) {
  return (S.edits.splits[String(t.id)] || []).filter((f) => f > t.start && f <= t.end).sort((a, b) => a - b);
}

function segOf(t, f) {
  const sp = splitsOf(t);
  let s = 0;
  while (s < sp.length && sp[s] <= f) s++;
  return s;
}

function segBounds(t, seg) {
  const sp = splitsOf(t);
  return [seg === 0 ? t.start : sp[seg - 1], seg < sp.length ? sp[seg] - 1 : t.end];
}

function autoState(t) {
  const p = t.person && peopleById()[t.person];
  if (p && (p.keep || keptHere(p.id))) return 'keep';
  if (t.max_score < settings().threshold) return 'noise';
  return 'blur';
}

function keptHere(pid) { return !!(S.edits && S.edits.keep_people && S.edits.keep_people.includes(pid)); }

function toggleKeepHere(pid) {
  const list = S.edits.keep_people || (S.edits.keep_people = []);
  const k = list.indexOf(pid);
  if (k >= 0) list.splice(k, 1); else list.push(pid);
  changed();
}

async function toggleKeepAll(p) {
  await api('PUT', `/api/people/${p.id}`, { keep: !p.keep });
  await refreshState();
}

function segState(t, seg) {
  const ov = S.edits.overrides[`${t.id}.${seg}`];
  return ov ? { state: ov, forced: true } : { state: autoState(t), forced: false };
}

function setOverride(t, seg, state) {
  const key = `${t.id}.${seg}`;
  if (state === null || state === autoState(t) || (state === 'drop' && autoState(t) === 'noise')) delete S.edits.overrides[key];
  else S.edits.overrides[key] = state;
  changed();
}

function manualById(id) { return S.edits.manual.find((m) => m.id === id); }

function visibleTracks() {
  const showNoise = $('#chk-noise').checked;
  return S.tracks.tracks.filter((t) => showNoise || autoState(t) !== 'noise' ||
    Object.keys(S.edits.overrides).some((k) => k.startsWith(`${t.id}.`)));
}

function personName(pid) {
  if (!pid) return 'unidentified';
  const p = peopleById()[pid];
  return p && p.label ? `${pid} · ${p.label}` : pid;
}

// ---------- persistence ----------
function changed() {
  S.dirty = true;
  $('#save-state').textContent = 'unsaved…';
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(saveEdits, 400);
  draw(); drawTimeline(); renderLists(); renderPeople();
}

async function saveEdits() {
  if (S.cur === null || !S.dirty) return;
  const idx = S.cur;
  S.dirty = false;
  try {
    await api('PUT', `/api/videos/${idx}/edits`, S.edits);
    if (idx === S.cur) $('#save-state').textContent = 'saved';
  } catch (e) {
    S.dirty = true;
    $('#save-state').textContent = 'save failed: ' + e.message;
  }
}

// ---------- global state / sidebar ----------
async function refreshState() {
  try {
    S.state = await api('GET', '/api/state');
  } catch (e) {
    $('#root').textContent = 'server unreachable';
    return;
  }
  $('#root').textContent = S.state.root;
  renderClips(); renderPeople(); renderJobs();
  const sig = JSON.stringify(S.state.people.map((p) => [p.id, p.members.length]));
  if (sig !== S.peopleSig) {
    S.peopleSig = sig;
    if (S.cur !== null && S.state.videos[S.cur].analyzed) await loadTracks(S.cur, true);
  }
  if (S.cur !== null && !S.tracks && S.state.videos[S.cur].analyzed && !S.opening) openClip(S.cur);
  const sig2 = JSON.stringify([S.state.people.map((p) => [p.id, p.keep, p.label]), S.state.settings]);
  if (sig2 !== S.decisionSig) {
    S.decisionSig = sig2;
    if (S.tracks) { draw(); drawTimeline(); renderLists(); }
  }
}

function jobFor(kind, i) {
  return S.state.jobs.filter((j) => j.kind === kind && j.video === i).sort((a, b) => b.id - a.id)[0];
}

function fmtSize(n) { return n > 1e9 ? (n / 1e9).toFixed(2) + ' GB' : (n / 1e6).toFixed(0) + ' MB'; }

function renderClips() {
  const ul = $('#clips');
  ul.replaceChildren(...S.state.videos.map((v) => {
    const aj = jobFor('analyze', v.index), rj = jobFor('render', v.index);
    const running = [aj, rj].find((j) => j && ['running', 'queued', 'cancelling'].includes(j.state));
    let status = [];
    if (v.analyzed) status.push(el('span', { class: 'ok' }, `${v.meta.nframes} frames, ${v.meta.ntracks} tracks`));
    else status.push('not analyzed');
    if (v.rendered) status.push(' · ', el('span', { class: v.stale ? 'warn' : 'ok' }, v.stale ? 'render outdated' : 'rendered'));
    if (running) status.push(' · ', `${running.kind} ${running.state}`);
    const failed = [aj, rj].find((j) => j && j.state === 'failed');
    if (failed && !running) status.push(' · ', el('span', { class: 'warn' }, `${failed.kind} failed`));
    const li = el('li', { class: v.index === S.cur ? 'current' : '', onclick: () => openClip(v.index) },
      el('div', { class: 'name', title: v.name }, v.name),
      el('div', { class: 'status' }, status),
      el('div', { class: 'actions' },
        el('button', { class: 'small', title: v.analyzed ? 'Re-analyze (discards tracks; edits keyed on old tracks become meaningless)' : 'Analyze',
          onclick: (e) => { e.stopPropagation(); analyze([v.index], v.analyzed); } }, v.analyzed ? '↻' : 'Analyze'),
        v.analyzed ? el('button', { class: 'small', title: 'Render this clip', onclick: (e) => { e.stopPropagation(); render([v.index]); } }, 'Render') : null,
        v.rendered ? el('a', { href: `/media/output/${v.index}`, target: '_blank', title: 'Play rendered output', onclick: (e) => e.stopPropagation() }, '▶') : null,
        v.rendered ? el('a', { href: `/media/output/${v.index}?download=1`, title: `Download ${v.output_name} (${fmtSize(v.output_size)})`, onclick: (e) => e.stopPropagation() }, '⬇') : null,
      ),
      running && running.total ? el('div', { class: 'bar' }, el('div', { style: `width:${(100 * running.progress / running.total).toFixed(1)}%` })) : null,
    );
    return li;
  }));
}

function renderPeople() {
  const box = $('#people');
  const here = new Set();
  if (S.tracks) S.tracks.tracks.forEach((t) => t.person && here.add(t.person));
  const perClip = $('#people-scope').value === 'clip' && S.tracks && S.edits;
  $('#people-hint').textContent = perClip
    ? `click a face to keep it visible in clip ${S.tracks.key}`
    : 'click a face to keep it visible in all clips';
  let people = [...S.state.people];
  if (perClip) people = people.filter((p) => here.has(p.id));
  people.sort((a, b) => (here.has(b.id) - here.has(a.id)) || (b.frames - a.frames));
  if (!people.length) {
    box.replaceChildren(el('div', { class: 'muted small', style: 'grid-column: 1 / -1' }, perClip
      ? 'No recognized people in this clip. Small or blurry faces are only listed as tracks.'
      : 'No people yet. They appear once clips are analyzed (faces need to be large and sharp enough to be recognized).'));
    return;
  }
  box.replaceChildren(...people.map((p) => {
    const kHere = perClip && keptHere(p.id);
    const kept = p.keep || kHere;
    const badge = p.keep ? 'KEEP ALL' : kHere ? 'KEEP' : 'BLUR';
    const action = perClip
      ? (p.keep ? 'anonymize in all clips' : kHere ? `anonymize in clip ${S.tracks.key}` : `keep visible in clip ${S.tracks.key}`)
      : (p.keep ? 'anonymize in all clips' : 'keep visible in all clips');
    return el('div', {
      class: `person ${kept ? 'keep' : ''} ${!perClip && here.has(p.id) ? 'here' : ''}`,
      title: `${p.id}${p.label ? ' (' + p.label + ')' : ''}\n${p.frames} frames in clips ${p.clips.join(', ')}\nClick: ${action}\nShift+click: rename`,
      onclick: async (e) => {
        if (e.shiftKey) {
          const label = prompt(`Label for ${p.id}`, p.label || '');
          if (label === null) return;
          await api('PUT', `/api/people/${p.id}`, { label });
          await refreshState();
        } else if (perClip && !p.keep) {
          toggleKeepHere(p.id);
        } else {
          await toggleKeepAll(p);
        }
      },
    },
    el('img', { src: `/media/thumb/${p.thumb}`, loading: 'lazy' }),
    el('span', { class: 'badge' }, badge),
    perClip ? el('button', {
      class: 'all small', title: p.keep ? 'Kept in all clips: click to stop' : 'Keep visible in all clips',
      onclick: (e) => { e.stopPropagation(); toggleKeepAll(p); },
    }, p.keep ? 'all ✓' : 'all') : null,
    el('div', { class: 'lbl' }, `${p.label || p.id} · ${p.clips.length} clip${p.clips.length > 1 ? 's' : ''}`));
  }));
}

function renderJobs() {
  const ul = $('#jobs');
  const jobs = [...S.state.jobs].sort((a, b) => b.id - a.id);
  if (!jobs.length) { ul.replaceChildren(el('li', { class: 'muted' }, 'none')); return; }
  ul.replaceChildren(...jobs.map((j) => {
    const name = S.state.videos[j.video].key;
    const pct = j.total ? ` ${(100 * j.progress / j.total).toFixed(0)}%` : '';
    let eta = '';
    if (j.state === 'running' && j.total && j.progress > 0) {
      const el_ = Date.now() / 1000 - j.started;
      eta = ` ~${Math.ceil(el_ / j.progress * (j.total - j.progress) / 60)} min left`;
    }
    return el('li', {},
      el('span', {}, `${j.kind} ${name}: ${j.state}${j.state === 'running' ? pct + eta : ''}`),
      ['queued', 'running'].includes(j.state) ? el('button', { class: 'small', onclick: async () => { await api('POST', `/api/jobs/${j.id}/cancel`, {}); refreshState(); } }, 'cancel') : null,
      j.state === 'failed' ? el('div', { class: 'failed' }, j.error) : null);
  }));
}

async function analyze(videos, force) {
  if (force && !confirm('Re-analyze? Tracks are rebuilt, so track decisions and splits of this clip will no longer match (manual boxes are kept).')) return;
  await api('POST', '/api/analyze', { videos, force: !!force });
  refreshState();
}

async function render(videos) {
  await saveEdits();
  await api('POST', '/api/render', { videos });
  refreshState();
}

// ---------- clip editor ----------
async function loadTracks(i, keepFrame) {
  const [tracks, edits] = await Promise.all([api('GET', `/api/videos/${i}/tracks`), api('GET', `/api/videos/${i}/edits`)]);
  if (i !== S.cur) return;
  S.tracks = tracks;
  if (!S.dirty) S.edits = edits;
  if (!keepFrame) S.frame = 0;
  renderPeople(); renderLists(); resize(); drawTimeline(); draw();
}

async function openClip(i) {
  if (S.cur !== null && S.cur !== i) await saveEdits();
  S.cur = i;
  S.sel = null;
  S.tracks = null;
  renderClips();
  const v = S.state.videos[i];
  if (!v.analyzed) {
    $('#editor').hidden = true;
    $('#empty').hidden = false;
    $('#empty').textContent = `${v.name} is not analyzed yet.`;
    return;
  }
  $('#empty').hidden = true;
  $('#editor').hidden = false;
  video.src = `/media/proxy/${i}?v=${encodeURIComponent(v.meta.nframes)}`;
  S.opening = true;
  try {
    await loadTracks(i);
  } finally {
    S.opening = false;
  }
  seek(0);
}

function fps() { return S.tracks.fps; }

function seek(f) {
  if (!S.tracks) return;
  f = Math.max(0, Math.min(S.tracks.nframes - 1, Math.round(f)));
  S.frame = f;
  video.currentTime = (f + 0.25) / fps();
  frameChanged();
}

function updateInfo() {
  if (!S.tracks) return;
  const f = S.frame, t = f / fps();
  const mm = Math.floor(t / 60), ss = (t % 60).toFixed(2).padStart(5, '0');
  $('#frame-info').textContent = `frame ${f} / ${S.tracks.nframes - 1} · ${mm}:${ss}`;
}

function onVideoFrame(now, md) {
  if (S.tracks) {
    S.frame = Math.min(S.tracks.nframes - 1, Math.floor(md.mediaTime * fps() + 0.05));
    frameChanged();
  }
  video.requestVideoFrameCallback(onVideoFrame);
}
if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onVideoFrame);
else video.addEventListener('timeupdate', () => { if (S.tracks) { S.frame = Math.floor(video.currentTime * fps() + 0.05); frameChanged(); } });
video.addEventListener('play', () => { $('#btn-play').textContent = '❚❚'; });
video.addEventListener('pause', () => { $('#btn-play').textContent = '▶'; });
video.addEventListener('loadedmetadata', resize);
window.addEventListener('resize', resize);

function resize() {
  if (!S.tracks || !video.videoWidth) return;
  const dpr = window.devicePixelRatio || 1;
  const w = video.clientWidth, h = video.clientHeight;
  overlay.style.width = w + 'px'; overlay.style.height = h + 'px';
  overlay.style.left = video.offsetLeft + 'px'; overlay.style.top = video.offsetTop + 'px';
  overlay.width = Math.round(w * dpr); overlay.height = Math.round(h * dpr);
  octx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawTimeline(); draw();
}
new ResizeObserver(resize).observe($('#stage'));

// source px <-> overlay css px
function scale() { return video.clientWidth / S.tracks.width; }

function scaledBox(b, s) {
  const [x1, y1, x2, y2] = b;
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, hw = (x2 - x1) / 2 * s, hh = (y2 - y1) / 2 * s;
  return [cx - hw, cy - hh, cx + hw, cy + hh];
}

function itemsAt(f) {
  // everything drawn at frame f: [{kind, t?, m?, seg?, box (source px), state, forced}]
  const items = [];
  const showNoise = $('#chk-noise').checked;
  for (const t of S.tracks.tracks) {
    if (f < t.start || f > t.end) continue;
    const seg = segOf(t, f);
    const { state, forced } = segState(t, seg);
    if (state === 'noise' && !showNoise && !(S.sel && S.sel.kind === 'track' && S.sel.id === t.id)) continue;
    items.push({ kind: 'track', t, seg, box: interp(t.boxes, f), state, forced });
  }
  for (const m of S.edits.manual) {
    if (f < m.start || f > m.end) continue;
    items.push({ kind: 'manual', m, box: interp(m.kf, f), state: 'manual', forced: true });
  }
  return items;
}

function isSelected(it) {
  if (!S.sel) return false;
  if (it.kind === 'manual') return S.sel.kind === 'manual' && S.sel.id === it.m.id;
  return S.sel.kind === 'track' && S.sel.id === it.t.id;
}

function draw() {
  if (!S.tracks || !overlay.width) return;
  const w = video.clientWidth, h = video.clientHeight;
  octx.clearRect(0, 0, w, h);
  const s = scale();
  const items = itemsAt(S.frame);
  const sim = $('#chk-sim').checked, boxes = $('#chk-boxes').checked;
  const st = settings();

  if (sim) {
    for (const it of items) {
      if (it.state !== 'blur' && it.state !== 'manual') continue;
      const b = it.kind === 'manual' ? it.box : scaledBox(it.box, st.mask_scale);
      const [x1, y1, x2, y2] = b.map((v) => v * s);
      if (x2 - x1 < 1 || y2 - y1 < 1) continue;
      octx.save();
      octx.beginPath();
      if (st.ellipse) octx.ellipse((x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2, 0, 0, Math.PI * 2);
      else octx.rect(x1, y1, x2 - x1, y2 - y1);
      octx.clip();
      if (st.replacewith === 'solid') {
        octx.fillStyle = '#000'; octx.fillRect(x1, y1, x2 - x1, y2 - y1);
      } else {
        octx.filter = `blur(${Math.max(3, Math.min(x2 - x1, y2 - y1) / 5)}px)`;
        octx.drawImage(video, 0, 0, w, h);
      }
      octx.restore();
    }
  }

  if (boxes) {
    for (const it of items) {
      const [x1, y1, x2, y2] = it.box.map((v) => v * s);
      const sel = isSelected(it);
      octx.save();
      octx.strokeStyle = COLORS[it.state];
      octx.lineWidth = sel ? 3 : 1.5;
      if (it.state === 'drop' || it.state === 'noise') octx.setLineDash([4, 3]);
      octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      octx.setLineDash([]);
      if (!sel && y2 - y1 < 14 && it.kind !== 'manual') { octx.restore(); continue; }
      const label = it.kind === 'manual'
        ? `M${it.m.id}${it.m.kf.some((k) => k[0] === S.frame) ? ' ◆' : ''}`
        : `T${it.t.id}${it.seg ? '.' + it.seg : ''}${it.t.person ? ' ' + it.t.person : ''}${it.forced ? '*' : ''}`;
      octx.font = '11px system-ui, sans-serif';
      const tw = octx.measureText(label).width + 6;
      octx.fillStyle = COLORS[it.state];
      octx.fillRect(x1, Math.max(0, y1 - 14), tw, 14);
      octx.fillStyle = it.state === 'blur' ? '#fff' : '#000';
      octx.fillText(label, x1 + 3, Math.max(11, y1 - 3));
      octx.restore();
    }
  }

  if (S.drag && S.drag.moved) {
    const { x0, y0, x1, y1 } = S.drag;
    octx.save();
    octx.strokeStyle = '#fff'; octx.setLineDash([5, 4]); octx.lineWidth = 1.5;
    octx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
    octx.restore();
  }
}

// ---------- timeline ----------
// Items that do not overlap in time share a lane, so the height follows concurrent faces, not the total.
function timelineLanes(w) {
  const n = S.tracks.nframes;
  const gap = Math.ceil(4 * n / Math.max(1, w));  // keep ~4px between items of a lane
  const pack = (items) => {
    const lanes = [], ends = [];
    items.sort((a, b) => a.start - b.start || b.end - a.end);
    for (const it of items) {
      let k = ends.findIndex((e) => e + gap < it.start);
      if (k < 0) { k = lanes.length; lanes.push([]); ends.push(-Infinity); }
      lanes[k].push(it); ends[k] = it.end;
    }
    return lanes;
  };
  return [
    ...pack(S.edits.manual.map((m) => ({ kind: 'manual', m, start: m.start, end: m.end }))),
    ...pack(visibleTracks().map((t) => ({ kind: 'track', t, start: t.start, end: t.end }))),
  ];
}

function drawTimeline() {
  if (!S.tracks) return;
  const dpr = window.devicePixelRatio || 1;
  const w = timeline.parentElement.clientWidth;
  const lanes = timelineLanes(w);
  S.lanes = lanes;
  const h = Math.max(30, lanes.length * ROW_H + 14);
  if (timeline.width !== Math.round(w * dpr) || timeline.height !== Math.round(h * dpr)) {
    timeline.width = Math.round(w * dpr); timeline.height = Math.round(h * dpr);
    timeline.style.height = h + 'px';
  }
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  tctx.fillStyle = '#101215'; tctx.fillRect(0, 0, w, h);
  const n = S.tracks.nframes, fx = (f) => f / n * w;
  // seconds grid
  tctx.fillStyle = '#23272d';
  for (let sec = 0; sec * fps() < n; sec += 5) tctx.fillRect(fx(sec * fps()), 0, 1, h);
  lanes.forEach((lane, k) => {
    const y = 12 + k * ROW_H;
    for (const r of lane) {
      const sel = S.sel && ((r.kind === 'manual' && S.sel.kind === 'manual' && S.sel.id === r.m.id) ||
        (r.kind === 'track' && S.sel.kind === 'track' && S.sel.id === r.t.id));
      if (r.kind === 'manual') {
        tctx.fillStyle = COLORS.manual;
        tctx.fillRect(fx(r.m.start), y, Math.max(2, fx(r.m.end + 1) - fx(r.m.start)), ROW_H - 2);
        tctx.fillStyle = '#fff';
        for (const kf of r.m.kf) tctx.fillRect(fx(kf[0]), y, 2, ROW_H - 2);
      } else {
        const sp = splitsOf(r.t);
        for (let seg = 0; seg <= sp.length; seg++) {
          const [a, b] = segBounds(r.t, seg);
          tctx.fillStyle = COLORS[segState(r.t, seg).state];
          tctx.fillRect(fx(a), y, Math.max(2, fx(b + 1) - fx(a)), ROW_H - 2);
        }
      }
      if (sel) {
        tctx.strokeStyle = '#fff'; tctx.lineWidth = 1;
        tctx.strokeRect(fx(r.start) - 1, y - 1, Math.max(4, fx(r.end + 1) - fx(r.start)) + 2, ROW_H);
      }
    }
  });
  tctx.fillStyle = '#fff';
  tctx.fillRect(fx(S.frame), 0, 2, h);
  tctx.fillStyle = '#8b929b'; tctx.font = '10px system-ui';
  for (let sec = 0; sec * fps() < n; sec += 10) tctx.fillText(`${sec}s`, fx(sec * fps()) + 2, 9);
}

timeline.addEventListener('mousedown', (e) => {
  const scrub = (ev) => {
    const r = timeline.getBoundingClientRect();
    seek((ev.clientX - r.left) / r.width * S.tracks.nframes);
  };
  const r = timeline.getBoundingClientRect();
  const k = Math.floor((e.clientY - r.top - 12) / ROW_H);
  if (S.lanes && k >= 0 && k < S.lanes.length) {
    const f = (e.clientX - r.left) / r.width * S.tracks.nframes;
    const tol = 4 * S.tracks.nframes / r.width;
    const row = S.lanes[k].find((it) => f >= it.start - tol && f <= it.end + 1 + tol);
    if (row) {
      S.sel = row.kind === 'manual' ? { kind: 'manual', id: row.m.id } : { kind: 'track', id: row.t.id };
      renderLists();
    }
  }
  scrub(e);
  const move = (ev) => scrub(ev);
  const up = () => { window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up); };
  window.addEventListener('mousemove', move);
  window.addEventListener('mouseup', up);
});

// ---------- overlay interaction ----------
function evPos(e) {
  const r = overlay.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function hitTest(x, y) {
  const s = scale();
  const hits = itemsAt(S.frame).filter((it) => {
    const [x1, y1, x2, y2] = it.box.map((v) => v * s);
    return x >= x1 && x <= x2 && y >= y1 && y <= y2;
  });
  hits.sort((a, b) => (a.kind === 'manual' ? 0 : 1) - (b.kind === 'manual' ? 0 : 1) ||
    ((a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1])));
  return hits[0];
}

overlay.addEventListener('mousedown', (e) => {
  if (!S.tracks || e.button !== 0) return;
  video.pause();
  const [x, y] = evPos(e);
  S.drag = { x0: x, y0: y, x1: x, y1: y, moved: false };
  const move = (ev) => {
    const [mx, my] = evPos(ev);
    S.drag.x1 = mx; S.drag.y1 = my;
    if (Math.abs(mx - S.drag.x0) + Math.abs(my - S.drag.y0) > 6) S.drag.moved = true;
    draw();
  };
  const up = () => {
    window.removeEventListener('mousemove', move);
    window.removeEventListener('mouseup', up);
    const d = S.drag;
    S.drag = null;
    if (d.moved) finishDraw(d); else clickAt(d.x0, d.y0);
  };
  window.addEventListener('mousemove', move);
  window.addEventListener('mouseup', up);
});

const CYCLE = { blur: 'keep', keep: 'drop', drop: 'blur', noise: 'blur' };

function clickAt(x, y) {
  const hit = hitTest(x, y);
  if (!hit) { S.sel = null; renderLists(); draw(); drawTimeline(); return; }
  if (hit.kind === 'manual') {
    S.sel = { kind: 'manual', id: hit.m.id };
    renderLists(); draw(); drawTimeline();
    return;
  }
  S.sel = { kind: 'track', id: hit.t.id };
  setOverride(hit.t, hit.seg, CYCLE[hit.state]);
}

function finishDraw(d) {
  const s = scale();
  const W = S.tracks.width, H = S.tracks.height;
  const box = [
    Math.max(0, Math.min(d.x0, d.x1) / s), Math.max(0, Math.min(d.y0, d.y1) / s),
    Math.min(W, Math.max(d.x0, d.x1) / s), Math.min(H, Math.max(d.y0, d.y1) / s),
  ].map((v) => Math.round(v));
  if (box[2] - box[0] < 8 || box[3] - box[1] < 8) return;
  const f = S.frame;
  const selM = S.sel && S.sel.kind === 'manual' && manualById(S.sel.id);
  if (selM) {
    selM.kf = selM.kf.filter((k) => k[0] !== f);
    selM.kf.push([f, ...box]);
    selM.kf.sort((a, b) => a[0] - b[0]);
    selM.start = Math.min(selM.start, f);
    selM.end = Math.max(selM.end, f);
  } else {
    const id = 1 + Math.max(0, ...S.edits.manual.map((m) => m.id));
    S.edits.manual.push({ id, start: f, end: Math.min(S.tracks.nframes - 1, f + Math.round(fps()) - 1), kf: [[f, ...box]] });
    S.sel = { kind: 'manual', id };
  }
  changed();
}

// ---------- right panel ----------
function thumbFor(t) {
  return t.thumb !== false ? el('img', { src: `/media/thumb/${S.tracks.key}_t${t.id}.jpg`, loading: 'lazy' }) : el('div', { class: 'noimg' });
}

function stateChip(state, forced) {
  return el('span', { class: `chip ${state} ${forced ? 'forced' : ''}`, title: forced ? 'set by you' : 'automatic' }, state);
}

function fmtF(f) { return `${f} (${(f / fps()).toFixed(2)}s)`; }

function renderSelection() {
  const box = $('#selection');
  if (!S.sel || !S.tracks) { box.replaceChildren(); return; }
  if (S.sel.kind === 'track') {
    const t = S.tracks.tracks.find((x) => x.id === S.sel.id);
    if (!t) { box.replaceChildren(); return; }
    const sp = splitsOf(t);
    const segs = [];
    for (let seg = 0; seg <= sp.length; seg++) {
      const [a, b] = segBounds(t, seg);
      const { state, forced } = segState(t, seg);
      segs.push(el('div', { class: 'seg' },
        el('div', {}, sp.length ? `Segment ${seg}: ` : 'Frames ', `${a}–${b}`, ' ', stateChip(state, forced)),
        el('div', { class: 'state-buttons' },
          ['keep', 'blur', 'drop'].map((st) => el('button', { class: `small ${forced && state === st ? 'on' : ''}`, onclick: () => setOverride(t, seg, st) }, st)),
          el('button', { class: `small ${!forced ? 'on' : ''}`, title: `automatic: ${autoState(t)}`, onclick: () => setOverride(t, seg, null) }, 'auto'),
          el('button', { class: 'small', onclick: () => seek(a) }, 'go'),
          seg > 0 ? el('button', { class: 'small', title: 'Remove this split (merge with previous segment)', onclick: () => {
            const all = S.edits.splits[String(t.id)].filter((f) => f !== a);
            if (all.length) S.edits.splits[String(t.id)] = all; else delete S.edits.splits[String(t.id)];
            delete S.edits.overrides[`${t.id}.${sp.length}`];
            changed();
          } }, 'unsplit') : null)));
    }
    box.replaceChildren(
      el('h2', {}, `Track T${t.id}`),
      el('div', { class: 'sel-head' }, thumbFor(t),
        el('div', {},
          el('div', {}, `Person: ${personName(t.person)}`),
          el('div', { class: 'muted small' }, `${t.n} detections, best score ${t.max_score.toFixed(2)}`),
          el('div', { class: 'muted small' }, `frames ${fmtF(t.start)} → ${fmtF(t.end)}`))),
      ...segs,
      el('button', { class: 'small', title: 'S', onclick: () => splitSelected() }, `Split at frame ${S.frame}`),
      t.person ? el('div', { class: 'state-buttons' },
        el('button', { class: 'small', onclick: () => toggleKeepHere(t.person) },
          keptHere(t.person) ? `Anonymize ${t.person} in this clip` : `Keep ${t.person} in this clip`),
        el('button', { class: 'small', onclick: () => toggleKeepAll(peopleById()[t.person]) },
          peopleById()[t.person] && peopleById()[t.person].keep ? `Anonymize ${t.person} in all clips` : `Keep ${t.person} in all clips`)) : null,
    );
  } else {
    const m = manualById(S.sel.id);
    if (!m) { box.replaceChildren(); return; }
    box.replaceChildren(
      el('h2', {}, `Manual box M${m.id}`),
      el('div', {}, `frames ${fmtF(m.start)} → ${fmtF(m.end)}`),
      el('div', { class: 'muted small' }, `${m.kf.length} keyframe${m.kf.length > 1 ? 's' : ''}: ${m.kf.map((k) => k[0]).join(', ')}`),
      el('div', { class: 'state-buttons' },
        el('button', { class: 'small', title: '[', onclick: () => { m.start = Math.min(S.frame, m.end); changed(); } }, 'start here'),
        el('button', { class: 'small', title: ']', onclick: () => { m.end = Math.max(S.frame, m.start); changed(); } }, 'end here'),
        el('button', { class: 'small', onclick: () => seek(m.start) }, 'go to start'),
        el('button', { class: 'small', onclick: () => seek(m.end) }, 'go to end'),
        el('button', { class: 'small', title: 'Del', onclick: () => deleteManual(m, true) }, 'delete box')),
      el('p', { class: 'muted small' }, 'Drag on the video to set a keyframe at the current frame. Esc deselects, so the next drag creates a new box.'),
    );
  }
}

function renderLists() {
  if (!S.tracks) return;
  renderSelection();
  const ml = $('#manual-list');
  ml.replaceChildren(...S.edits.manual.map((m) => el('li', {
    class: S.sel && S.sel.kind === 'manual' && S.sel.id === m.id ? 'sel' : '',
    onclick: () => { S.sel = { kind: 'manual', id: m.id }; seek(Math.max(m.start, Math.min(S.frame, m.end))); renderLists(); },
  }, stateChip('manual'), el('span', {}, `M${m.id}: ${m.start}–${m.end}`), el('span', { class: 'muted small' }, `${m.kf.length} kf`))));
  if (!S.edits.manual.length) ml.replaceChildren(el('li', { class: 'muted small', style: 'display:block' }, 'Drag a rectangle on the video to add one.'));

  const all = visibleTracks();
  const atFrame = $('#track-filter').value === 'frame';
  const tracks = atFrame ? all.filter((t) => S.frame >= t.start && S.frame <= t.end) : all;
  S.listSig = listSig();
  $('#track-count').textContent = atFrame ? `${tracks.length} at this frame` : `${tracks.length} shown / ${S.tracks.tracks.length}`;
  const tl = $('#track-list');
  tl.replaceChildren(...tracks.map((t) => {
    const sp = splitsOf(t);
    const states = [];
    for (let seg = 0; seg <= sp.length; seg++) { const s = segState(t, seg); states.push(stateChip(s.state, s.forced)); }
    return el('li', {
      class: S.sel && S.sel.kind === 'track' && S.sel.id === t.id ? 'sel' : '',
      onclick: () => { S.sel = { kind: 'track', id: t.id }; if (S.frame < t.start || S.frame > t.end) seek(t.start); renderLists(); draw(); drawTimeline(); },
    }, thumbFor(t),
    el('div', {}, el('div', {}, `T${t.id} · ${personName(t.person)}`),
      el('div', { class: 'muted small' }, `${(t.start / fps()).toFixed(1)}s–${(t.end / fps()).toFixed(1)}s · score ${t.max_score.toFixed(2)}`)),
    el('div', {}, states));
  }));
}

function listSig() {
  if ($('#track-filter').value !== 'frame') return 'all';
  return S.tracks.tracks.filter((t) => S.frame >= t.start && S.frame <= t.end).map((t) => t.id).join(',');
}

function frameChanged() {
  draw(); drawTimeline(); updateInfo();
  if (S.listSig !== listSig()) renderLists();
}

function splitSelected() {
  if (!S.sel || S.sel.kind !== 'track') return;
  const t = S.tracks.tracks.find((x) => x.id === S.sel.id);
  const f = S.frame;
  if (f <= t.start || f > t.end) { alert('Move to a frame inside the track (after its first frame) to split it.'); return; }
  const key = String(t.id);
  const old = splitsOf(t);
  if (old.includes(f)) return;
  // Segment indices after the new split shift by one: move overrides accordingly
  const segAt = segOf(t, f);
  const ov = {};
  for (let seg = old.length; seg >= 0; seg--) {
    const v = S.edits.overrides[`${t.id}.${seg}`];
    delete S.edits.overrides[`${t.id}.${seg}`];
    if (v === undefined) continue;
    if (seg < segAt) ov[seg] = v;
    else if (seg === segAt) { ov[seg] = v; ov[seg + 1] = v; }
    else ov[seg + 1] = v;
  }
  for (const [seg, v] of Object.entries(ov)) S.edits.overrides[`${t.id}.${seg}`] = v;
  S.edits.splits[key] = [...old, f].sort((a, b) => a - b);
  changed();
}

function deleteManual(m, whole) {
  if (!whole && m.kf.length > 1 && m.kf.some((k) => k[0] === S.frame)) {
    m.kf = m.kf.filter((k) => k[0] !== S.frame);
  } else {
    S.edits.manual = S.edits.manual.filter((x) => x !== m);
    S.sel = null;
  }
  changed();
}

// ---------- preview ----------
function openPreview() {
  if (!S.tracks) return;
  const f = S.frame;
  const base = `/api/videos/${S.cur}/preview?frame=${f}&annotate=1`;
  $('#modal-title').textContent = `${S.tracks.video} · frame ${f} · real filter on the source (kept faces outlined in green)`;
  $('#modal-full').href = base + '&width=0';
  const content = $('#modal-content');
  content.replaceChildren(el('div', { class: 'loading muted' }, 'Rendering frame…'));
  $('#modal').hidden = false;
  saveEdits().then(() => {
    const img = el('img', { src: base + '&width=1440&t=' + Date.now() });
    img.onload = () => content.replaceChildren(img);
    img.onerror = () => content.replaceChildren(el('div', { class: 'loading' }, 'Preview failed'));
  });
}
$('#modal-close').onclick = () => { $('#modal').hidden = true; };
$('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') $('#modal').hidden = true; });

// ---------- controls ----------
$('#btn-play').onclick = () => (video.paused ? video.play() : video.pause());
document.querySelectorAll('[data-step]').forEach((b) => { b.onclick = () => { video.pause(); seek(S.frame + Number(b.dataset.step)); }; });
for (const id of ['#chk-sim', '#chk-boxes']) $(id).onchange = draw;
$('#chk-noise').onchange = () => { draw(); drawTimeline(); renderLists(); };
$('#track-filter').onchange = () => renderLists();
$('#people-scope').onchange = () => renderPeople();
$('#chk-sound').onchange = (e) => { video.muted = !e.target.checked; };
$('#btn-preview').onclick = openPreview;
$('#btn-analyze-all').onclick = () => analyze('all', false);
$('#btn-render-all').onclick = () => {
  const n = S.state.videos.filter((v) => v.analyzed).length;
  if (!n) { alert('Nothing analyzed yet.'); return; }
  if (confirm(`Render ${n} analyzed clip(s) with the current decisions? Existing outputs are replaced.`)) render('all');
};
$('#btn-recluster').onclick = async () => { await api('POST', '/api/cluster', {}); refreshState(); };
$('#btn-clear-jobs').onclick = async () => { await api('POST', '/api/jobs/clear', {}); refreshState(); };
$('#btn-help').onclick = () => $('#help').showModal();

const settingsForm = $('#settings form');
$('#btn-settings').onclick = () => {
  const st = settings();
  for (const [k, v] of Object.entries(st)) {
    const input = settingsForm.elements[k];
    if (!input) continue;
    if (input.type === 'checkbox') input.checked = !!v; else input.value = v;
  }
  $('#settings').showModal();
};
$('#settings').addEventListener('close', async () => {
  if ($('#settings').returnValue !== 'save') return;
  const body = {};
  for (const k of Object.keys(S.state.default_settings)) {
    const input = settingsForm.elements[k];
    if (!input) continue;
    body[k] = input.type === 'checkbox' ? input.checked : (input.type === 'number' ? Number(input.value) : input.value);
  }
  S.state.settings = await api('PUT', '/api/settings', body);
  draw(); drawTimeline(); renderLists(); refreshState();
});

document.addEventListener('keydown', (e) => {
  if (!S.tracks || e.target.closest('input, select, textarea, dialog')) return;
  const selT = S.sel && S.sel.kind === 'track' && S.tracks.tracks.find((t) => t.id === S.sel.id);
  const selM = S.sel && S.sel.kind === 'manual' && manualById(S.sel.id);
  const k = e.key;
  if (k === ' ') { e.preventDefault(); video.paused ? video.play() : video.pause(); }
  else if (k === 'ArrowLeft' || k === 'ArrowRight') {
    e.preventDefault(); video.pause();
    seek(S.frame + (k === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1));
  } else if (k === 'Escape') { S.sel = null; $('#modal').hidden = true; renderLists(); draw(); drawTimeline(); }
  else if (selT && 'kbda'.includes(k.toLowerCase()) && k.length === 1 && !e.ctrlKey && !e.metaKey) {
    const st = { k: 'keep', b: 'blur', d: 'drop', a: null }[k.toLowerCase()];
    setOverride(selT, segOf(selT, Math.max(selT.start, Math.min(S.frame, selT.end))), st);
  } else if ((k === 's' || k === 'S') && selT) splitSelected();
  else if (k === '[' && selM) { selM.start = Math.min(S.frame, selM.end); changed(); }
  else if (k === ']' && selM) { selM.end = Math.max(S.frame, selM.start); changed(); }
  else if ((k === 'Delete' || k === 'Backspace') && selM) { e.preventDefault(); deleteManual(selM, false); }
  else if (k === 'p' || k === 'P') openPreview();
  else if (k === 'n' || k === 'N') {
    const starts = [...new Set(visibleTracks().map((t) => t.start))].sort((a, b) => a - b);
    const f = e.shiftKey ? starts.filter((s) => s < S.frame).pop() : starts.find((s) => s > S.frame);
    if (f !== undefined) { video.pause(); seek(f); }
  }
});

window.addEventListener('beforeunload', (e) => { if (S.dirty) { saveEdits(); e.preventDefault(); } });

// Deep link: #<clip index>@<frame>
function updateHash() {
  if (S.cur !== null) history.replaceState(null, '', `#${S.cur}@${S.frame}`);
}
setInterval(updateHash, 1000);

(async () => {
  await refreshState();
  const m = location.hash.match(/^#(\d+)(?:@(\d+))?$/);
  if (m && S.state && S.state.videos[Number(m[1])]) {
    await openClip(Number(m[1]));
    if (m[2]) seek(Number(m[2]));
  }
  setInterval(refreshState, 2500);
})();
