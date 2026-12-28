import { previewGridReconstruct } from './grid.js';

const $ = id => document.getElementById(id);

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  step: 1,
  image: null,        // HTMLImageElement
  imageDataUrl: null, // data:image/...
  imageName: '',
  boxes: [],          // [{ id, x, y, w, h, label, include, strokes: [[[x,y],...]], baseline: null|number }]
  selectedBoxId: null,
  nextBoxId: 1,

  // Step 3 tracing state
  traceWordIdx: 0,
  overlayOpacity: 0.38,
  showBaseline: true,
  stylusOnly: false,
  activeStroke: null, // in page coordinates
  activePointerId: null,
  traceHover: null,   // { cx, cy, down, pointerType, pressure }
  draggingBaseline: false,
  cropTransform: null, // { scale, offsetX, offsetY, box }
  replayTimer: null,

  // Step 4 fitting & generation state
  fittedHand: null,   // { handId, name, style, temperature, losses, elapsedSec, npyBase64, words }
  featuredWriters: [],
  inkColor: '#1a237e',
  lastGen: null,      // { strokes, svg, bounds, wordCount }
  genAnimFrame: null,
};

let toastTimer = null;
function showToast(message, isError = false) {
  const el = $('toast');
  el.textContent = message;
  el.classList.toggle('error', isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 3500);
}

// ---------------------------------------------------------------------------
// Backend status initialization
// ---------------------------------------------------------------------------
async function initStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Status error');
    const badge = $('model-badge');
    badge.textContent = `PenGPT Ready · ${data.writersCount.toLocaleString()} writers · grid ${data.grid}`;
    badge.classList.add('ready');
    state.featuredWriters = data.featuredWriters || [];
    refreshWriterDropdown();
  } catch (err) {
    $('model-badge').textContent = 'Backend offline';
    showToast(`Could not connect to PenGPT backend: ${err.message}`, true);
  }
}

function refreshWriterDropdown() {
  const sel = $('writer-source-select');
  const prev = sel.value;
  sel.innerHTML = '';
  if (state.fittedHand) {
    sel.add(new Option(`★ ${state.fittedHand.name} (fitted)`, 'fitted'));
  } else {
    sel.add(new Option('My Fitted Hand (fit first)', 'fitted'));
  }
  for (const w of state.featuredWriters) {
    sel.add(new Option(`Built-in: ${w}`, `builtin:${w}`));
  }
  if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  else if (state.fittedHand) sel.value = 'fitted';
}

// ---------------------------------------------------------------------------
// Step Navigation
// ---------------------------------------------------------------------------
function selectedLabeledBoxes() {
  return state.boxes.filter(b => b.include && b.label.trim().length > 0);
}

function tracedBoxes() {
  return selectedLabeledBoxes().filter(b => b.strokes && b.strokes.length > 0);
}

function updateStepper() {
  const hasImage = Boolean(state.image);
  const labeled = selectedLabeledBoxes();
  const traced = tracedBoxes();

  $('step2-sub').textContent = `${labeled.length} labeled`;
  $('step3-sub').textContent = `${traced.length} / ${labeled.length} traced`;
  $('step4-sub').textContent = state.fittedHand ? `Fitted (${state.fittedHand.temperature.toFixed(2)})` : 'PenGPT hand';

  const tabs = document.querySelectorAll('.step-tab');
  tabs.forEach(tab => {
    const n = Number(tab.dataset.step);
    tab.classList.toggle('active', n === state.step);
    let enabled = n === 1
      || (n === 2 && hasImage)
      || (n === 3 && labeled.length > 0)
      || (n === 4 && traced.length > 0);
    tab.disabled = !enabled;
    const done = (n === 1 && hasImage)
      || (n === 2 && labeled.length > 0 && state.step > 2)
      || (n === 3 && traced.length > 0 && state.step > 3)
      || (n === 4 && Boolean(state.fittedHand));
    tab.classList.toggle('done', done);
  });

  $('go-step-3-btn').disabled = labeled.length === 0;
  $('go-step-4-btn').disabled = traced.length === 0;
}

function goToStep(stepNum) {
  state.step = stepNum;
  for (let i = 1; i <= 4; i++) {
    $(`step-${i}`).hidden = i !== stepNum;
  }
  updateStepper();
  if (stepNum === 2) {
    renderBboxCanvas();
    renderBoxList();
  } else if (stepNum === 3) {
    const list = selectedLabeledBoxes();
    if (state.traceWordIdx >= list.length) state.traceWordIdx = Math.max(0, list.length - 1);
    renderTraceQueue();
    loadActiveTraceWord();
  } else if (stepNum === 4) {
    renderTracedSummary();
    refreshWriterDropdown();
  }
}

document.querySelectorAll('.step-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    if (!tab.disabled) goToStep(Number(tab.dataset.step));
  });
});

// ---------------------------------------------------------------------------
// STEP 1: Upload Page Image
// ---------------------------------------------------------------------------
function loadPageFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    showToast('Please choose an image file (PNG, JPG, or WebP).', true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const dataUrl = reader.result;
    const img = new Image();
    img.onload = () => {
      state.image = img;
      state.imageDataUrl = dataUrl;
      state.imageName = file.name;
      state.boxes = [];
      state.selectedBoxId = null;
      state.traceWordIdx = 0;
      state.fittedHand = null;

      $('upload-filename').textContent = file.name;
      $('upload-dims').textContent = `${img.naturalWidth} × ${img.naturalHeight} px · ${(file.size / 1024).toFixed(0)} KB`;
      $('upload-preview-img').src = dataUrl;
      $('dropzone').hidden = true;
      $('upload-preview-card').hidden = false;
      updateStepper();
      showToast(`Loaded "${file.name}" (${img.naturalWidth}×${img.naturalHeight})`);
    };
    img.onerror = () => showToast('Could not decode that image file.', true);
    img.src = dataUrl;
  };
  reader.readAsDataURL(file);
}

$('choose-file-btn').addEventListener('click', e => { e.stopPropagation(); $('page-input').click(); });
$('change-page-btn').addEventListener('click', () => $('page-input').click());
$('dropzone').addEventListener('click', () => $('page-input').click());
$('dropzone').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('page-input').click(); } });
$('page-input').addEventListener('change', e => {
  if (e.target.files?.[0]) loadPageFile(e.target.files[0]);
  e.target.value = '';
});
$('dropzone').addEventListener('dragover', e => { e.preventDefault(); $('dropzone').classList.add('dragover'); });
$('dropzone').addEventListener('dragleave', () => $('dropzone').classList.remove('dragover'));
$('dropzone').addEventListener('drop', e => {
  e.preventDefault();
  $('dropzone').classList.remove('dragover');
  if (e.dataTransfer.files?.[0]) loadPageFile(e.dataTransfer.files[0]);
});
$('go-step-2-btn').addEventListener('click', () => goToStep(2));

// ---------------------------------------------------------------------------
// STEP 2: Word Bounding Boxes & Labeling
// ---------------------------------------------------------------------------
const bboxCanvas = $('bbox-canvas');
const bboxCtx = bboxCanvas.getContext('2d');
let bboxScale = 1;
let bboxDrag = null; // { mode: 'draw'|'move'|'resize', boxId?, corner?, startImgX, startImgY, origBox?, curX?, curY? }
let bboxHover = null; // { x, y, down, pointerType }

function drawStylusCursor(ctx, cx, cy, down = false, pointerType = 'pen') {
  ctx.save();
  const r = down ? 5 : 9;
  // White contrast halo so cursor is visible on both dark ink and white paper
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  // Outer ring
  ctx.strokeStyle = down ? '#224db8' : '#1b2432';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  // Short crosshair ticks when hovering
  if (!down) {
    const t0 = r + 3;
    const t1 = r + 7;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx - t1, cy); ctx.lineTo(cx - t0, cy);
    ctx.moveTo(cx + t0, cy); ctx.lineTo(cx + t1, cy);
    ctx.moveTo(cx, cy - t1); ctx.lineTo(cx, cy - t0);
    ctx.moveTo(cx, cy + t0); ctx.lineTo(cx, cy + t1);
    ctx.stroke();

    ctx.strokeStyle = pointerType === 'pen' ? '#224db8' : '#1b2432';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx - t1, cy); ctx.lineTo(cx - t0, cy);
    ctx.moveTo(cx + t0, cy); ctx.lineTo(cx + t1, cy);
    ctx.moveTo(cx, cy - t1); ctx.lineTo(cx, cy - t0);
    ctx.moveTo(cx, cy + t0); ctx.lineTo(cx, cy + t1);
    ctx.stroke();
  }

  // Exact nib center dot
  ctx.fillStyle = down ? '#224db8' : '#e11d48';
  ctx.beginPath();
  ctx.arc(cx, cy, down ? 2.2 : 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function imageCoordsFromBboxEvent(e) {
  const rect = bboxCanvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (bboxCanvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (bboxCanvas.height / rect.height);
  return { x: cx / bboxScale, y: cy / bboxScale };
}

function hitTestBox(ix, iy) {
  const handleR = 10 / bboxScale;
  // First check handles of selected box
  const sel = state.boxes.find(b => b.id === state.selectedBoxId);
  if (sel) {
    const corners = [
      ['nw', sel.x, sel.y],
      ['ne', sel.x + sel.w, sel.y],
      ['sw', sel.x, sel.y + sel.h],
      ['se', sel.x + sel.w, sel.y + sel.h],
    ];
    for (const [corner, hx, hy] of corners) {
      if (Math.hypot(ix - hx, iy - hy) <= handleR) {
        return { type: 'resize', box: sel, corner };
      }
    }
  }
  // Next check inside boxes (topmost first)
  for (let i = state.boxes.length - 1; i >= 0; i--) {
    const b = state.boxes[i];
    if (ix >= b.x && ix <= b.x + b.w && iy >= b.y && iy <= b.y + b.h) {
      return { type: 'move', box: b };
    }
  }
  return null;
}

function renderBboxCanvas() {
  if (!state.image) return;
  const maxW = 940;
  bboxScale = Math.min(1, maxW / state.image.naturalWidth);
  const cw = Math.round(state.image.naturalWidth * bboxScale);
  const ch = Math.round(state.image.naturalHeight * bboxScale);
  if (bboxCanvas.width !== cw || bboxCanvas.height !== ch) {
    bboxCanvas.width = cw;
    bboxCanvas.height = ch;
  }

  bboxCtx.clearRect(0, 0, cw, ch);
  bboxCtx.drawImage(state.image, 0, 0, cw, ch);

  state.boxes.forEach((box, idx) => {
    const isSel = box.id === state.selectedBoxId;
    const labeled = box.label.trim().length > 0;
    const x = box.x * bboxScale;
    const y = box.y * bboxScale;
    const w = box.w * bboxScale;
    const h = box.h * bboxScale;

    let strokeColor = '#d97706'; // amber = unlabeled
    let fillColor = 'rgba(217, 119, 6, 0.10)';
    if (!box.include) {
      strokeColor = '#94a3b8';
      fillColor = 'rgba(148, 163, 184, 0.08)';
    } else if (isSel) {
      strokeColor = '#224db8';
      fillColor = 'rgba(34, 77, 184, 0.16)';
    } else if (labeled) {
      strokeColor = '#177245';
      fillColor = 'rgba(23, 114, 69, 0.11)';
    }

    bboxCtx.fillStyle = fillColor;
    bboxCtx.fillRect(x, y, w, h);
    bboxCtx.strokeStyle = strokeColor;
    bboxCtx.lineWidth = isSel ? 2.5 : 1.75;
    bboxCtx.strokeRect(x, y, w, h);

    // Pill tag above box
    const tag = labeled ? `#${idx + 1} ${box.label.trim()}` : `#${idx + 1}`;
    bboxCtx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
    const tw = bboxCtx.measureText(tag).width + 10;
    const th = 19;
    const ty = Math.max(0, y - th - 2);
    bboxCtx.fillStyle = strokeColor;
    bboxCtx.fillRect(x, ty, tw, th);
    bboxCtx.fillStyle = '#ffffff';
    bboxCtx.fillText(tag, x + 5, ty + 13);

    // Corner resize handles on selected box
    if (isSel) {
      bboxCtx.fillStyle = '#ffffff';
      bboxCtx.strokeStyle = '#224db8';
      bboxCtx.lineWidth = 2;
      for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
        bboxCtx.fillRect(hx - 4.5, hy - 4.5, 9, 9);
        bboxCtx.strokeRect(hx - 4.5, hy - 4.5, 9, 9);
      }
    }
  });

  // Active rubber-band draw rectangle
  if (bboxDrag && bboxDrag.mode === 'draw') {
    const rx = Math.min(bboxDrag.startImgX, bboxDrag.curX) * bboxScale;
    const ry = Math.min(bboxDrag.startImgY, bboxDrag.curY) * bboxScale;
    const rw = Math.abs(bboxDrag.curX - bboxDrag.startImgX) * bboxScale;
    const rh = Math.abs(bboxDrag.curY - bboxDrag.startImgY) * bboxScale;
    bboxCtx.fillStyle = 'rgba(34, 77, 184, 0.15)';
    bboxCtx.fillRect(rx, ry, rw, rh);
    bboxCtx.strokeStyle = '#224db8';
    bboxCtx.lineWidth = 2;
    bboxCtx.setLineDash([5, 4]);
    bboxCtx.strokeRect(rx, ry, rw, rh);
    bboxCtx.setLineDash([]);
  }

  if (bboxHover) {
    drawStylusCursor(bboxCtx, bboxHover.x * bboxScale, bboxHover.y * bboxScale, bboxHover.down, bboxHover.pointerType);
  }
}

function selectBox(boxId, focusInput = false) {
  state.selectedBoxId = boxId;
  const idx = state.boxes.findIndex(b => b.id === boxId);
  const box = state.boxes[idx] || null;
  const editor = $('selected-box-editor');
  if (box) {
    editor.hidden = false;
    $('box-editor-num').textContent = String(idx + 1);
    $('box-label-input').value = box.label;
    $('box-include-check').checked = box.include;
    if (focusInput) {
      $('box-label-input').focus();
      $('box-label-input').select();
    }
  } else {
    editor.hidden = true;
  }
  renderBboxCanvas();
  renderBoxList();
  updateStepper();
}

function renderBoxList() {
  const ul = $('word-box-list');
  ul.innerHTML = '';
  $('empty-boxes-hint').hidden = state.boxes.length > 0;
  const labeledCount = selectedLabeledBoxes().length;
  $('bbox-count-badge').textContent = `${state.boxes.length} boxes · ${labeledCount} ready`;

  state.boxes.forEach((box, idx) => {
    const li = document.createElement('li');
    li.className = 'word-item' + (box.id === state.selectedBoxId ? ' selected' : '');
    const main = document.createElement('div');
    main.className = 'word-item-main';
    const num = document.createElement('span');
    num.className = 'word-item-num';
    num.textContent = String(idx + 1);
    const lbl = document.createElement('span');
    lbl.className = 'word-item-label' + (box.label.trim() ? '' : ' unlabeled');
    lbl.textContent = box.label.trim() || 'Click to type word…';
    main.append(num, lbl);

    const status = document.createElement('span');
    if (!box.include) {
      status.className = 'badge subtle';
      status.textContent = 'skip';
    } else if (box.strokes.length) {
      status.className = 'badge done';
      status.textContent = 'traced';
    } else if (box.label.trim()) {
      status.className = 'badge';
      status.textContent = 'ready';
    } else {
      status.className = 'badge subtle';
      status.textContent = 'label';
    }
    li.append(main, status);
    li.addEventListener('click', () => selectBox(box.id, true));
    ul.append(li);
  });
}

bboxCanvas.addEventListener('pointerdown', e => {
  if (!state.image) return;
  e.preventDefault();
  bboxCanvas.setPointerCapture(e.pointerId);
  const { x, y } = imageCoordsFromBboxEvent(e);
  bboxHover = { x, y, down: true, pointerType: e.pointerType };
  const hit = hitTestBox(x, y);
  if (hit) {
    selectBox(hit.box.id, false);
    bboxDrag = {
      mode: hit.type,
      boxId: hit.box.id,
      corner: hit.corner,
      startImgX: x,
      startImgY: y,
      origBox: { ...hit.box },
    };
  } else {
    bboxDrag = { mode: 'draw', startImgX: x, startImgY: y, curX: x, curY: y };
  }
  renderBboxCanvas();
});

bboxCanvas.addEventListener('pointermove', e => {
  if (!state.image) return;
  const { x, y } = imageCoordsFromBboxEvent(e);
  bboxHover = { x, y, down: Boolean(bboxDrag), pointerType: e.pointerType };
  if (!bboxDrag) {
    renderBboxCanvas();
    return;
  }
  e.preventDefault();
  const clampX = v => Math.max(0, Math.min(state.image.naturalWidth, v));
  const clampY = v => Math.max(0, Math.min(state.image.naturalHeight, v));

  if (bboxDrag.mode === 'draw') {
    bboxDrag.curX = clampX(x);
    bboxDrag.curY = clampY(y);
  } else if (bboxDrag.mode === 'move') {
    const box = state.boxes.find(b => b.id === bboxDrag.boxId);
    if (box) {
      const dx = x - bboxDrag.startImgX;
      const dy = y - bboxDrag.startImgY;
      box.x = Math.max(0, Math.min(state.image.naturalWidth - box.w, bboxDrag.origBox.x + dx));
      box.y = Math.max(0, Math.min(state.image.naturalHeight - box.h, bboxDrag.origBox.y + dy));
    }
  } else if (bboxDrag.mode === 'resize') {
    const box = state.boxes.find(b => b.id === bboxDrag.boxId);
    if (box) {
      const o = bboxDrag.origBox;
      let x0 = o.x, y0 = o.y, x1 = o.x + o.w, y1 = o.y + o.h;
      const cx = clampX(x), cy = clampY(y);
      if (bboxDrag.corner.includes('w')) x0 = Math.min(cx, x1 - 12);
      if (bboxDrag.corner.includes('e')) x1 = Math.max(cx, x0 + 12);
      if (bboxDrag.corner.includes('n')) y0 = Math.min(cy, y1 - 12);
      if (bboxDrag.corner.includes('s')) y1 = Math.max(cy, y0 + 12);
      box.x = x0; box.y = y0; box.w = x1 - x0; box.h = y1 - y0;
    }
  }
  renderBboxCanvas();
});

bboxCanvas.addEventListener('pointerup', e => {
  if (bboxHover) {
    const { x, y } = imageCoordsFromBboxEvent(e);
    bboxHover = { x, y, down: false, pointerType: e.pointerType };
  }
  if (!bboxDrag) return;
  if (bboxDrag.mode === 'draw') {
    const x = Math.min(bboxDrag.startImgX, bboxDrag.curX);
    const y = Math.min(bboxDrag.startImgY, bboxDrag.curY);
    const w = Math.abs(bboxDrag.curX - bboxDrag.startImgX);
    const h = Math.abs(bboxDrag.curY - bboxDrag.startImgY);
    if (w >= 14 && h >= 10) {
      const newBox = {
        id: state.nextBoxId++,
        x, y, w, h,
        label: '',
        include: true,
        strokes: [],
        baseline: null,
      };
      state.boxes.push(newBox);
      bboxDrag = null;
      selectBox(newBox.id, true);
      return;
    }
  }
  bboxDrag = null;
  renderBboxCanvas();
});

bboxCanvas.addEventListener('pointerleave', () => {
  if (!bboxDrag) {
    bboxHover = null;
    renderBboxCanvas();
  }
});

$('box-label-input').addEventListener('input', e => {
  const box = state.boxes.find(b => b.id === state.selectedBoxId);
  if (!box) return;
  box.label = e.target.value;
  renderBboxCanvas();
  renderBoxList();
  updateStepper();
});

$('box-label-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') {
    e.preventDefault();
    const curIdx = state.boxes.findIndex(b => b.id === state.selectedBoxId);
    // Jump to next unlabeled box, or next box in list
    let next = state.boxes.slice(curIdx + 1).find(b => !b.label.trim());
    if (!next) next = state.boxes.find(b => !b.label.trim());
    if (!next && curIdx + 1 < state.boxes.length) next = state.boxes[curIdx + 1];
    if (next) selectBox(next.id, true);
  }
});

$('box-include-check').addEventListener('change', e => {
  const box = state.boxes.find(b => b.id === state.selectedBoxId);
  if (!box) return;
  box.include = e.target.checked;
  renderBboxCanvas();
  renderBoxList();
  updateStepper();
});

function deleteSelectedBox() {
  if (state.selectedBoxId == null) return;
  const idx = state.boxes.findIndex(b => b.id === state.selectedBoxId);
  if (idx < 0) return;
  state.boxes.splice(idx, 1);
  const next = state.boxes[Math.min(idx, state.boxes.length - 1)] || null;
  selectBox(next ? next.id : null, false);
}

$('box-delete-btn').addEventListener('click', deleteSelectedBox);
window.addEventListener('keydown', e => {
  if (state.step === 2 && (e.key === 'Delete' || e.key === 'Backspace')) {
    const tag = document.activeElement?.tagName;
    if (tag !== 'INPUT' && tag !== 'TEXTAREA') {
      e.preventDefault();
      deleteSelectedBox();
    }
  }
});

$('clear-boxes-btn').addEventListener('click', () => {
  state.boxes = [];
  selectBox(null, false);
});

$('auto-detect-btn').addEventListener('click', async () => {
  if (!state.imageDataUrl) return;
  const btn = $('auto-detect-btn');
  btn.disabled = true;
  btn.textContent = 'Detecting words…';
  try {
    const res = await fetch('/api/detect-words', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: state.imageDataUrl, maxBoxes: 36 }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Detection failed');
    state.boxes = (data.boxes || []).map(b => ({
      id: state.nextBoxId++,
      x: b.x, y: b.y, w: b.w, h: b.h,
      label: '',
      include: true,
      strokes: [],
      baseline: null,
    }));
    if (state.boxes.length) {
      selectBox(state.boxes[0].id, true);
      showToast(`Auto-detected ${state.boxes.length} word boxes in ${data.elapsedSec}s — type the words you want to trace.`);
    } else {
      selectBox(null, false);
      showToast('No word blobs auto-detected. Drag manually on the page to draw boxes around words.');
    }
  } catch (err) {
    showToast(`Auto-detect failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = '✨ Auto-Detect Words';
  }
});

$('go-step-3-btn').addEventListener('click', () => goToStep(3));

// ---------------------------------------------------------------------------
// STEP 3: Pen Tablet Word Tracing
// ---------------------------------------------------------------------------
const traceCanvas = $('trace-canvas');
const traceCtx = traceCanvas.getContext('2d');
const gridCanvas = $('grid-preview-canvas');
const gridCtx = gridCanvas.getContext('2d');

function activeTraceBox() {
  const list = selectedLabeledBoxes();
  return list[state.traceWordIdx] || null;
}

function renderTraceQueue() {
  const list = selectedLabeledBoxes();
  const tracedCount = list.filter(b => b.strokes.length > 0).length;
  $('trace-progress-badge').textContent = `${tracedCount} / ${list.length}`;

  const ul = $('trace-word-list');
  ul.innerHTML = '';
  list.forEach((box, idx) => {
    const li = document.createElement('li');
    li.className = 'word-item' + (idx === state.traceWordIdx ? ' selected' : '');
    const main = document.createElement('div');
    main.className = 'word-item-main';
    const num = document.createElement('span');
    num.className = 'word-item-num';
    num.textContent = String(idx + 1);
    const lbl = document.createElement('span');
    lbl.className = 'word-item-label';
    lbl.textContent = box.label.trim();
    main.append(num, lbl);

    const badge = document.createElement('span');
    if (box.strokes.length > 0) {
      badge.className = 'badge done';
      badge.textContent = '✓ traced';
    } else {
      badge.className = 'badge subtle';
      badge.textContent = 'todo';
    }
    li.append(main, badge);
    li.addEventListener('click', () => {
      state.traceWordIdx = idx;
      renderTraceQueue();
      loadActiveTraceWord();
    });
    ul.append(li);
  });
  updateStepper();
}

function computeCropTransform(box) {
  const cw = traceCanvas.width;
  const ch = traceCanvas.height;
  const padX = 72;
  const padY = 56;
  const scale = Math.min((cw - 2 * padX) / Math.max(box.w, 1), (ch - 2 * padY) / Math.max(box.h, 1));
  const drawW = box.w * scale;
  const drawH = box.h * scale;
  const offsetX = (cw - drawW) / 2 - box.x * scale;
  const offsetY = (ch - drawH) / 2 - box.y * scale;
  return { scale, offsetX, offsetY, box };
}

function pageToTraceCanvas(px, py, t = state.cropTransform) {
  return [px * t.scale + t.offsetX, py * t.scale + t.offsetY];
}

function traceCanvasToPage(cx, cy, t = state.cropTransform) {
  return [(cx - t.offsetX) / t.scale, (cy - t.offsetY) / t.scale];
}

function loadActiveTraceWord() {
  stopTraceReplay();
  const list = selectedLabeledBoxes();
  const box = list[state.traceWordIdx];
  if (!box) return;
  state.cropTransform = computeCropTransform(box);
  $('trace-index-label').textContent = `${state.traceWordIdx + 1} / ${list.length}`;
  $('trace-word-title').textContent = box.label.trim();
  $('trace-prev-btn').disabled = state.traceWordIdx === 0;
  $('trace-next-btn').textContent = state.traceWordIdx < list.length - 1 ? 'Save & Next →' : 'Done → Fit Hand';
  updateTraceButtons();
  renderTraceCanvas();
  renderGridPreview();
}

function updateTraceButtons() {
  const box = activeTraceBox();
  const n = box ? box.strokes.length : 0;
  $('trace-undo-btn').disabled = n === 0;
  $('trace-clear-btn').disabled = n === 0;
  $('trace-replay-btn').disabled = n === 0;
  $('trace-stroke-status').textContent = n === 0
    ? 'Trace directly over the word on your pen tablet'
    : `${n} ${n === 1 ? 'stroke' : 'strokes'} captured`;
}

function drawStrokePolyline(ctx, pts, transform, color, width) {
  if (!pts.length) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  if (pts.length === 1) {
    const [x, y] = transform ? pageToTraceCanvas(pts[0][0], pts[0][1], transform) : pts[0];
    ctx.beginPath();
    ctx.arc(x, y, width * 0.65, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.beginPath();
    pts.forEach((p, i) => {
      const [x, y] = transform ? pageToTraceCanvas(p[0], p[1], transform) : p;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.restore();
}

function renderTraceCanvas(replayLimit = null) {
  const cw = traceCanvas.width;
  const ch = traceCanvas.height;
  traceCtx.clearRect(0, 0, cw, ch);
  traceCtx.fillStyle = '#ffffff';
  traceCtx.fillRect(0, 0, cw, ch);

  const box = activeTraceBox();
  const t = state.cropTransform;
  if (!box || !t || !state.image) return;

  // 1. Ghosted cropped word image underneath
  if (state.overlayOpacity > 0) {
    traceCtx.save();
    traceCtx.globalAlpha = state.overlayOpacity;
    const dx = box.x * t.scale + t.offsetX;
    const dy = box.y * t.scale + t.offsetY;
    const dw = box.w * t.scale;
    const dh = box.h * t.scale;
    // Slight expanded context crop around box for natural tracing feel
    const marginX = Math.min(box.x, box.w * 0.12);
    const marginY = Math.min(box.y, box.h * 0.18);
    const sx = box.x - marginX;
    const sy = box.y - marginY;
    const sw = Math.min(state.image.naturalWidth - sx, box.w + marginX * 2);
    const sh = Math.min(state.image.naturalHeight - sy, box.h + marginY * 2);
    traceCtx.drawImage(
      state.image,
      sx, sy, sw, sh,
      sx * t.scale + t.offsetX, sy * t.scale + t.offsetY, sw * t.scale, sh * t.scale
    );
    traceCtx.restore();

    // Subtle crop frame
    traceCtx.save();
    traceCtx.strokeStyle = 'rgba(34, 77, 184, 0.18)';
    traceCtx.lineWidth = 1;
    traceCtx.setLineDash([4, 4]);
    traceCtx.strokeRect(dx, dy, dw, dh);
    traceCtx.restore();
  }

  // 2. Optional baseline guide
  if (state.showBaseline) {
    const basePageY = box.baseline != null ? box.baseline : (box.y + box.h * 0.72);
    const [, by] = pageToTraceCanvas(box.x, basePageY, t);
    traceCtx.save();
    traceCtx.strokeStyle = box.baseline != null ? 'rgba(34, 77, 184, 0.65)' : 'rgba(100, 116, 139, 0.45)';
    traceCtx.lineWidth = 1.5;
    traceCtx.setLineDash([6, 6]);
    traceCtx.beginPath();
    traceCtx.moveTo(16, by);
    traceCtx.lineTo(cw - 16, by);
    traceCtx.stroke();
    traceCtx.setLineDash([]);
    traceCtx.font = '600 11px -apple-system, sans-serif';
    traceCtx.fillStyle = box.baseline != null ? '#224db8' : '#64748b';
    traceCtx.fillText(box.baseline != null ? 'Baseline (manual — drag to adjust)' : 'Baseline (auto)', 22, by - 6);
    traceCtx.restore();
  }

  // 3. Committed strokes
  let drawnPts = 0;
  for (const stroke of box.strokes) {
    if (replayLimit !== null) {
      const rem = replayLimit - drawnPts;
      if (rem <= 0) break;
      drawStrokePolyline(traceCtx, stroke.slice(0, rem), t, '#1d3557', 3.4);
      drawnPts += stroke.length;
    } else {
      drawStrokePolyline(traceCtx, stroke, t, '#1d3557', 3.4);
    }
  }

  // 4. Active in-progress stroke
  if (state.activeStroke && replayLimit === null) {
    drawStrokePolyline(traceCtx, state.activeStroke, t, '#224db8', 3.6);
  }

  // 5. Live stylus/pen hover & nib reticle (always visible even if OS hides tablet cursor)
  if (state.traceHover && replayLimit === null) {
    drawStylusCursor(
      traceCtx,
      state.traceHover.cx,
      state.traceHover.cy,
      state.traceHover.down,
      state.traceHover.pointerType
    );
  }
}

function renderGridPreview() {
  const w = gridCanvas.width;
  const h = gridCanvas.height;
  gridCtx.clearRect(0, 0, w, h);
  gridCtx.fillStyle = '#fcfcfa';
  gridCtx.fillRect(0, 0, w, h);

  const box = activeTraceBox();
  if (!box || !box.strokes.length) {
    $('grid-moves-badge').textContent = '0 base moves';
    gridCtx.fillStyle = '#94a3b8';
    gridCtx.font = '500 13px -apple-system, sans-serif';
    gridCtx.fillText('Trace strokes above to preview PenGPT 0.02-grid curve reconstruction…', 20, h / 2 + 5);
    return;
  }

  const { strokes, baseMoves } = previewGridReconstruct(box.strokes, 0.02);
  $('grid-moves-badge').textContent = `${baseMoves} base moves`;
  const allPts = strokes.flat();
  if (!allPts.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of allPts) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const pad = 22;
  const spanX = Math.max(maxX - minX, 1);
  const spanY = Math.max(maxY - minY, 1);
  const s = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
  const ox = (w - spanX * s) / 2 - minX * s;
  const oy = (h - spanY * s) / 2 - minY * s;

  for (const stroke of strokes) {
    const mapped = stroke.map(([x, y]) => [x * s + ox, y * s + oy]);
    drawStrokePolyline(gridCtx, mapped, null, '#177245', 2.4);
  }
}

function traceCanvasPointFromEvent(e) {
  const rect = traceCanvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (traceCanvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (traceCanvas.height / rect.height);
  return [cx, cy];
}

function appendTracePoint(e) {
  const [cx, cy] = traceCanvasPointFromEvent(e);
  const [px, py] = traceCanvasToPage(cx, cy);
  const prev = state.activeStroke[state.activeStroke.length - 1];
  if (!prev || Math.hypot(px - prev[0], py - prev[1]) >= 0.4) {
    state.activeStroke.push([Number(px.toFixed(2)), Number(py.toFixed(2))]);
  }
}

traceCanvas.addEventListener('pointerdown', e => {
  const box = activeTraceBox();
  if (!box || !state.cropTransform) return;
  if (state.stylusOnly && e.pointerType === 'touch') return;
  if (e.button !== 0 && e.pointerType === 'mouse') return;
  e.preventDefault();

  stopTraceReplay();
  const [cx, cy] = traceCanvasPointFromEvent(e);
  state.traceHover = { cx, cy, down: true, pointerType: e.pointerType, pressure: e.pressure || 0.5 };

  // Check if user grabbed the baseline handle (left 170px near baseline line)
  if (state.showBaseline && cx < 210) {
    const basePageY = box.baseline != null ? box.baseline : (box.y + box.h * 0.72);
    const [, by] = pageToTraceCanvas(box.x, basePageY);
    if (Math.abs(cy - by) < 12) {
      state.draggingBaseline = true;
      state.activePointerId = e.pointerId;
      traceCanvas.setPointerCapture(e.pointerId);
      return;
    }
  }

  state.activePointerId = e.pointerId;
  traceCanvas.setPointerCapture(e.pointerId);
  state.activeStroke = [];
  const pInfo = e.pointerType === 'pen'
    ? `Stylus · pressure ${(e.pressure || 0.5).toFixed(2)}`
    : e.pointerType === 'touch' ? 'Touch' : 'Mouse';
  $('pointer-type-badge').textContent = pInfo;
  appendTracePoint(e);
  renderTraceCanvas();
});

traceCanvas.addEventListener('pointermove', e => {
  const box = activeTraceBox();
  if (!box || !state.cropTransform) return;
  if (state.stylusOnly && e.pointerType === 'touch') return;

  const [cx, cy] = traceCanvasPointFromEvent(e);
  const isActive = e.pointerId === state.activePointerId;
  state.traceHover = { cx, cy, down: isActive, pointerType: e.pointerType, pressure: e.pressure || 0 };

  if (!isActive) {
    if (e.pointerType === 'pen') {
      $('pointer-type-badge').textContent = 'Stylus · hover';
    }
    renderTraceCanvas();
    return;
  }

  e.preventDefault();
  if (state.draggingBaseline) {
    const [, py] = traceCanvasToPage(0, cy);
    box.baseline = Number(py.toFixed(2));
    renderTraceCanvas();
    return;
  }

  if (!state.activeStroke) return;
  if (e.pointerType === 'pen') {
    $('pointer-type-badge').textContent = `Stylus · pressure ${(e.pressure || 0.5).toFixed(2)}`;
  }
  const events = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [e];
  for (const ev of events) appendTracePoint(ev);
  renderTraceCanvas();
});

function finishTracePointer(e) {
  if (e.pointerId !== state.activePointerId) return;
  state.activePointerId = null;
  if (state.traceHover) {
    const [cx, cy] = traceCanvasPointFromEvent(e);
    state.traceHover = { cx, cy, down: false, pointerType: e.pointerType, pressure: 0 };
  }
  if (state.draggingBaseline) {
    state.draggingBaseline = false;
    renderTraceCanvas();
    return;
  }
  const box = activeTraceBox();
  if (box && state.activeStroke && state.activeStroke.length > 0) {
    box.strokes.push(state.activeStroke);
  }
  state.activeStroke = null;
  updateTraceButtons();
  renderTraceCanvas();
  renderGridPreview();
  renderTraceQueue();
}

traceCanvas.addEventListener('pointerup', finishTracePointer);
traceCanvas.addEventListener('pointercancel', e => {
  state.traceHover = null;
  finishTracePointer(e);
});
traceCanvas.addEventListener('pointerleave', () => {
  if (state.activePointerId === null) {
    state.traceHover = null;
    renderTraceCanvas();
  }
});

$('overlay-opacity').addEventListener('input', e => {
  state.overlayOpacity = Number(e.target.value) / 100;
  $('overlay-opacity-val').textContent = `${e.target.value}%`;
  renderTraceCanvas();
});
$('show-baseline-toggle').addEventListener('change', e => {
  state.showBaseline = e.target.checked;
  renderTraceCanvas();
});
$('reset-baseline-btn').addEventListener('click', () => {
  const box = activeTraceBox();
  if (box) { box.baseline = null; renderTraceCanvas(); }
});
$('stylus-only-toggle').addEventListener('change', e => {
  state.stylusOnly = e.target.checked;
});
$('trace-undo-btn').addEventListener('click', () => {
  const box = activeTraceBox();
  if (!box || !box.strokes.length) return;
  box.strokes.pop();
  updateTraceButtons();
  renderTraceCanvas();
  renderGridPreview();
  renderTraceQueue();
});
$('trace-clear-btn').addEventListener('click', () => {
  const box = activeTraceBox();
  if (!box) return;
  box.strokes = [];
  updateTraceButtons();
  renderTraceCanvas();
  renderGridPreview();
  renderTraceQueue();
});

function stopTraceReplay() {
  if (state.replayTimer) {
    cancelAnimationFrame(state.replayTimer);
    state.replayTimer = null;
  }
}

$('trace-replay-btn').addEventListener('click', () => {
  const box = activeTraceBox();
  if (!box || !box.strokes.length) return;
  stopTraceReplay();
  const total = box.strokes.reduce((s, st) => s + st.length, 0);
  let cur = 1;
  const step = () => {
    cur += Math.max(2, Math.ceil(total / 70));
    if (cur >= total) {
      renderTraceCanvas(null);
      state.replayTimer = null;
      return;
    }
    renderTraceCanvas(cur);
    state.replayTimer = requestAnimationFrame(step);
  };
  state.replayTimer = requestAnimationFrame(step);
});

$('trace-prev-btn').addEventListener('click', () => {
  if (state.traceWordIdx > 0) {
    state.traceWordIdx--;
    renderTraceQueue();
    loadActiveTraceWord();
  }
});
$('trace-next-btn').addEventListener('click', () => {
  const list = selectedLabeledBoxes();
  if (state.traceWordIdx < list.length - 1) {
    state.traceWordIdx++;
    renderTraceQueue();
    loadActiveTraceWord();
  } else if (tracedBoxes().length > 0) {
    goToStep(4);
  }
});
$('go-step-4-btn').addEventListener('click', () => goToStep(4));

// ---------------------------------------------------------------------------
// STEP 4: Fit New Hand & Generate Handwriting
// ---------------------------------------------------------------------------
function renderTracedSummary() {
  const grid = $('traced-summary-grid');
  grid.innerHTML = '';
  const list = tracedBoxes();
  for (const box of list) {
    const chip = document.createElement('span');
    chip.className = 'traced-chip';
    chip.textContent = `${box.label.trim()} (${box.strokes.length})`;
    grid.append(chip);
  }
}

function drawLossChart(losses) {
  const canvas = $('loss-chart');
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!losses || losses.length < 2) return;

  const minL = Math.min(...losses);
  const maxL = Math.max(...losses);
  const span = Math.max(maxL - minL, 1e-4);
  const pad = 10;

  ctx.strokeStyle = '#e5e7eb';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, h - pad);
  ctx.lineTo(w - pad, h - pad);
  ctx.stroke();

  ctx.strokeStyle = '#224db8';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  losses.forEach((v, i) => {
    const x = pad + (i / (losses.length - 1)) * (w - pad * 2);
    const y = h - pad - ((v - minL) / span) * (h - pad * 2);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

$('fit-hand-btn').addEventListener('click', async () => {
  const traced = tracedBoxes();
  if (!traced.length) {
    showToast('Trace at least 1 word first (3–8 words recommended).', true);
    return;
  }
  const btn = $('fit-hand-btn');
  btn.disabled = true;
  $('fit-progress-box').hidden = false;
  const steps = Number($('fit-steps-select').value);
  const lr = Number($('fit-lr-input').value) || 0.3;
  const name = $('hand-name-input').value.trim() || 'My Traced Hand';

  try {
    const res = await fetch('/api/fit-hand', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name,
        steps,
        lr,
        words: traced.map(b => ({
          text: b.label.trim(),
          strokes: b.strokes,
          baseline: b.baseline,
        })),
      }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Hand fitting failed');

    state.fittedHand = data;
    $('fit-result-card').hidden = false;
    $('fit-loss-val').textContent = `${data.losses[0].toFixed(2)} → ${data.losses.at(-1).toFixed(2)}`;
    $('fit-temp-val').textContent = data.temperature.toFixed(2);
    $('fit-time-val').textContent = `${data.elapsedSec}s`;
    drawLossChart(data.losses);

    // Show verification strip ("same words, written by the model")
    if (data.sameWordsPreview?.svg) {
      $('same-words-svg').innerHTML = data.sameWordsPreview.svg;
      $('verification-card').hidden = false;
    }

    // Set calibrated temperature on generation slider & select fitted hand
    const clampedTemp = Math.max(0, Math.min(1.2, Math.round(data.temperature * 20) / 20));
    $('gen-temp').value = String(clampedTemp);
    $('gen-temp-val').textContent = clampedTemp.toFixed(2);
    refreshWriterDropdown();
    $('writer-source-select').value = 'fitted';
    updateStepper();

    showToast(`Picked up "${data.name}" in ${data.elapsedSec}s! Now generating sample text…`);
    // Automatically run first generation so the user immediately sees their new hand!
    await runGeneration();
  } catch (err) {
    showToast(`Fitting failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    $('fit-progress-box').hidden = true;
  }
});

$('download-npy-btn').addEventListener('click', () => {
  if (!state.fittedHand?.npyBase64) return;
  const bin = atob(state.fittedHand.npyBase64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], { type: 'application/octet-stream' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  const slug = state.fittedHand.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'my-hand';
  a.download = `${slug}.npy`;
  a.click();
  URL.revokeObjectURL(a.href);
});

// Generation controls
$('gen-temp').addEventListener('input', e => {
  $('gen-temp-val').textContent = Number(e.target.value).toFixed(2);
});
$('randomize-seed-btn').addEventListener('click', () => {
  $('gen-seed').value = String(Math.floor(Math.random() * 10000));
  if (state.fittedHand || $('writer-source-select').value.startsWith('builtin:')) {
    runGeneration();
  }
});
$('ink-swatches').addEventListener('click', e => {
  const sw = e.target.closest('.swatch');
  if (!sw) return;
  state.inkColor = sw.dataset.color;
  $('ink-swatches').querySelectorAll('.swatch').forEach(b => b.classList.toggle('active', b === sw));
  if (state.lastGen) renderGeneratedStrokes(state.lastGen, null);
});
$('ruled-paper-toggle').addEventListener('change', () => {
  if (state.lastGen) renderGeneratedStrokes(state.lastGen, null);
});

const genCanvas = $('gen-canvas');
const genCtx = genCanvas.getContext('2d');

function renderGeneratedStrokes(genData, maxPoints = null) {
  const cw = genCanvas.width;
  const ch = genCanvas.height;
  genCtx.clearRect(0, 0, cw, ch);

  // Paper background
  genCtx.fillStyle = '#fdfcf7';
  genCtx.fillRect(0, 0, cw, ch);

  // Optional subtle ruled notebook lines
  if ($('ruled-paper-toggle').checked) {
    genCtx.strokeStyle = 'rgba(148, 179, 214, 0.28)';
    genCtx.lineWidth = 1;
    for (let y = 52; y < ch - 16; y += 44) {
      genCtx.beginPath();
      genCtx.moveTo(24, y);
      genCtx.lineTo(cw - 24, y);
      genCtx.stroke();
    }
    genCtx.strokeStyle = 'rgba(220, 120, 120, 0.24)';
    genCtx.beginPath();
    genCtx.moveTo(64, 0);
    genCtx.lineTo(64, ch);
    genCtx.stroke();
  }

  const strokes = genData?.strokes || [];
  const bounds = genData?.bounds;
  if (!strokes.length || !bounds) return;

  const padX = 82;
  const padY = 42;
  const spanX = Math.max(bounds.maxX - bounds.minX, 0.5);
  const spanY = Math.max(bounds.maxY - bounds.minY, 0.3);
  const scale = Math.min((cw - padX * 2) / spanX, (ch - padY * 2) / spanY, 190);
  const ox = padX - bounds.minX * scale;
  const oy = padY - bounds.minY * scale;

  genCtx.save();
  genCtx.strokeStyle = state.inkColor;
  genCtx.fillStyle = state.inkColor;
  genCtx.lineWidth = 2.4;
  genCtx.lineCap = 'round';
  genCtx.lineJoin = 'round';

  let drawn = 0;
  for (const stroke of strokes) {
    if (maxPoints !== null && drawn >= maxPoints) break;
    const pts = maxPoints !== null ? stroke.slice(0, maxPoints - drawn) : stroke;
    if (pts.length === 1) {
      genCtx.beginPath();
      genCtx.arc(pts[0][0] * scale + ox, pts[0][1] * scale + oy, 1.4, 0, Math.PI * 2);
      genCtx.fill();
    } else if (pts.length > 1) {
      genCtx.beginPath();
      pts.forEach(([x, y], i) => {
        const cx = x * scale + ox;
        const cy = y * scale + oy;
        if (i === 0) genCtx.moveTo(cx, cy);
        else genCtx.lineTo(cx, cy);
      });
      genCtx.stroke();
    }
    drawn += stroke.length;
  }
  genCtx.restore();
}

function animateGeneratedStrokes(genData) {
  if (state.genAnimFrame) cancelAnimationFrame(state.genAnimFrame);
  const total = (genData.strokes || []).reduce((s, st) => s + st.length, 0);
  if (total === 0) {
    renderGeneratedStrokes(genData, null);
    return;
  }
  let cur = 1;
  const speed = Math.max(4, Math.ceil(total / 85));
  const tick = () => {
    cur += speed;
    if (cur >= total) {
      renderGeneratedStrokes(genData, null);
      state.genAnimFrame = null;
      return;
    }
    renderGeneratedStrokes(genData, cur);
    state.genAnimFrame = requestAnimationFrame(tick);
  };
  state.genAnimFrame = requestAnimationFrame(tick);
}

async function runGeneration() {
  const text = $('generate-text-input').value.trim();
  if (!text) {
    showToast('Enter some English text to generate.', true);
    return;
  }
  const source = $('writer-source-select').value;
  if (source === 'fitted' && !state.fittedHand) {
    showToast('Click "Pick Up This New Hand" on the left first, or select a built-in PenGPT writer.', true);
    return;
  }

  const btn = $('generate-btn');
  btn.disabled = true;
  btn.textContent = 'Writing…';
  $('gen-status').textContent = 'Generating vector strokes with PenGPT…';

  const body = {
    text,
    temperature: Number($('gen-temp').value),
    top_k: Number($('gen-topk').value) || null,
    seed: Number($('gen-seed').value) || 0,
    color: state.inkColor,
  };
  if (source === 'fitted') {
    body.handId = state.fittedHand.handId;
  } else if (source.startsWith('builtin:')) {
    body.writer = source.slice('builtin:'.length);
  }

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Generation failed');
    state.lastGen = data;
    $('gen-placeholder').hidden = true;
    $('replay-gen-btn').disabled = false;
    $('download-svg-btn').disabled = false;
    $('download-png-btn').disabled = false;
    $('gen-status').textContent = `Generated ${data.wordCount} words (${data.strokes.length} strokes) in ${data.elapsedSec}s`;
    animateGeneratedStrokes(data);
  } catch (err) {
    $('gen-status').textContent = 'Generation failed';
    showToast(`Generation failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = '✒ Write Handwriting';
  }
}

$('generate-btn').addEventListener('click', runGeneration);
$('replay-gen-btn').addEventListener('click', () => {
  if (state.lastGen) animateGeneratedStrokes(state.lastGen);
});
$('download-svg-btn').addEventListener('click', () => {
  if (!state.lastGen?.svg) return;
  const blob = new Blob([state.lastGen.svg], { type: 'image/svg+xml;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'pengpt-handwriting.svg';
  a.click();
  URL.revokeObjectURL(a.href);
});
$('download-png-btn').addEventListener('click', () => {
  if (!state.lastGen) return;
  renderGeneratedStrokes(state.lastGen, null);
  const a = document.createElement('a');
  a.href = genCanvas.toDataURL('image/png');
  a.download = 'pengpt-handwriting.png';
  a.click();
});

// Boot
initStatus();
updateStepper();
