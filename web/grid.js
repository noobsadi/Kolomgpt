// PenGPT 8-direction grid walk and Chaikin curve reconstruction for live tracing preview.
// Adapted from KolomGPT / Sam Greydanus's PenGPT (Apache-2.0).

const DIRECTIONS = [
  [1, 0], [1, 1], [0, 1], [-1, 1],
  [-1, 0], [-1, -1], [0, -1], [1, -1],
];
const DOWN = 8;
const UP = 9;

function roundEven(value) {
  const lower = Math.floor(value);
  if (value - lower === 0.5) return lower % 2 === 0 ? lower : lower + 1;
  return Math.round(value);
}

function appendMovement(tokens, from, to) {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const longest = Math.max(Math.abs(dx), Math.abs(dy));
  const shortest = Math.min(Math.abs(dx), Math.abs(dy));
  const minor = step => -Math.floor((longest - 2 * step * shortest) / (2 * longest));
  for (let step = 0; step < longest; step++) {
    const smallerStep = minor(step + 1) - minor(step);
    const x = Math.sign(dx) * (Math.abs(dx) === longest ? 1 : smallerStep);
    const y = Math.sign(dy) * (Math.abs(dy) === longest ? 1 : smallerStep);
    tokens.push(DIRECTIONS.findIndex(([a, b]) => a === x && b === y));
  }
}

export function encodeStrokes(strokes, grid = 0.02) {
  const tokens = [];
  let previous = [0, 0];
  for (const stroke of strokes) {
    if (!stroke.length) continue;
    const cells = stroke.map(([x, y]) => [roundEven(x / grid), roundEven(y / grid)]);
    appendMovement(tokens, previous, cells[0]);
    tokens.push(DOWN);
    previous = cells[0];
    for (const cell of cells.slice(1)) {
      appendMovement(tokens, previous, cell);
      previous = cell;
    }
    tokens.push(UP);
  }
  return tokens;
}

function cornerPoints(stroke, tolerance) {
  const keep = new Set([0, stroke.length - 1]);
  const pending = [[0, stroke.length - 1]];
  while (pending.length) {
    const [start, end] = pending.pop();
    const dx = stroke[end][0] - stroke[start][0];
    const dy = stroke[end][1] - stroke[start][1];
    const sq = dx * dx + dy * dy;
    let farthest = tolerance;
    let selected = -1;
    for (let i = start + 1; i < end; i++) {
      const px = stroke[i][0] - stroke[start][0];
      const py = stroke[i][1] - stroke[start][1];
      const along = sq ? Math.max(0, Math.min(1, (px * dx + py * dy) / sq)) : 0;
      const dist = Math.hypot(px - along * dx, py - along * dy);
      if (dist > farthest) {
        farthest = dist;
        selected = i;
      }
    }
    if (selected >= 0) {
      keep.add(selected);
      pending.push([start, selected], [selected, end]);
    }
  }
  return [...keep].sort((a, b) => a - b).map(i => stroke[i]);
}

function chaikin(points, closed) {
  let result = points;
  for (let pass = 0; pass < 4 && result.length > 2; pass++) {
    const cut = [];
    const edges = closed ? result.length : result.length - 1;
    for (let i = 0; i < edges; i++) {
      const a = result[i];
      const b = result[(i + 1) % result.length];
      cut.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]]);
      cut.push([0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
    }
    if (!closed) {
      cut[0] = result[0];
      cut[cut.length - 1] = result[result.length - 1];
    }
    result = cut;
  }
  return closed ? [...result, result[0]] : result;
}

function pathLengths(points) {
  const lengths = [0];
  for (let i = 1; i < points.length; i++) {
    lengths.push(lengths[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  }
  return lengths;
}

function resample(points, segments) {
  const lengths = pathLengths(points);
  const result = [];
  let idx = 0;
  for (let step = 0; step <= segments; step++) {
    const dist = (lengths[lengths.length - 1] * step) / segments;
    while (idx < points.length - 2 && lengths[idx + 1] < dist) idx++;
    const span = lengths[idx + 1] - lengths[idx];
    const f = span > 0 ? Math.min(1, (dist - lengths[idx]) / span) : 0;
    result.push([
      points[idx][0] + f * (points[idx + 1][0] - points[idx][0]),
      points[idx][1] + f * (points[idx + 1][1] - points[idx][1]),
    ]);
  }
  return result;
}

function sharpTurn(a, b) {
  return a[0] * b[0] + a[1] * b[1] <= -0.5 * Math.sqrt((a[0] ** 2 + a[1] ** 2) * (b[0] ** 2 + b[1] ** 2));
}

function diff(a, b) {
  return [b[0] - a[0], b[1] - a[1]];
}

function smoothCurve(stroke, grid) {
  const avg = stroke.map((p, i) => {
    if (!i || i === stroke.length - 1) return [...p];
    return [
      (stroke[i - 1][0] + p[0] + stroke[i + 1][0]) / 3,
      (stroke[i - 1][1] + p[1] + stroke[i + 1][1]) / 3,
    ];
  });
  const unique = avg.filter((p, i) => !i || p[0] !== avg[i - 1][0] || p[1] !== avg[i - 1][1]);
  if (unique.length < 3) return avg;
  const corners = cornerPoints(unique, grid / 2);
  const cuts = [0];
  for (let i = 1; i < corners.length - 1; i++) {
    if (sharpTurn(diff(corners[i - 1], corners[i]), diff(corners[i], corners[i + 1]))) cuts.push(i);
  }
  cuts.push(corners.length - 1);
  const gap = diff(corners[0], corners[corners.length - 1]);
  const closed = corners.length > 4 && cuts.length === 2
    && Math.hypot(gap[0], gap[1]) < grid
    && !sharpTurn(diff(corners[corners.length - 2], corners[0]), diff(corners[0], corners[1]));
  const pieces = closed
    ? [chaikin(corners.slice(0, -1), true)]
    : cuts.slice(1).map((end, i) => chaikin(corners.slice(cuts[i], end + 1), false));
  let total = 0;
  const ends = pieces.map(piece => {
    const l = pathLengths(piece);
    total += l[l.length - 1];
    return total;
  });
  if (!total) return avg;
  let prev = 0;
  const counts = ends.map(end => {
    const b = Math.floor((end / total) * (avg.length - 1) + 0.5);
    const c = Math.max(b - prev, 1);
    prev = b;
    return c;
  });
  while (counts.reduce((s, c) => s + c, 0) > avg.length - 1) {
    counts[counts.indexOf(Math.max(...counts))]--;
  }
  return pieces.flatMap((piece, i) => resample(piece, counts[i]).slice(i ? 1 : 0));
}

export function decodeStrokes(tokens, grid = 0.02) {
  const strokes = [];
  let x = 0;
  let y = 0;
  let current = null;
  for (const token of tokens) {
    if (token === DOWN) {
      current = [[x * grid, y * grid]];
      strokes.push(current);
    } else if (token === UP) {
      current = null;
    } else if (token >= 0 && token < DIRECTIONS.length) {
      x += DIRECTIONS[token][0];
      y += DIRECTIONS[token][1];
      if (current) current.push([x * grid, y * grid]);
    }
  }
  return strokes.map(s => smoothCurve(s, grid));
}

export function previewGridReconstruct(strokes, grid = 0.02) {
  const pts = strokes.flat();
  if (!pts.length) return { strokes: [], baseMoves: 0 };
  let minY = Infinity, maxY = -Infinity;
  for (const [, y] of pts) {
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const height = Math.max(maxY - minY, 1);
  const scale = 0.22 / height;
  const ox = strokes[0][0][0];
  const oy = maxY;
  const norm = strokes.map(s => s.map(([x, y]) => [(x - ox) * scale, (y - oy) * scale]));
  const tokens = encodeStrokes(norm, grid);
  const dec = decodeStrokes(tokens, grid);
  const back = dec.map(s => s.map(([x, y]) => [x / scale + ox, y / scale + oy]));
  return { strokes: back, baseMoves: tokens.length };
}
