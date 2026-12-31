'use strict';

const byId = (id) => document.getElementById(id);
const curves = JSON.parse(byId('data').textContent);
const finalRound = curves[0].mean.length - 1;
const timeline = byId('timeline');
const play = byId('play');
const comparison = document.querySelector('.comparison');
const rows = [...comparison.querySelectorAll('[data-bonus]')].map((row) => ({
  points: row.querySelector('strong').textContent,
  mean: curves[Number(row.dataset.bonus)].mean,
  value: row.querySelector('b'),
  bar: row.querySelector('i'),
}));
let timer;

function fillSlider(input) {
  const fraction = (input.valueAsNumber - Number(input.min)) / (input.max - input.min);
  input.style.setProperty('--fill', fraction * 100 + '%');
}

function showRound(t) {
  timeline.value = String(t);
  fillSlider(timeline);
  byId('time').textContent = t;
  byId('when').textContent =
    t === 0 ? 'At the start' : 'After ' + t + (t === 1 ? ' round' : ' rounds');
  const summary = [];
  for (const row of rows) {
    const share = row.mean[t][0];
    row.value.textContent = Math.round(share) + '%';
    row.bar.style.transform = 'scaleX(' + share / 100 + ')';
    summary.push(row.points + ', ' + row.value.textContent);
  }
  timeline.setAttribute(
    'aria-valuetext',
    'Round ' + t + '. Full effort at ' + summary.join('. At '),
  );
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  comparison.classList.remove('running');
  const t = timeline.valueAsNumber;
  play.querySelector('span').textContent =
    t === finalRound ? 'Replay' : t === 0 ? 'Play' : 'Resume';
  play.querySelector('path').setAttribute('d', 'M3 1L15 8L3 15Z');
}

play.addEventListener('click', () => {
  if (timer !== undefined) {
    pause();
    byId('announcement').textContent = timeline.getAttribute('aria-valuetext');
    return;
  }
  if (timeline.valueAsNumber === finalRound) showRound(0);
  comparison.classList.add('running');
  play.querySelector('span').textContent = 'Pause';
  play.querySelector('path').setAttribute('d', 'M2 1H6V15H2ZM10 1H14V15H10Z');
  byId('announcement').textContent = 'Playing from round ' + timeline.value;
  timer = setInterval(() => {
    showRound(timeline.valueAsNumber + 1);
    if (timeline.valueAsNumber === finalRound) {
      pause();
      byId('announcement').textContent = timeline.getAttribute('aria-valuetext');
    }
  }, 175);
});

timeline.addEventListener('pointerdown', pause);
timeline.addEventListener('input', () => {
  pause();
  showRound(timeline.valueAsNumber);
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pause();
});
showRound(timeline.valueAsNumber);
pause();

// The bonus converts net points to a curve index: base (10) + bonus − cost (15).
const net = byId('net');
const selectedCurve = () => curves[net.valueAsNumber - Number(net.min)];
const cursor = byId('cursor');
const lines = byId('lines');
const ctx = lines.getContext('2d');
const blue = getComputedStyle(document.documentElement).getPropertyValue('--blue').trim();

// Cache the 100 paths at the actual display resolution when the bonus changes.
// Inspecting a round only moves the marker.
const chart = document.createElement('canvas');
const ink = chart.getContext('2d');
const pad = 10;
let width, height, scale;
const x = (t) => pad + (width * t) / finalRound;
const y = (share) => pad + height * (1 - share / 100);

function stroke(values, color, weight) {
  ink.beginPath();
  for (const [round, value] of values.entries()) {
    ink.lineTo(x(round), y(value));
  }
  ink.strokeStyle = color;
  ink.lineWidth = weight;
  ink.stroke();
}

function drawCurves() {
  const box = lines.getBoundingClientRect();
  if (box.width <= 2 * pad || box.height <= 2 * pad) return;
  width = box.width - 2 * pad;
  height = box.height - 2 * pad;
  scale = Math.min(3, window.devicePixelRatio || 1);
  lines.width = chart.width = Math.round(box.width * scale);
  lines.height = chart.height = Math.round(box.height * scale);
  ink.scale(scale, scale);
  ink.lineJoin = 'round';
  const curve = selectedCurve();
  const weight = Math.max(0.8, Math.min(width / 1060, 1.4));
  for (const path of curve.paths) {
    stroke(
      path.map((v) => v / 100),
      'rgba(29,79,255,.13)',
      weight,
    );
  }
  stroke(
    curve.mean.map((row) => row[0]),
    blue,
    Math.max(3, weight * 4),
  );
  inspect();
}

function inspect() {
  const t = cursor.valueAsNumber;
  const mean = selectedCurve().mean[t][0];
  const samples = selectedCurve().paths.map((path) => path[t] / 100);
  const low = Math.min(...samples).toFixed(1);
  const high = Math.max(...samples).toFixed(1);
  byId('spread').textContent =
    t === 0
      ? 'All runs start at 33%.'
      : 'Across 100 runs, full effort ranges from ' + low + '% to ' + high + '%.';
  byId('round').textContent = t;
  byId('mean').textContent = mean.toFixed(1) + '%';
  cursor.setAttribute(
    'aria-valuetext',
    'Round ' + t + ', ' + mean.toFixed(1) + '% average full effort',
  );
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, lines.width, lines.height);
  ctx.drawImage(chart, 0, 0);
  ctx.scale(scale, scale);
  if (t !== finalRound) {
    ctx.fillStyle = 'rgba(8,63,255,.55)';
    ctx.fillRect(x(t) - 0.75, pad, 1.5, height);
  }
  ctx.fillStyle = blue;
  ctx.beginPath();
  ctx.arc(x(t), y(mean), Math.min(8, Math.max(5, width / 165)), 0, Math.PI * 2);
  ctx.fill();
}

function points(value) {
  return String(value).replace('-', '−') + (value === 1 ? ' point' : ' points');
}

function updateReward() {
  const value = net.valueAsNumber;
  const delta = value - 7;
  const last = selectedCurve().mean[finalRound][0].toFixed(1);
  byId('amount').textContent = points(value);
  byId('extra').textContent = selectedCurve().bonus;
  byId('kept').textContent = String(value).replace('-', '−');
  byId('explanation').textContent =
    delta === 0
      ? 'It’s a tie. Full effort and the bare minimum each earn 7 points.'
      : 'Full effort earns ' +
        points(Math.abs(delta)) +
        (delta > 0 ? ' more' : ' less') +
        ' than the bare minimum.';
  net.setAttribute('aria-valuetext', points(value) + ', ' + last + '% full effort after 40 rounds');
  fillSlider(net);
  cursor.value = finalRound;
  drawCurves();
}

net.addEventListener('input', updateReward);
cursor.addEventListener('input', inspect);
byId('explore').addEventListener('toggle', () => {
  pause();
  drawCurves();
});
new ResizeObserver(drawCurves).observe(lines);
updateReward();

byId('download').addEventListener('click', () => {
  const csv = ['bonus,round,honest_percent,withholding_percent,adversarial_percent'];
  for (const curve of curves) {
    curve.mean.forEach((shares, t) => csv.push([curve.bonus, t, ...shares].join(',')));
  }
  const blob = new Blob([csv.join('\r\n') + '\r\n'], { type: 'text/csv' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'cmlegt-payoff.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
});
