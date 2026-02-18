import { MicroGPT } from './engines/js-engine.js';
import { initWasm, WasmMicroGPT } from './engines/wasm-engine.js';
import { WebGPUEngine } from './engines/webgpu-engine.js';
import { BrainViz } from './viz/brain.js';
import { loadDataset } from './datasets.js';

// ─── State ───────────────────────────────────────────────────────
let model = null;
let currentEngine = 'js';
let isTraining = false;
let stopRequested = false;
let lossHistory = [];
let brainViz = null;
let wasmAvailable = false;
let webgpuEngine = null;
let benchmarkResults = {};

// ─── DOM refs ────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const statusEl = $('status');
const lossEl = $('loss-value');
const stepEl = $('step-value');
const samplesEl = $('samples');
const lossCanvas = $('loss-chart');
const ctx = lossCanvas.getContext('2d');
const trainBtn = $('train-btn');
const stopBtn = $('stop-btn');
const generateBtn = $('generate-btn');
const stepsInput = $('steps-input');
const tempSlider = $('temp-slider');
const tempValue = $('temp-value');
const engineLabel = $('engine-label');
const paramsLabel = $('params-label');
const docsLabel = $('docs-label');
const speedLabel = $('speed-label');
const datasetSelect = $('dataset-select');
const loadBtn = $('load-btn');
const benchmarkSection = $('benchmark-section');
const benchmarkBars = $('benchmark-bars');

// ─── View Tabs ───────────────────────────────────────────────────
document.querySelectorAll('.view-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.view-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.view-panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    $(`view-${tab.dataset.view}`).classList.add('active');
    if (brainViz) brainViz.resize();
  });
});

// ─── Engine Tabs ─────────────────────────────────────────────────
document.querySelectorAll('.engine-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    if (tab.classList.contains('disabled')) return;
    if (isTraining) return;

    document.querySelectorAll('.engine-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    currentEngine = tab.dataset.engine;

    // Reload with new engine
    loadAndInit(datasetSelect.value);
  });
});

// ─── Loss Chart ──────────────────────────────────────────────────
function resizeCanvas() {
  const rect = lossCanvas.parentElement.getBoundingClientRect();
  lossCanvas.width = rect.width;
  lossCanvas.height = 180;
}

function drawLossChart() {
  const w = lossCanvas.width;
  const h = lossCanvas.height;
  ctx.fillStyle = '#0a0a0f';
  ctx.fillRect(0, 0, w, h);

  if (lossHistory.length < 2) return;

  const windowSize = Math.max(1, Math.floor(lossHistory.length / 100));
  const smoothed = [];
  for (let i = 0; i < lossHistory.length; i++) {
    const start = Math.max(0, i - windowSize);
    let sum = 0;
    for (let j = start; j <= i; j++) sum += lossHistory[j];
    smoothed.push(sum / (i - start + 1));
  }

  const minLoss = Math.min(...smoothed) * 0.95;
  const maxLoss = Math.max(...smoothed) * 1.05;
  const range = maxLoss - minLoss || 1;

  // Grid
  ctx.strokeStyle = '#1a1a2e';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = (i / 4) * h;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    ctx.fillStyle = '#4a4a6a';
    ctx.font = '10px monospace';
    ctx.fillText((maxLoss - (i / 4) * range).toFixed(2), 4, y + 12);
  }

  // Raw loss (faint)
  ctx.strokeStyle = 'rgba(99, 102, 241, 0.15)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i < lossHistory.length; i++) {
    const x = (i / (lossHistory.length - 1)) * w;
    const y = h - ((lossHistory[i] - minLoss) / range) * h;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Smoothed loss
  ctx.strokeStyle = '#818cf8';
  ctx.lineWidth = 2;
  ctx.shadowColor = '#818cf8';
  ctx.shadowBlur = 6;
  ctx.beginPath();
  for (let i = 0; i < smoothed.length; i++) {
    const x = (i / (smoothed.length - 1)) * w;
    const y = h - ((smoothed[i] - minLoss) / range) * h;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.shadowBlur = 0;
}

// ─── Benchmark Display ───────────────────────────────────────────
function updateBenchmark(engine, msPerStep) {
  benchmarkResults[engine] = msPerStep;
  const engines = Object.keys(benchmarkResults);
  if (engines.length < 1) return;

  benchmarkSection.style.display = 'block';
  const maxMs = Math.max(...Object.values(benchmarkResults));
  const colors = { js: '#fb923c', wasm: '#818cf8', webgpu: '#34d399' };

  benchmarkBars.innerHTML = engines.map(eng => {
    const ms = benchmarkResults[eng];
    const pct = maxMs > 0 ? (1 - ms / maxMs) * 100 : 0;
    const widthPct = maxMs > 0 ? (ms / maxMs) * 100 : 100;
    return `
      <div class="benchmark-bar">
        <span class="benchmark-label">${eng.toUpperCase()}</span>
        <div class="benchmark-track">
          <div class="benchmark-fill" style="width: ${widthPct}%; background: ${colors[eng] || '#818cf8'};"></div>
        </div>
        <span class="benchmark-value">${ms.toFixed(0)}ms</span>
      </div>
    `;
  }).join('');
}

// ─── Samples Display ─────────────────────────────────────────────
function showSamples(samples) {
  samplesEl.innerHTML = samples
    .map(s => `<span class="sample">${s || '∅'}</span>`)
    .join('');
}

// ─── Training Loop ───────────────────────────────────────────────
async function train() {
  if (!model) return;
  isTraining = true;
  stopRequested = false;
  trainBtn.disabled = true;
  stopBtn.disabled = false;
  generateBtn.disabled = true;

  const totalSteps = model.step + parseInt(stepsInput.value);
  statusEl.textContent = `Training steps ${model.step + 1} → ${totalSteps} [${currentEngine.toUpperCase()}]...`;

  let stepTimes = [];

  const runBatch = () => {
    if (model.step >= totalSteps || stopRequested) {
      const temp = parseFloat(tempSlider.value);
      showSamples(model.generateBatch(12, temp));
      drawLossChart();
      isTraining = false;
      trainBtn.disabled = false;
      stopBtn.disabled = true;
      generateBtn.disabled = false;
      statusEl.textContent = stopRequested
        ? `Stopped at step ${model.step}`
        : `✓ Done! Trained ${model.step} steps [${currentEngine.toUpperCase()}]`;

      // Record benchmark
      if (stepTimes.length > 5) {
        const avg = stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length;
        updateBenchmark(currentEngine, avg);
      }
      return;
    }

    const t0 = performance.now();
    const result = model.trainStep(totalSteps);
    const t1 = performance.now();
    stepTimes.push(t1 - t0);
    if (stepTimes.length > 20) stepTimes.shift();

    lossHistory.push(result.loss);
    lossEl.textContent = result.loss.toFixed(4);
    stepEl.textContent = `${result.step} / ${totalSteps}`;

    const avgMs = stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length;
    speedLabel.textContent = `${avgMs.toFixed(0)}ms`;

    if (result.step % 5 === 0) drawLossChart();
    if (result.step % 50 === 0) {
      const temp = parseFloat(tempSlider.value);
      showSamples(model.generateBatch(8, temp));
    }

    // Feed brain viz
    if (brainViz) {
      brainViz.onTrainStep(result.step, result.loss);
    }

    setTimeout(runBatch, 0);
  };

  runBatch();
}

// ─── Create Model for Current Engine ─────────────────────────────
function createModel() {
  switch (currentEngine) {
    case 'wasm':
      if (!wasmAvailable) { currentEngine = 'js'; return new MicroGPT(); }
      return new WasmMicroGPT();
    case 'js':
    default:
      return new MicroGPT();
  }
}

// ─── Init / Load Dataset ─────────────────────────────────────────
async function loadAndInit(datasetKey) {
  statusEl.textContent = `Loading dataset [${currentEngine.toUpperCase()}]...`;
  trainBtn.disabled = true;
  generateBtn.disabled = true;
  stopRequested = true;

  const text = await loadDataset(datasetKey);
  model = createModel();
  const dataInfo = model.loadDataset(text);
  const paramInfo = model.initParams();
  lossHistory = [];

  const engineNames = { js: 'JavaScript', wasm: 'Rust/WASM', webgpu: 'WebGPU' };
  engineLabel.textContent = engineNames[currentEngine] || currentEngine;
  paramsLabel.textContent = paramInfo.numParams.toLocaleString();
  docsLabel.textContent = dataInfo.numDocs.toLocaleString();
  speedLabel.textContent = '—';
  stepEl.textContent = '0';
  lossEl.textContent = '—';

  statusEl.textContent = `Ready! ${dataInfo.numDocs} docs, ${paramInfo.numParams} params [${currentEngine.toUpperCase()}]. Hit Train!`;
  trainBtn.disabled = false;
  generateBtn.disabled = false;

  resizeCanvas();
  drawLossChart();
  samplesEl.innerHTML = '<span class="sample" style="color: var(--text2)">Train to see generated names...</span>';
}

// ─── Init Engines ────────────────────────────────────────────────
async function initEngines() {
  // Try WASM
  try {
    wasmAvailable = await initWasm();
  } catch (e) {
    wasmAvailable = false;
  }

  if (wasmAvailable) {
    document.querySelector('[data-engine="wasm"]').classList.remove('disabled');
    document.querySelector('[data-engine="wasm"]').classList.add('available');
  }

  // Try WebGPU
  webgpuEngine = new WebGPUEngine();
  const gpuOk = await webgpuEngine.init();
  if (gpuOk) {
    document.querySelector('[data-engine="webgpu"]').classList.remove('disabled');
    document.querySelector('[data-engine="webgpu"]').classList.add('available');
    // Note: WebGPU engine handles compute shaders for benchmarking but
    // training still uses JS/WASM autograd (WebGPU accelerates the matmul)
  }

  const available = ['JS'];
  if (wasmAvailable) available.push('WASM');
  if (gpuOk) available.push('WebGPU');
  statusEl.textContent = `Engines: ${available.join(', ')}. Loading dataset...`;
}

async function init() {
  await initEngines();
  await loadAndInit('fantasy');

  // Init brain viz after layout is settled
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      brainViz = new BrainViz($('brain-container'));
      brainViz.init();
    });
  });
}

// ─── Event Listeners ─────────────────────────────────────────────
trainBtn.addEventListener('click', train);
stopBtn.addEventListener('click', () => { stopRequested = true; });
loadBtn.addEventListener('click', () => { loadAndInit(datasetSelect.value); });
generateBtn.addEventListener('click', () => {
  if (!model) return;
  const temp = parseFloat(tempSlider.value);
  showSamples(model.generateBatch(12, temp));
});
tempSlider.addEventListener('input', () => {
  tempValue.textContent = parseFloat(tempSlider.value).toFixed(2);
});
window.addEventListener('resize', () => {
  resizeCanvas();
  drawLossChart();
  if (brainViz) brainViz.resize();
});

init();
