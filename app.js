// Standard MNIST normalization (matches export_onnx.py & colab_train_and_export.ipynb)
const MNIST_MEAN = 0.1307;
const MNIST_STD = 0.3081;
const MODEL_URL = "./model.onnx";

const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const missingModelNotice = document.getElementById("missingModelNotice");
const modelFileInput = document.getElementById("modelFileInput");

const canvasHint = document.getElementById("canvasHint");
const liveToggle = document.getElementById("liveToggle");
const brushSizeInput = document.getElementById("brushSize");
const brushSizeVal = document.getElementById("brushSizeVal");
const predictBtn = document.getElementById("predictBtn");
const undoBtn = document.getElementById("undoBtn");
const clearBtn = document.getElementById("clearBtn");

const predictedDigitEl = document.getElementById("predictedDigit");
const confidenceValueEl = document.getElementById("confidenceValue");
const inferenceTimeEl = document.getElementById("inferenceTime");
const probBarsEl = document.getElementById("probBars");

let session = null;
let isDrawing = false;
let hasDrawn = false;
let lastX = 0;
let lastY = 0;
let history = [];
let predictTimer = null;

// Build 0–9 probability bar UI
const barRows = [];
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "bar-row";
  row.innerHTML = `
    <span class="bar-label">${d}</span>
    <div class="bar-track"><div class="bar-fill"></div></div>
    <span class="bar-pct">0.0%</span>
  `;
  probBarsEl.appendChild(row);
  barRows.push({
    row,
    fill: row.querySelector(".bar-fill"),
    pct: row.querySelector(".bar-pct"),
  });
}

function setStatus(_state, _text) {
  // Status indicator removed per UI preference
}

function resetCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  hasDrawn = false;
  history = [];
  canvasHint.classList.remove("hide");
  undoBtn.disabled = true;
  resetPredictionUI();
}

function resetPredictionUI() {
  predictedDigitEl.textContent = "?";
  confidenceValueEl.textContent = "—";
  inferenceTimeEl.textContent = "—";
  barRows.forEach(({ row, fill, pct }) => {
    row.classList.remove("top");
    fill.style.width = "0%";
    pct.textContent = "0.0%";
  });
}

function saveSnapshot() {
  const snap = ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height);
  history.push(snap);
  if (history.length > 20) history.shift();
  undoBtn.disabled = history.length === 0;
}

function undo() {
  if (history.length === 0) return;
  const prev = history.pop();
  ctx.putImageData(prev, 0, 0);
  undoBtn.disabled = history.length === 0;

  if (!canvasHasInk()) {
    hasDrawn = false;
    canvasHint.classList.remove("hide");
    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, 28, 28);
    resetPredictionUI();
  } else if (liveToggle.checked && session) {
    runPrediction();
  }
}

function canvasHasInk() {
  const data = ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] > 20) return true;
  }
  return false;
}

function getCanvasPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (drawCanvas.width / rect.width),
    y: (e.clientY - rect.top) * (drawCanvas.height / rect.height),
  };
}

function startDraw(e) {
  if (e.button !== undefined && e.button !== 0 && e.pointerType === "mouse") return;
  e.preventDefault();
  saveSnapshot();
  isDrawing = true;
  hasDrawn = true;
  canvasHint.classList.add("hide");
  const { x, y } = getCanvasPoint(e);
  lastX = x;
  lastY = y;

  // Draw initial dot
  const r = Number(brushSizeInput.value) / 2;
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();

  drawCanvas.setPointerCapture(e.pointerId);
}

function moveDraw(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const { x, y } = getCanvasPoint(e);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Number(brushSizeInput.value);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(lastX, lastY);
  ctx.lineTo(x, y);
  ctx.stroke();
  lastX = x;
  lastY = y;

  if (liveToggle.checked && session) {
    clearTimeout(predictTimer);
    predictTimer = setTimeout(runPrediction, 80);
  }
}

function endDraw(e) {
  if (!isDrawing) return;
  isDrawing = false;
  try {
    drawCanvas.releasePointerCapture(e.pointerId);
  } catch {
    // Ignore if capture was already released
  }
  if (liveToggle.checked && session) {
    clearTimeout(predictTimer);
    runPrediction();
  }
}

drawCanvas.addEventListener("pointerdown", startDraw);
drawCanvas.addEventListener("pointermove", moveDraw);
drawCanvas.addEventListener("pointerup", endDraw);
drawCanvas.addEventListener("pointercancel", endDraw);

brushSizeInput.addEventListener("input", () => {
  brushSizeVal.textContent = `${brushSizeInput.value}px`;
});

predictBtn.addEventListener("click", runPrediction);
undoBtn.addEventListener("click", undo);
clearBtn.addEventListener("click", resetCanvas);

document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && session && hasDrawn) {
    runPrediction();
  } else if (e.key === "Escape" || (e.key.toLowerCase() === "c" && !e.ctrlKey && !e.metaKey)) {
    resetCanvas();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    undo();
  }
});

/**
 * Preprocess drawing canvas to MNIST-format Float32Array [1 * 1 * 28 * 28]:
 *  1. Find bounding box of ink pixels.
 *  2. Crop & resize preserving aspect ratio so max side = 20px.
 *  3. Compute center of mass and place digit centered at (14, 14) in 28x28 frame.
 *  4. Render 28x28 preview canvas and normalize with (x / 255 - mean) / std.
 */
function preprocessCanvas() {
  const w = drawCanvas.width;
  const h = drawCanvas.height;
  const imgData = ctx.getImageData(0, 0, w, h).data;

  const threshold = 20;
  let minX = w, minY = h, maxX = -1, maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const val = imgData[(y * w + x) * 4];
      if (val > threshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return null;
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;

  // Resize cropped region to fit inside 20x20 preserving aspect ratio
  const scale = 20 / Math.max(cropW, cropH);
  const newW = Math.max(1, Math.round(cropW * scale));
  const newH = Math.max(1, Math.round(cropH * scale));

  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = newW;
  tempCanvas.height = newH;
  const tempCtx = tempCanvas.getContext("2d");
  tempCtx.imageSmoothingEnabled = true;
  tempCtx.imageSmoothingQuality = "high";
  tempCtx.drawImage(drawCanvas, minX, minY, cropW, cropH, 0, 0, newW, newH);

  // Place resized digit into an intermediate 28x28 canvas centered geometrically
  const midCanvas = document.createElement("canvas");
  midCanvas.width = 28;
  midCanvas.height = 28;
  const midCtx = midCanvas.getContext("2d");
  midCtx.fillStyle = "#000000";
  midCtx.fillRect(0, 0, 28, 28);
  const offsetX = Math.floor((28 - newW) / 2);
  const offsetY = Math.floor((28 - newH) / 2);
  midCtx.drawImage(tempCanvas, offsetX, offsetY);

  // Compute center of mass to shift digit to (14, 14)
  const midData = midCtx.getImageData(0, 0, 28, 28).data;
  let sumMass = 0, sumX = 0, sumY = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const m = midData[(y * 28 + x) * 4];
      if (m > 0) {
        sumMass += m;
        sumX += x * m;
        sumY += y * m;
      }
    }
  }

  let shiftX = 0;
  let shiftY = 0;
  if (sumMass > 0) {
    shiftX = Math.round(14 - sumX / sumMass);
    shiftY = Math.round(14 - sumY / sumMass);
    shiftX = Math.max(-4, Math.min(4, shiftX));
    shiftY = Math.max(-4, Math.min(4, shiftY));
  }

  // Render final centered 28x28 image onto preview canvas
  previewCtx.fillStyle = "#000000";
  previewCtx.fillRect(0, 0, 28, 28);
  previewCtx.drawImage(midCanvas, shiftX, shiftY);

  const finalData = previewCtx.getImageData(0, 0, 28, 28).data;
  const input = new Float32Array(28 * 28);
  for (let i = 0; i < 28 * 28; i++) {
    const pixel = finalData[i * 4] / 255.0;
    input[i] = (pixel - MNIST_MEAN) / MNIST_STD;
  }
  return input;
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  const probs = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    probs[i] = exps[i] / sum;
  }
  return probs;
}

async function runPrediction() {
  if (!session) return;
  const inputArray = preprocessCanvas();
  if (!inputArray) {
    resetPredictionUI();
    return;
  }

  try {
    const t0 = performance.now();
    const tensor = new ort.Tensor("float32", inputArray, [1, 1, 28, 28]);
    const inputName = session.inputNames[0];
    const results = await session.run({ [inputName]: tensor });
    const outputName = session.outputNames[0];
    const logits = results[outputName].data;
    const elapsed = performance.now() - t0;

    const probs = softmax(logits);
    let bestDigit = 0;
    let bestProb = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        bestDigit = i;
      }
    }

    predictedDigitEl.textContent = String(bestDigit);
    confidenceValueEl.textContent = `${(bestProb * 100).toFixed(1)}%`;
    inferenceTimeEl.textContent = `${elapsed.toFixed(1)} ms`;

    barRows.forEach(({ row, fill, pct }, d) => {
      const p = probs[d] * 100;
      row.classList.toggle("top", d === bestDigit);
      fill.style.width = `${p.toFixed(2)}%`;
      pct.textContent = `${p.toFixed(1)}%`;
    });
  } catch (err) {
    console.error("Inference error:", err);
    setStatus("error", "Inference error");
  }
}

async function loadModelFromSource(source, label) {
  try {
    setStatus("loading", `Loading ${label}…`);
    // Configure WASM paths from the same jsDelivr CDN version
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;

    session = await ort.InferenceSession.create(source, {
      executionProviders: ["wasm"],
    });
    setStatus("ready", "Model ready");
    missingModelNotice.classList.add("hidden");
    predictBtn.disabled = false;

    if (hasDrawn && liveToggle.checked) {
      runPrediction();
    }
  } catch (err) {
    console.warn("Could not load model:", err);
    session = null;
    predictBtn.disabled = true;
    setStatus("error", "model.onnx missing");
    missingModelNotice.classList.remove("hidden");
  }
}

modelFileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buffer = await file.arrayBuffer();
  await loadModelFromSource(new Uint8Array(buffer), file.name);
});

// Initialize
resetCanvas();
loadModelFromSource(MODEL_URL, "model.onnx");
