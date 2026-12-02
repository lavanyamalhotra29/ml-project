// SonoSeg frontend — talks to the FastAPI backend on the same origin.
// To point at a backend on another host, set window.API_BASE before this script.
const API = (window.API_BASE || "").replace(/\/$/, "");
const $ = (id) => document.getElementById(id);

const state = { file: null, result: null, view: "overlay", modelReady: false };

const el = {
  fileInput: $("file-input"), dropzone: $("dropzone"), dropEmpty: $("drop-empty"),
  preview: $("preview"), fileMeta: $("file-meta"),
  threshold: $("threshold"), thresholdVal: $("threshold-val"),
  analyzeBtn: $("analyze-btn"), resetBtn: $("reset-btn"),
  spinner: document.querySelector("#analyze-btn .spinner"),
  btnLabel: document.querySelector("#analyze-btn .btn-label"),
  error: $("error"), banner: $("model-banner"),
  status: $("status"), statusText: $("status-text"),
  resultEmpty: $("result-empty"), result: $("result"), verdict: $("verdict"),
  viewer: $("viewer"), viewImg: $("view-img"), viewerGrid: $("viewer-grid"),
};

// ------------------------------------------------------------ health / model info
async function checkHealth() {
  try {
    const r = await fetch(`${API}/api/health`);
    const h = await r.json();
    state.modelReady = h.model_loaded;
    if (h.model_loaded) {
      setStatus("ok", "Model ready");
      el.banner.classList.add("hidden");
    } else {
      setStatus("warn", "No weights");
      el.banner.innerHTML = `<strong>Model weights not loaded.</strong> ${escapeHtml(h.error || "")}`;
      el.banner.classList.remove("hidden");
    }
  } catch {
    setStatus("err", "Backend offline");
  }
  updateButtons();
}

function setStatus(kind, text) {
  el.status.className = `status status-${kind}`;
  el.statusText.textContent = text;
}

async function loadModelInfo() {
  try {
    const info = await (await fetch(`${API}/api/model-info`)).json();
    const labels = { overall_val: "Overall (val)", malignant: "Malignant", benign: "Benign", normal: "Normal" };
    $("metrics-body").innerHTML = Object.entries(info.metrics).map(([k, m]) => `
      <tr><td>${labels[k] || k}</td>
        <td>${m.dice.toFixed(4)}<span class="bar" style="width:${Math.round(m.dice * 50)}px"></span></td>
        <td>${m.iou.toFixed(4)}</td><td>${m.accuracy.toFixed(4)}</td></tr>`).join("");
    $("components").innerHTML = info.components.map((c) => `<li>${escapeHtml(c)}</li>`).join("");
    const t = info.training;
    const kv = {
      Parameters: info.parameters.toLocaleString(), Input: info.input, Loss: t.loss,
      Optimizer: t.optimizer, "Batch size": t.batch_size, Augmentation: t.augmentation,
      "Train / val images": `${t.train_images} / ${t.val_images}`,
    };
    $("train-info").innerHTML = Object.entries(kv).map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("");
  } catch {
    $("metrics-body").innerHTML = `<tr><td colspan="4" class="muted">Could not load model info.</td></tr>`;
  }
}

// ------------------------------------------------------------ file handling
function setFile(file) {
  hideError();
  if (!file) return;
  if (!/^image\/(png|jpe?g|bmp)$/.test(file.type)) return showError("Please choose a PNG, JPG or BMP image.");
  if (file.size > 10 * 1024 * 1024) return showError("File is larger than 10 MB.");
  state.file = file;
  const url = URL.createObjectURL(file);
  el.preview.src = url;
  el.preview.classList.remove("hidden");
  el.dropEmpty.classList.add("hidden");
  el.fileMeta.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  el.fileMeta.classList.remove("hidden");
  updateButtons();
}

el.fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.remove("drag");
}));
el.dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

el.threshold.addEventListener("input", () => {
  el.thresholdVal.textContent = Number(el.threshold.value).toFixed(2);
});
// re-run automatically when the threshold changes after a result exists
el.threshold.addEventListener("change", () => { if (state.result && state.file) analyze(); });

el.resetBtn.addEventListener("click", () => {
  state.file = null; state.result = null;
  el.fileInput.value = "";
  el.preview.classList.add("hidden"); el.preview.removeAttribute("src");
  el.dropEmpty.classList.remove("hidden");
  el.fileMeta.classList.add("hidden");
  el.result.classList.add("hidden"); el.resultEmpty.classList.remove("hidden");
  hideError(); updateButtons();
});

function updateButtons() {
  el.analyzeBtn.disabled = !state.file || !state.modelReady;
  el.resetBtn.disabled = !state.file;
}

// ------------------------------------------------------------ predict
el.analyzeBtn.addEventListener("click", analyze);

async function analyze() {
  if (!state.file) return;
  hideError(); setLoading(true);
  const fd = new FormData();
  fd.append("file", state.file);
  fd.append("threshold", el.threshold.value);
  try {
    const r = await fetch(`${API}/api/predict`, { method: "POST", body: fd });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(formatError(data) || `Request failed (${r.status})`);
    state.result = data;
    renderResult(data);
  } catch (err) {
    showError(err.message || "Something went wrong.");
  } finally {
    setLoading(false);
  }
}

function formatError(data) {
  if (!data || !data.detail) return "";
  if (typeof data.detail === "string") return data.detail;
  return data.detail.map((d) => d.msg).join("; ");
}

function renderResult(d) {
  el.resultEmpty.classList.add("hidden");
  el.result.classList.remove("hidden");

  el.verdict.className = `verdict ${d.lesion_detected ? "pos" : "neg"}`;
  el.verdict.innerHTML = d.lesion_detected
    ? `<span class="badge"></span><div>Lesion region detected<small>${d.num_regions} region${d.num_regions > 1 ? "s" : ""} covering ${d.lesion_area_pct}% of the image</small></div>`
    : `<span class="badge"></span><div>No lesion region detected<small>No pixels exceeded the ${d.threshold.toFixed(2)} threshold</small></div>`;

  $("s-area").textContent = `${d.lesion_area_pct}%`;
  $("s-regions").textContent = d.num_regions;
  $("s-conf").textContent = d.lesion_detected ? pct(d.mean_probability_in_mask) : "–";
  $("s-max").textContent = pct(d.max_probability);
  $("s-bbox").textContent = d.bbox ? `${d.bbox[2]}×${d.bbox[3]} px` : "–";
  $("s-time").textContent = `${d.inference_ms} ms`;

  $("g-original").src = d.original_png;
  $("g-mask").src = d.mask_png;
  $("g-heatmap").src = d.heatmap_png;
  $("g-overlay").src = d.overlay_png;
  setView(state.view);
}

const pct = (v) => `${(v * 100).toFixed(1)}%`;

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setView(t.dataset.view)));

function setView(view) {
  state.view = view;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
  if (!state.result) return;
  const grid = view === "grid";
  el.viewer.classList.toggle("hidden", grid);
  el.viewerGrid.classList.toggle("hidden", !grid);
  if (!grid) el.viewImg.src = state.result[`${view}_png`];
}

function download(dataUrl, suffix) {
  const a = document.createElement("a");
  const base = (state.file?.name || "image").replace(/\.[^.]+$/, "");
  a.href = dataUrl; a.download = `${base}_${suffix}.png`; a.click();
}
$("download-btn").addEventListener("click", () => state.result && download(state.result.overlay_png, "overlay"));
$("download-mask-btn").addEventListener("click", () => state.result && download(state.result.mask_png, "mask"));

// ------------------------------------------------------------ helpers
function setLoading(on) {
  el.analyzeBtn.disabled = on || !state.file || !state.modelReady;
  el.spinner.classList.toggle("hidden", !on);
  el.btnLabel.textContent = on ? "Analyzing…" : "Run segmentation";
}
function showError(msg) { el.error.textContent = msg; el.error.classList.remove("hidden"); }
function hideError() { el.error.classList.add("hidden"); }
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

checkHealth();
loadModelInfo();
setInterval(() => { if (!state.modelReady) checkHealth(); }, 10000);
