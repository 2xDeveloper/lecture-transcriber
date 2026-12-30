/*
 * Lecture Transcriber front-end.
 * Uploads via XHR (so we get real upload progress) and polls job status.
 */

const el = (id) => document.getElementById(id);

const dropzone = el("dropzone");
const fileInput = el("file-input");
const chooseBtn = el("choose-btn");
const fileMeta = el("file-meta");
const fileNameEl = el("file-name");
const fileSizeEl = el("file-size");
const fileDurationEl = el("file-duration");
const removeFileBtn = el("remove-file");

const modelSelect = el("model-select");
const languageSelect = el("language-select");
const paragraphsToggle = el("paragraphs-toggle");
const modelNote = el("model-note");

const transcribeBtn = el("transcribe-btn");
const cancelBtn = el("cancel-btn");
const alertBox = el("alert");

const engineDot = el("engine-dot");
const engineGpu = el("engine-gpu");
const engineMode = el("engine-mode");
const engineModel = el("engine-model");
const engineWarning = el("engine-warning");

const progressCard = el("progress-card");
const progressStage = el("progress-stage");
const progressPercent = el("progress-percent");
const progressFill = el("progress-fill");
const progressBarOuter = el("progress-bar-outer");
const progressDetail = el("progress-detail");
const progressElapsed = el("progress-elapsed");
const steps = el("steps");

const transcriptCard = el("transcript-card");
const transcriptBox = el("transcript");
const transcriptCount = el("transcript-count");
const transcriptSaved = el("transcript-saved");
const copyBtn = el("copy-btn");
const newBtn = el("new-btn");

const STEP_ORDER = [
  "uploading",
  "preparing",
  "loading_model",
  "transcribing",
  "finalizing",
  "complete",
];

// Remembering the job id lets a refresh reattach to work already in progress.
const STORAGE_KEY = "lecture-transcriber-job";

const state = {
  file: null,
  jobId: null,
  poll: null,
  upload: null,
  system: null,
  localDuration: null,
  busy: false,
};

/* ------------------------------------------------------------ formatting */

function humanSize(bytes) {
  if (!bytes && bytes !== 0) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = bytes;
  let i = 0;
  while (size >= 1024 && i < units.length - 1) {
    size /= 1024;
    i += 1;
  }
  const digits = i <= 1 ? 0 : 1;
  return `${size.toFixed(digits)} ${units[i]}`;
}

function clock(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return "-";
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  return h ? `${h}:${mm}:${String(s).padStart(2, "0")}` : `${mm}:${String(s).padStart(2, "0")}`;
}

function showAlert(message, kind = "error") {
  alertBox.textContent = message;
  alertBox.className = kind === "warning" ? "alert alert--warning" : "alert";
  alertBox.hidden = false;
}

function clearAlert() {
  alertBox.hidden = true;
  alertBox.textContent = "";
}

/* ---------------------------------------------------------- system info */

async function loadSystemInfo() {
  try {
    const response = await fetch("/api/system");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const info = await response.json();
    state.system = info;

    engineGpu.textContent = info.gpu_name || (info.cuda_available ? "CUDA GPU" : "CPU");
    engineMode.textContent = info.cuda_available
      ? `CUDA · ${info.compute_type}`
      : "CPU · GPU acceleration unavailable";
    engineDot.classList.toggle("is-gpu", info.cuda_available);
    engineDot.classList.toggle("is-cpu", !info.cuda_available);

    if (!info.cuda_available && info.error) {
      engineWarning.textContent = `GPU acceleration unavailable, using the CPU. ${info.error}`;
      engineWarning.hidden = false;
    }
    if (!info.ffmpeg_available) {
      showAlert(
        'FFmpeg was not found. Open a terminal, run "winget install Gyan.FFmpeg", then restart this app.',
        "warning"
      );
    }
    updateModelLabels();
  } catch (error) {
    engineGpu.textContent = "Engine status unavailable";
    engineMode.textContent = "Could not reach the local server";
    console.error(error);
  }
}

function updateModelLabels() {
  const key = modelSelect.value;
  const model = state.system && state.system.models ? state.system.models[key] : null;
  // "Large V3 (best accuracy)" -> "Whisper Large V3"
  const label = modelSelect.options[modelSelect.selectedIndex].text.split("(")[0];
  engineModel.textContent = `Whisper ${label.trim()}`;
  if (!model) {
    modelNote.textContent = "";
    return;
  }
  modelNote.textContent = model.cached
    ? `${key} is downloaded and ready (about ${model.approx_size}).`
    : `${key} is not downloaded yet. The first run will fetch about ${model.approx_size} once.`;
}

/* ------------------------------------------------------- file selection */

function extensionOf(name) {
  const index = name.lastIndexOf(".");
  return index === -1 ? "" : name.slice(index).toLowerCase();
}

function selectFile(file) {
  if (!file) return;
  const allowed = state.system ? state.system.supported_extensions : null;
  const ext = extensionOf(file.name);
  if (allowed && !allowed.includes(ext)) {
    showAlert(`${ext || "That file"} is not a supported format. Try MP4, MOV, MKV, WEBM, M4V, MP3, WAV or M4A.`);
    return;
  }

  clearAlert();
  state.file = file;
  state.localDuration = null;

  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = humanSize(file.size);
  fileDurationEl.hidden = true;
  fileMeta.hidden = false;
  dropzone.classList.add("is-hidden");
  transcribeBtn.disabled = false;

  probeDurationLocally(file);
}

/* Reads duration straight from the browser so it shows before uploading. */
function probeDurationLocally(file) {
  const url = URL.createObjectURL(file);
  const probe = document.createElement("video");
  probe.preload = "metadata";
  probe.muted = true;

  const done = () => {
    URL.revokeObjectURL(url);
    probe.remove();
  };

  probe.onloadedmetadata = () => {
    if (Number.isFinite(probe.duration) && probe.duration > 0) {
      state.localDuration = probe.duration;
      fileDurationEl.textContent = `Duration: ${clock(probe.duration)}`;
      fileDurationEl.hidden = false;
    }
    done();
  };
  probe.onerror = done;
  probe.src = url;
}

function resetFile() {
  state.file = null;
  state.localDuration = null;
  fileInput.value = "";
  fileMeta.hidden = true;
  removeFileBtn.hidden = false;
  dropzone.classList.remove("is-hidden");
  transcribeBtn.disabled = true;
}

/* ------------------------------------------------------------- progress */

const normaliseStage = (stage) =>
  stage === "downloading_model" ? "loading_model" : stage;

function setSteps(status, history = []) {
  const current = normaliseStage(status);
  const stepIndex = STEP_ORDER.indexOf(current);
  // The server's stage history covers stages that finished between two polls.
  const visited = new Set(history.map(normaliseStage));

  [...steps.children].forEach((li) => {
    const step = li.dataset.step;
    const index = STEP_ORDER.indexOf(step);
    const done = status === "complete" || (stepIndex > -1 && index < stepIndex) || (visited.has(step) && step !== current);
    li.classList.toggle("is-active", step === current && status !== "complete");
    li.classList.toggle("is-done", done);
  });
}

function renderProgress(job) {
  progressCard.hidden = false;
  progressStage.textContent = job.stage_label;
  setSteps(job.status, job.stages || []);

  const indeterminate = job.status === "preparing" || job.status === "loading_model";
  progressFill.classList.toggle("is-indeterminate", indeterminate);

  const percent = Math.round((job.progress || 0) * 100);
  if (indeterminate) {
    progressPercent.textContent = "";
  } else {
    progressPercent.textContent = `${percent}%`;
    progressFill.style.width = `${percent}%`;
  }
  progressBarOuter.setAttribute("aria-valuenow", String(percent));

  if (job.status === "transcribing" && job.duration) {
    progressDetail.textContent = `${clock(job.processed_seconds)} / ${clock(job.duration)} processed`;
  } else {
    progressDetail.textContent = job.message;
  }

  progressElapsed.textContent = clock(job.elapsed);

  // Containers like MKV won't load in a <video> element, so the duration may
  // only become known once ffprobe has looked at the uploaded file.
  if (job.duration && fileDurationEl.hidden) {
    fileDurationEl.textContent = `Duration: ${clock(job.duration)}`;
    fileDurationEl.hidden = false;
  }
}

/* ------------------------------------------------------------ job cycle */

function setBusy(busy) {
  state.busy = busy;
  transcribeBtn.hidden = busy;
  cancelBtn.hidden = !busy;
  modelSelect.disabled = busy;
  languageSelect.disabled = busy;
  removeFileBtn.disabled = busy;
  dropzone.style.pointerEvents = busy ? "none" : "";
}

function startTranscription() {
  if (!state.file || state.busy) return;
  clearAlert();
  transcriptCard.hidden = true;
  transcriptBox.value = "";
  progressFill.style.width = "0%";
  setBusy(true);

  const params = new URLSearchParams({
    filename: state.file.name,
    model: modelSelect.value,
    language: languageSelect.value,
    paragraphs: paragraphsToggle.checked ? "true" : "false",
  });

  const xhr = new XMLHttpRequest();
  state.upload = xhr;
  xhr.open("POST", `/api/jobs?${params.toString()}`);
  xhr.setRequestHeader("Content-Type", "application/octet-stream");

  progressCard.hidden = false;
  progressStage.textContent = "Uploading";
  setSteps("uploading");

  xhr.upload.onprogress = (event) => {
    if (!event.lengthComputable) return;
    const ratio = event.loaded / event.total;
    progressPercent.textContent = `${Math.round(ratio * 100)}%`;
    progressFill.style.width = `${ratio * 100}%`;
    progressDetail.textContent = `${humanSize(event.loaded)} of ${humanSize(event.total)} uploaded`;
  };

  xhr.onload = () => {
    state.upload = null;
    let payload = null;
    try {
      payload = JSON.parse(xhr.responseText);
    } catch (error) {
      payload = null;
    }
    if (xhr.status >= 200 && xhr.status < 300 && payload && payload.job_id) {
      state.jobId = payload.job_id;
      sessionStorage.setItem(STORAGE_KEY, payload.job_id);
      progressFill.style.width = "0%";
      pollJob();
      state.poll = setInterval(pollJob, 900);
    } else {
      failJob((payload && payload.detail) || "The upload failed. Check the terminal for details.");
    }
  };

  xhr.onerror = () => {
    state.upload = null;
    failJob("Lost the connection to the local server. Is it still running?");
  };

  xhr.onabort = () => {
    state.upload = null;
  };

  xhr.send(state.file);
}

function failJob(message) {
  stopPolling();
  setBusy(false);
  progressCard.hidden = true;
  showAlert(message);
}

function stopPolling() {
  if (state.poll) {
    clearInterval(state.poll);
    state.poll = null;
  }
}

async function pollJob() {
  if (!state.jobId) return;
  let job;
  try {
    const response = await fetch(`/api/jobs/${state.jobId}`);
    if (response.status === 404) {
      failJob("That job is no longer available. Try transcribing again.");
      state.jobId = null;
      return;
    }
    job = await response.json();
  } catch (error) {
    console.error(error);
    return; // transient; the next tick will retry
  }

  renderProgress(job);

  if (job.status === "error") {
    stopPolling();
    setBusy(false);
    progressCard.hidden = true;
    showAlert(job.error || "Transcription failed.");
    return;
  }

  if (job.status === "cancelled") {
    stopPolling();
    setBusy(false);
    progressCard.hidden = true;
    showAlert("Transcription cancelled.", "warning");
    return;
  }

  if (job.status === "complete") {
    stopPolling();
    setBusy(false);
    await loadTranscript(job);
  }
}

async function loadTranscript(job) {
  try {
    const response = await fetch(
      `/api/jobs/${state.jobId}/transcript?paragraphs=${paragraphsToggle.checked}`
    );
    const data = await response.json();
    transcriptBox.value = data.text || "";
    transcriptCard.hidden = false;
    const words = (data.text || "").trim().split(/\s+/).filter(Boolean).length;
    transcriptCount.textContent = `${job.segment_count} segments · ${words.toLocaleString()} words · ${clock(job.duration)} of audio`;
    if (data.saved_to) {
      transcriptSaved.textContent = `Also saved to ${data.saved_to}`;
      transcriptSaved.hidden = false;
    }
    transcriptCard.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    console.error(error);
    showAlert("The transcript finished but could not be loaded. Check the transcripts folder.");
  }
}

async function cancelJob() {
  if (state.upload) {
    state.upload.abort();
    state.upload = null;
    setBusy(false);
    progressCard.hidden = true;
    showAlert("Upload cancelled.", "warning");
    return;
  }
  if (!state.jobId) return;
  cancelBtn.disabled = true;
  try {
    await fetch(`/api/jobs/${state.jobId}/cancel`, { method: "POST" });
  } catch (error) {
    console.error(error);
  } finally {
    cancelBtn.disabled = false;
  }
}

async function clearJob() {
  if (state.jobId) {
    try {
      await fetch(`/api/jobs/${state.jobId}`, { method: "DELETE" });
    } catch (error) {
      console.error(error);
    }
  }
  stopPolling();
  state.jobId = null;
  sessionStorage.removeItem(STORAGE_KEY);
  transcriptCard.hidden = true;
  transcriptSaved.hidden = true;
  transcriptBox.value = "";
  progressCard.hidden = true;
  progressFill.style.width = "0%";
  clearAlert();
  resetFile();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* Reattaches to a job still running on the server after a page refresh. */
async function restoreJob() {
  const stored = sessionStorage.getItem(STORAGE_KEY);
  if (!stored) return;

  let job;
  try {
    const response = await fetch(`/api/jobs/${stored}`);
    if (!response.ok) {
      sessionStorage.removeItem(STORAGE_KEY);
      return;
    }
    job = await response.json();
  } catch (error) {
    console.error(error);
    return;
  }

  state.jobId = job.id;

  // The File object is gone after a reload, so describe it from the server.
  fileNameEl.textContent = job.filename;
  fileSizeEl.textContent = job.size_human;
  if (job.duration) {
    fileDurationEl.textContent = `Duration: ${clock(job.duration)}`;
    fileDurationEl.hidden = false;
  }
  fileMeta.hidden = false;
  removeFileBtn.hidden = true;
  dropzone.classList.add("is-hidden");
  if (job.model_size) modelSelect.value = job.model_size;
  paragraphsToggle.checked = Boolean(job.paragraphs);
  updateModelLabels();

  renderProgress(job);

  if (!job.finished) {
    setBusy(true);
    state.poll = setInterval(pollJob, 900);
    return;
  }

  progressCard.hidden = job.status !== "complete";
  transcribeBtn.disabled = true;
  if (job.status === "complete") {
    await loadTranscript(job);
  } else if (job.error) {
    showAlert(job.error);
  }
}

/* --------------------------------------------------------------- events */

chooseBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((type) => {
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    if (!state.busy) dropzone.classList.add("is-dragging");
  });
});

["dragleave", "drop"].forEach((type) => {
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragging");
  });
});

dropzone.addEventListener("drop", (event) => {
  if (state.busy) return;
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  selectFile(file);
});

// Dropping anywhere else should not navigate away from the page.
["dragover", "drop"].forEach((type) => {
  window.addEventListener(type, (event) => {
    if (!dropzone.contains(event.target)) event.preventDefault();
  });
});

removeFileBtn.addEventListener("click", () => {
  clearAlert();
  resetFile();
});

modelSelect.addEventListener("change", updateModelLabels);
transcribeBtn.addEventListener("click", startTranscription);
cancelBtn.addEventListener("click", cancelJob);
newBtn.addEventListener("click", clearJob);

paragraphsToggle.addEventListener("change", async () => {
  if (state.jobId && !transcriptCard.hidden) {
    const response = await fetch(
      `/api/jobs/${state.jobId}/transcript?paragraphs=${paragraphsToggle.checked}`
    );
    const data = await response.json();
    transcriptBox.value = data.text || "";
  }
});

copyBtn.addEventListener("click", async () => {
  const text = transcriptBox.value;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch (error) {
    // Clipboard API needs a secure context; the textarea fallback always works.
    transcriptBox.removeAttribute("readonly");
    transcriptBox.select();
    document.execCommand("copy");
    transcriptBox.setAttribute("readonly", "");
    window.getSelection().removeAllRanges();
  }
  const original = copyBtn.textContent;
  copyBtn.textContent = "Copied!";
  copyBtn.classList.add("btn--copied");
  setTimeout(() => {
    copyBtn.textContent = original;
    copyBtn.classList.remove("btn--copied");
  }, 1800);
});

document.querySelectorAll("[data-download]").forEach((button) => {
  button.addEventListener("click", () => {
    if (!state.jobId) return;
    const fmt = button.dataset.download;
    window.location.href = `/api/jobs/${state.jobId}/download/${fmt}?paragraphs=${paragraphsToggle.checked}`;
  });
});

window.addEventListener("beforeunload", (event) => {
  if (state.busy) {
    event.preventDefault();
    event.returnValue = "";
  }
});

loadSystemInfo().then(restoreJob);
