/**
 * main.js — Application controller for Sign-to-Text Lab (Checkpoint 1).
 *
 * Coordinates four clean pieces:
 *   1. camera.js      — opens/stops the user's webcam stream
 *   2. handTracker.js — runs MediaPipe HandLandmarker locally on each video frame
 *   3. renderer.js    — draws the mirrored video + 21-point hand skeleton onto <canvas>
 *   4. ui.js          — updates HUD pills and the "What the AI Sees" inspector panel
 */

import { startWebcam, stopWebcam } from "./camera.js";
import { createHandLandmarker, detectHandsOnFrame } from "./handTracker.js";
import { clearCanvas, observeCanvasSize, renderFrame } from "./renderer.js";
import { GestureDataset, extractFeatureVector } from "./dataset.js";
import {
  SEQUENCE_LENGTH,
  clearTrainedBrain,
  loadTrainedBrain,
  predictSequence,
  saveTrainedBrain,
  trainGestureModel,
} from "./model.js";
import {
  getUIElements,
  setAppViewState,
  updateHudTelemetry,
  updateInspector,
  renderDatasetClasses,
  renderSelectedClassClips,
  updateStorageBadge,
  updateTrainReadiness,
  updateTrainingMetrics,
  updateLivePredictionUI,
  renderSentenceStrip,
} from "./ui.js";

// Progressive enhancement for <input type="checkbox" switch> on browsers without native support
if (!("switch" in HTMLInputElement.prototype)) {
  import("input-switch-polyfill");
}

const videoEl = document.getElementById("webcam-video");
const canvasEl = document.getElementById("overlay-canvas");
const ctx = canvasEl.getContext("2d", { alpha: false });
const ui = getUIElements();
const dataset = new GestureDataset();

// Keep canvas resolution crisp whenever the browser window resizes
observeCanvasSize(canvasEl);

// Central app state
const state = {
  handLandmarker: null,
  mediaStream: null,
  isRunning: false,
  isStarting: false,
  rafId: null,

  // Frame tracking prevents MediaPipe from processing the exact same webcam frame twice
  lastVideoTime: -1,
  lastTimestampMs: 0,

  // Smoothed FPS telemetry
  smoothedFps: 0,
  lastFpsFrameTime: 0,
  lastLatencyMs: 0,

  // Latest detected hands & inspector toggle states
  latestHands: [],
  selectedHandIndex: 0,
  wristRelative: false,
  showLandmarkIds: false,

  // Dataset Recording State (Checkpoint 2)
  selectedClass: null,
  isRecording: false,
  isCountingDown: false,
  recordBuffer: [], // Will hold 30 frames
  FRAMES_PER_SEQUENCE: SEQUENCE_LENGTH,

  // Neural Network Training & Live Inference State (Checkpoint 3)
  activeTab: "tab-inspector",
  trainedModel: null,
  trainedLabels: [],
  hasUnsyncedData: false,
  isTraining: false,
  isLivePredicting: false,
  confidenceThreshold: 0.75,
  liveFrameBuffer: [], // Rolling 60-frame sliding window for real-time sign prediction
  framesSinceLastPredict: 0,
  emptyHandFrames: 0,

  // Live Sentence Strip State (wall-clock stability & cooldown)
  sentenceWords: [],
  candidateLabel: null,
  candidateStartTime: 0,
  lastAppendedWord: null,
  lastAppendedTime: 0,
};

/**
 * Start (or restart) the camera and MediaPipe pipeline.
 */
async function startSession() {
  if (state.isRunning || state.isStarting) return;
  state.isStarting = true;

  try {
    // Step 1: Load MediaPipe HandLandmarker once and cache it for instant restarts
    if (!state.handLandmarker) {
      setAppViewState(ui, "loading", {
        title: "Loading Hand Landmarker…",
        subtitle: "Downloading MediaPipe WASM runtime and 21-point hand model locally.",
      });
      const { landmarker } = await createHandLandmarker();
      state.handLandmarker = landmarker;
    }

    // Step 2: Request webcam access via getUserMedia
    setAppViewState(ui, "loading", {
      title: "Requesting Camera Access…",
      subtitle: "Allow webcam permission in your browser prompt to start live tracking.",
    });
    state.mediaStream = await startWebcam(videoEl);

    // Step 3: Enter live tracking state and start the animation loop
    state.isRunning = true;
    state.lastVideoTime = -1;
    state.lastFpsFrameTime = 0;
    state.smoothedFps = 0;
    setAppViewState(ui, "active");

    state.rafId = requestAnimationFrame(processVideoLoop);
  } catch (err) {
    stopWebcam(state.mediaStream, videoEl);
    state.mediaStream = null;
    state.isRunning = false;

    const isModelError = !err?.code;
    setAppViewState(ui, "error", {
      title: isModelError ? "Model Failed to Load" : err.title,
      message: isModelError
        ? "Could not load MediaPipe assets. Check your internet connection for the initial model download, then click Retry."
        : err.message,
    });
  } finally {
    state.isStarting = false;
  }
}

/**
 * Cleanly stop the webcam stream, cancel the animation loop, and clear the canvas.
 */
function stopSession() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }

  state.isRunning = false;
  state.isRecording = false;
  state.isCountingDown = false;
  state.latestHands = [];
  if (ui.recordHud) {
    ui.recordHud.hidden = true;
    ui.recordHud.classList.remove("is-countdown", "is-recording", "is-saved");
  }
  stopWebcam(state.mediaStream, videoEl);
  state.mediaStream = null;

  clearCanvas(ctx);
  setAppViewState(ui, "idle");
}

/**
 * Main real-time video-frame loop powered by requestAnimationFrame.
 *
 * WHY THIS LOOP IS STRUCTURED THIS WAY:
 * 1. `requestAnimationFrame` fires in sync with your monitor (typically 60 times/sec),
 *    while most webcams deliver new frames at ~30 times/sec.
 * 2. Checking `videoEl.currentTime !== state.lastVideoTime` ensures we ONLY run
 *    MediaPipe inference when a brand-new webcam frame has actually arrived—saving
 *    battery/CPU and preventing duplicate-frame errors.
 * 3. We still redraw the canvas cleanly so resizing or toggling Landmark IDs feels instant.
 */
function processVideoLoop(nowMs) {
  if (!state.isRunning) return;

  const hasNewVideoFrame =
    videoEl.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
    videoEl.currentTime !== state.lastVideoTime;

  if (hasNewVideoFrame && state.handLandmarker) {
    state.lastVideoTime = videoEl.currentTime;

    // MediaPipe VIDEO mode requires timestamps to strictly increase on every call
    const safeTimestamp = Math.max(Math.round(nowMs), state.lastTimestampMs + 1);
    state.lastTimestampMs = safeTimestamp;

    // Run 21-point hand detection on the fresh camera frame
    const { hands, latencyMs } = detectHandsOnFrame(
      state.handLandmarker,
      videoEl,
      safeTimestamp
    );

    state.latestHands = hands;
    state.lastLatencyMs = latencyMs;

    // Calculate exponentially smoothed FPS across newly processed camera frames
    if (state.lastFpsFrameTime > 0) {
      const deltaMs = nowMs - state.lastFpsFrameTime;
      if (deltaMs > 0) {
        const instantFps = 1000 / deltaMs;
        state.smoothedFps =
          state.smoothedFps === 0
            ? instantFps
            : state.smoothedFps * 0.85 + instantFps * 0.15;
      }
    }
    state.lastFpsFrameTime = nowMs;

    // Update HUD pills and right-side Landmark Inspector
    updateHudTelemetry(ui, {
      fps: state.smoothedFps,
      handCount: hands.length,
      latencyMs,
    });
    updateInspector(ui, hands, {
      wristRelative: state.wristRelative,
      selectedHandIndex: state.selectedHandIndex,
    });

    // -------------------------------------------------------------
    // RECORDING ENGINE (Checkpoint 2)
    // -------------------------------------------------------------
    if (state.isRecording && !state.isCountingDown) {
      // 1. Extract 126-length feature vector from the raw hands
      const vector = extractFeatureVector(hands);
      
      // 2. Add it to our buffer
      state.recordBuffer.push(vector);
      
      // 3. Update the UI Progress Bar & Viewport Recording HUD
      const progressPct = (state.recordBuffer.length / state.FRAMES_PER_SEQUENCE) * 100;
      ui.recordProgress.style.width = `${progressPct}%`;
      ui.recordStatus.textContent = `Recording… ${state.recordBuffer.length}/${state.FRAMES_PER_SEQUENCE}`;
      if (ui.recordHudValue) {
        ui.recordHudValue.textContent = `${state.recordBuffer.length} / ${state.FRAMES_PER_SEQUENCE}`;
      }

      // 4. Check if we hit 60 frames
      if (state.recordBuffer.length >= state.FRAMES_PER_SEQUENCE) {
        // Save to dataset and stop recording
        dataset.addSequence(state.selectedClass, [...state.recordBuffer]);
        if (state.trainedModel) state.hasUnsyncedData = true;
        stopRecording();
      }
    }

    // -------------------------------------------------------------
    // LIVE INFERENCE ENGINE (Checkpoint 3 — active ONLY on 3. Brain tab)
    // -------------------------------------------------------------
    if (
      state.activeTab === "tab-brain" &&
      state.isLivePredicting &&
      state.trainedModel &&
      !state.isRecording &&
      !state.isTraining
    ) {
      if (hands.length > 0) {
        state.emptyHandFrames = 0;

        // Maintain a rolling 30-frame window of wrist-relative hand geometry
        state.liveFrameBuffer.push(extractFeatureVector(hands));
        if (state.liveFrameBuffer.length > SEQUENCE_LENGTH) {
          state.liveFrameBuffer.shift();
        }

        // Run inference every 3 new frames (~10 predictions/sec) once the window is full
        state.framesSinceLastPredict += 1;
        if (
          state.liveFrameBuffer.length === SEQUENCE_LENGTH &&
          state.framesSinceLastPredict >= 3
        ) {
          state.framesSinceLastPredict = 0;
          const prediction = predictSequence(
            state.trainedModel,
            state.trainedLabels,
            state.liveFrameBuffer
          );
          updateLivePredictionUI(ui, prediction, {
            isPredicting: true,
            threshold: state.confidenceThreshold,
            labels: state.trainedLabels,
            pendingLabels: getPendingUntrainedLabels(),
          });
          handleSentenceAppend(prediction);
        }
      } else {
        // If no hands are visible for ~0.5s, clear stale frames so old guesses don't stick
        // and allow the next sign to cleanly append even if it's the same word
        state.emptyHandFrames += 1;
        if (state.emptyHandFrames === 15) {
          state.liveFrameBuffer = [];
          state.candidateLabel = null;
          state.candidateStartTime = 0;
          state.lastAppendedWord = null;
          updateLivePredictionUI(ui, null, {
            isPredicting: true,
            threshold: state.confidenceThreshold,
            labels: state.trainedLabels,
            pendingLabels: getPendingUntrainedLabels(),
          });
        }
      }
    }
  }

  // Paint the mirrored webcam feed + skeletal overlay onto the canvas
  renderFrame(ctx, videoEl, state.latestHands, {
    showLandmarkIds: state.showLandmarkIds,
  });

  state.rafId = requestAnimationFrame(processVideoLoop);
}

// ============================================================================
// Data Recorder Lifecycle
// ============================================================================

async function startRecording() {
  if (!state.selectedClass || state.isRecording) return;

  const delaySeconds = Number(ui.countdownSelect?.value ?? 1);

  state.isRecording = true;
  state.isCountingDown = delaySeconds > 0;
  ui.recordBtn.disabled = true;
  ui.undoClipBtn.disabled = true;
  ui.recordProgress.style.width = "0%";

  // Smooth real-time countdown (updates every animation frame in 0.1s increments)
  if (delaySeconds > 0) {
    const totalMs = delaySeconds * 1000;
    const endTime = performance.now() + totalMs;

    ui.recordProgress.style.transition = "none";
    ui.recordProgress.style.background = "var(--accent-amber)"; // Amber for countdown
    ui.recordProgress.style.width = "100%";

    if (ui.recordHud) {
      ui.recordHud.hidden = false;
      ui.recordHud.classList.remove("is-recording", "is-saved");
      ui.recordHud.classList.add("is-countdown");
      ui.recordHudEyebrow.textContent = `Get Ready · ${state.selectedClass}`;
    }

    await new Promise((resolve) => {
      function tickCountdown() {
        if (!state.isRecording || !state.isCountingDown) {
          resolve();
          return;
        }
        const remainingMs = Math.max(0, endTime - performance.now());
        const remainingSec = (remainingMs / 1000).toFixed(1);
        const pct = (remainingMs / totalMs) * 100;

        ui.recordStatus.textContent = `Starting in ${remainingSec}s…`;
        ui.recordProgress.style.width = `${pct.toFixed(1)}%`;
        if (ui.recordHudValue) {
          ui.recordHudValue.textContent = `${remainingSec}s`;
        }

        if (remainingMs <= 0) {
          resolve();
          return;
        }
        requestAnimationFrame(tickCountdown);
      }
      requestAnimationFrame(tickCountdown);
    });

    if (!state.isRecording) return;
  }

  // Begin capturing 60 consecutive frames (~2 seconds at 30 FPS)
  state.isCountingDown = false;
  state.recordBuffer = [];
  ui.recordProgress.style.transition = "";
  ui.recordProgress.style.width = "0%";
  ui.recordProgress.style.background = "var(--status-emerald)"; // Green for active record
  ui.recordStatus.textContent = `Recording… 0/${state.FRAMES_PER_SEQUENCE}`;

  if (ui.recordHud) {
    ui.recordHud.hidden = false;
    ui.recordHud.classList.remove("is-countdown", "is-saved");
    ui.recordHud.classList.add("is-recording");
    ui.recordHudEyebrow.textContent = `● Recording · ${state.selectedClass}`;
    ui.recordHudValue.textContent = `0 / ${state.FRAMES_PER_SEQUENCE}`;
  }
}

function stopRecording() {
  state.isRecording = false;
  state.isCountingDown = false;
  state.recordBuffer = [];
  ui.recordProgress.style.transition = "";
  ui.recordStatus.textContent = "Saved!";
  ui.recordProgress.style.background = "var(--accent-cyan)";
  ui.recordBtn.disabled = false;

  if (ui.recordHud) {
    ui.recordHud.classList.remove("is-countdown", "is-recording");
    ui.recordHud.classList.add("is-saved");
    ui.recordHudEyebrow.textContent = state.selectedClass || "Clip";
    ui.recordHudValue.textContent = "Saved ✓";
  }

  // Re-render class list and individual clips so the new clip appears immediately
  refreshClassesList();

  setTimeout(() => {
    if (!state.isRecording) {
      ui.recordProgress.style.width = "0%";
      ui.recordStatus.textContent = "Ready";
      if (ui.recordHud) {
        ui.recordHud.hidden = true;
        ui.recordHud.classList.remove("is-countdown", "is-recording", "is-saved");
      }
    }
  }, 1100);
}

/**
 * Return gesture classes that have >= 2 recorded clips but are NOT yet included
 * in the currently trained Brain (so the UI can show them with "Needs training").
 */
function getPendingUntrainedLabels() {
  const trainable = dataset.getTrainableClasses(2);
  return trainable.filter((cls) => !state.trainedLabels.includes(cls));
}

function refreshClassesList() {
  renderDatasetClasses(ui, dataset, state.selectedClass, (cls) => {
    // On Row Select
    state.selectedClass = cls;
    ui.recordBtn.disabled = false;
    refreshClassesList();
  }, (cls) => {
    // On Row Delete
    dataset.removeClass(cls);
    if (state.selectedClass === cls) {
      state.selectedClass = null;
      ui.recordBtn.disabled = true;
    }
    refreshClassesList();
  });

  renderSelectedClassClips(ui, dataset, state.selectedClass, state.isRecording, (clipIndex) => {
    // Delete only this single inaccurate clip — keep the gesture class intact
    dataset.removeSequenceAt(state.selectedClass, clipIndex);
    if (state.trainedModel) state.hasUnsyncedData = true;
    refreshClassesList();
  });

  updateStorageBadge(ui, dataset);
  updateTrainReadiness(
    ui,
    dataset,
    state.isTraining,
    getPendingUntrainedLabels(),
    state.hasUnsyncedData
  );
  syncBrainVisibility();
}

// ============================================================================
// Neural Network Training Lifecycle (Checkpoint 3)
// ============================================================================

async function startModelTraining() {
  if (state.isTraining || state.isRecording) return;

  state.isTraining = true;
  state.isLivePredicting = false;
  ui.livePredictToggle.checked = false;
  ui.livePredictToggle.disabled = true;
  ui.trainModelBtn.disabled = true;
  ui.trainStatus.textContent = "Training…";
  ui.trainProgress.style.width = "0%";
  ui.trainProgress.style.background = "var(--accent-cyan)";
  updateLivePredictionUI(ui, null, {
    isPredicting: false,
    threshold: state.confidenceThreshold,
    labels: state.trainedLabels,
  });

  // Dispose any previously trained model to free GPU memory cleanly
  if (state.trainedModel) {
    state.trainedModel.dispose();
    state.trainedModel = null;
  }

  const epochs = Number(ui.epochsSelect.value) || 30;

  try {
    const result = await trainGestureModel(dataset, {
      epochs,
      onEpochEnd: (metrics) => {
        updateTrainingMetrics(ui, metrics);
        ui.trainStatus.textContent = `Epoch ${metrics.epoch}/${metrics.totalEpochs}`;
      },
    });

    state.trainedModel = result.model;
    state.trainedLabels = result.labels;
    state.hasUnsyncedData = false;
    state.liveFrameBuffer = [];
    state.framesSinceLastPredict = 0;

    // Auto-save the trained brain (~130 KB) into browser IndexedDB for instant reload
    const saved = await saveTrainedBrain(result.model, result.labels, {
      valAcc: result.finalValAcc,
      trainCount: result.trainCount,
      valCount: result.valCount,
    });

    ui.trainProgress.style.background = "var(--status-emerald)";
    ui.trainStatus.textContent = saved
      ? `Saved (${result.trainCount} train / ${result.valCount} val)`
      : `Trained (${result.trainCount} train / ${result.valCount} val)`;
    ui.clearBrainBtn.hidden = false;

    // Automatically turn on Live Sign Prediction so the user can test right away!
    ui.livePredictToggle.disabled = false;
    ui.livePredictToggle.checked = true;
    state.isLivePredicting = true;
    syncBrainVisibility();
  } catch (err) {
    console.error("Model training failed:", err);
    ui.trainStatus.textContent = err?.message || "Training failed";
  } finally {
    state.isTraining = false;
    updateTrainReadiness(
      ui,
      dataset,
      state.isTraining,
      getPendingUntrainedLabels(),
      state.hasUnsyncedData
    );
  }
}

/**
 * Show the Translated Sentence Strip and floating LIVE TRANSLATION HUD ONLY
 * when on the "3. Brain" tab so recording in "2. Data" stays 100% distraction-free.
 */
function syncBrainVisibility() {
  const onBrainTab = state.activeTab === "tab-brain";
  ui.sentenceStrip.hidden = !onBrainTab;

  const showLiveHud = onBrainTab && state.isLivePredicting && Boolean(state.trainedModel);
  updateLivePredictionUI(ui, null, {
    isPredicting: showLiveHud,
    threshold: state.confidenceThreshold,
    labels: state.trainedLabels,
    pendingLabels: getPendingUntrainedLabels(),
  });
  renderSentenceStrip(ui, state.sentenceWords, Boolean(state.trainedModel));
}

/**
 * Wall-Clock Stability-Filtered Sentence Builder:
 * - Why wall-clock time instead of frame count? On a 60 FPS webcam, 4 predictions
 *   takes only ~200ms—so raising two hands to sign "Name" briefly flashed "Nice"
 *   for 200ms and slipped into the sentence before "Name" locked in!
 * - Now a sign must stay above your confidence threshold AND at least 25% ahead
 *   of the #2 guess continuously for 700ms (0.7s) before appending to the sentence.
 * - Enforces a 1.2s pause between different words (and 2.8s before repeating the same word).
 */
function handleSentenceAppend(prediction) {
  const topConf = prediction?.topConfidence ?? 0;
  const secondConf = prediction?.scores?.[1]?.confidence ?? 0;
  const hasClearMargin = topConf - secondConf >= 0.25;

  if (!prediction || topConf < state.confidenceThreshold || !hasClearMargin) {
    state.candidateLabel = null;
    state.candidateStartTime = 0;
    return;
  }

  const now = Date.now();
  const label = prediction.topLabel;

  if (label !== state.candidateLabel) {
    state.candidateLabel = label;
    state.candidateStartTime = now;
    return;
  }

  const heldMs = now - state.candidateStartTime;
  if (heldMs >= 700) {
    const elapsedSinceLast = now - state.lastAppendedTime;
    const isDifferentWord = label !== state.lastAppendedWord;
    const allowed = isDifferentWord ? elapsedSinceLast > 1200 : elapsedSinceLast > 2800;

    if (allowed) {
      state.sentenceWords.push(label);
      if (state.sentenceWords.length > 24) {
        state.sentenceWords.shift();
      }
      state.lastAppendedWord = label;
      state.lastAppendedTime = now;
      state.candidateStartTime = now; // Reset hold timer cleanly after appending
      renderSentenceStrip(ui, state.sentenceWords, Boolean(state.trainedModel));
    }
  }
}

/**
 * On startup, check IndexedDB for a previously trained brain so live translation
 * is ready immediately when the user opens the 3. Brain tab.
 */
async function restoreSavedBrain() {
  const loaded = await loadTrainedBrain();
  if (!loaded) {
    syncBrainVisibility();
    return;
  }

  state.trainedModel = loaded.model;
  state.trainedLabels = loaded.labels;
  state.isLivePredicting = true;

  ui.trainStatus.textContent = `Loaded saved brain (${loaded.labels.length} signs)`;
  ui.trainProgress.style.width = "100%";
  ui.trainProgress.style.background = "var(--status-emerald)";
  if (typeof loaded.meta?.valAcc === "number") {
    ui.metricValAcc.textContent = `${Math.round(loaded.meta.valAcc * 100)}%`;
  }
  ui.clearBrainBtn.hidden = false;
  ui.livePredictToggle.disabled = false;
  ui.livePredictToggle.checked = true;

  updateTrainReadiness(
    ui,
    dataset,
    state.isTraining,
    getPendingUntrainedLabels(),
    state.hasUnsyncedData
  );
  syncBrainVisibility();
}

// ============================================================================
// Wire Up Controls & Toggles
// ============================================================================

ui.cameraToggleBtn.addEventListener("click", () => {
  if (state.isRunning) {
    stopSession();
  } else {
    startSession();
  }
});

ui.overlayStartBtn.addEventListener("click", () => startSession());
ui.retryCameraBtn.addEventListener("click", () => startSession());

ui.normalizeToggle.addEventListener("change", (event) => {
  state.wristRelative = event.target.checked;
  updateInspector(ui, state.latestHands, {
    wristRelative: state.wristRelative,
    selectedHandIndex: state.selectedHandIndex,
  });
});

ui.landmarkIdsToggle.addEventListener("change", (event) => {
  state.showLandmarkIds = event.target.checked;
});

ui.handTabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.selectedHandIndex = Number(btn.dataset.handIndex) || 0;
    updateInspector(ui, state.latestHands, {
      wristRelative: state.wristRelative,
      selectedHandIndex: state.selectedHandIndex,
    });
  });
});

// --- Tab Navigation (synced between top roadmap strip and Research Control tabs) ---
function switchStudioTab(targetId) {
  state.activeTab = targetId;

  // Clear rolling live-prediction buffer whenever switching tabs so recording clips
  // in 2. Data never bleeds stale frames into 3. Brain
  state.liveFrameBuffer = [];
  state.framesSinceLastPredict = 0;
  state.candidateLabel = null;
  state.candidateStartTime = 0;

  ui.tabButtons.forEach((b) => {
    b.classList.toggle("is-active", b.dataset.target === targetId);
  });

  ui.roadmapSteps.forEach((step) => {
    const isMatch = step.dataset.target === targetId;
    step.classList.toggle("is-active", isMatch);
    if (isMatch) {
      step.setAttribute("aria-current", "step");
    } else {
      step.removeAttribute("aria-current");
    }
  });

  ui.tabPanes.forEach((pane) => {
    pane.hidden = pane.id !== targetId;
  });

  syncBrainVisibility();
}

ui.tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchStudioTab(btn.dataset.target));
});

ui.roadmapSteps.forEach((step) => {
  step.addEventListener("click", () => switchStudioTab(step.dataset.target));
});

// --- Dataset UI Wiring ---
ui.addClassBtn.addEventListener("click", () => {
  const val = ui.newClassInput.value;
  if (dataset.addClass(val)) {
    ui.newClassInput.value = "";
    refreshClassesList();
  }
});
ui.newClassInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") ui.addClassBtn.click();
});

ui.recordBtn.addEventListener("click", () => {
  startRecording();
});

ui.undoClipBtn.addEventListener("click", () => {
  if (!state.selectedClass || state.isRecording) return;
  if (dataset.removeLastSequence(state.selectedClass)) {
    ui.recordStatus.textContent = "Last clip removed";
    refreshClassesList();
    setTimeout(() => {
      if (!state.isRecording) ui.recordStatus.textContent = "Ready";
    }, 1200);
  }
});

ui.clearClassClipsBtn.addEventListener("click", () => {
  if (!state.selectedClass || state.isRecording) return;
  const count = dataset.getSampleCount(state.selectedClass);
  if (count === 0) return;
  if (confirm(`Clear all ${count} recorded clip(s) for "${state.selectedClass}"? The class label will be kept.`)) {
    dataset.clearClassSamples(state.selectedClass);
    refreshClassesList();
  }
});

ui.exportDatasetBtn.addEventListener("click", () => {
  dataset.exportJSON();
});

ui.importDatasetInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    if (dataset.importJSON(ev.target.result)) {
      state.selectedClass = null;
      ui.recordBtn.disabled = true;
      refreshClassesList();
    } else {
      alert("Invalid dataset file.");
    }
  };
  reader.readAsText(file);
});

ui.clearDatasetBtn.addEventListener("click", () => {
  if (confirm("Clear all recorded data? This cannot be undone unless you exported a backup.")) {
    dataset.clearAll();
    state.selectedClass = null;
    ui.recordBtn.disabled = true;
    refreshClassesList();
  }
});

// --- Brain / Training & Live Inference Wiring (Checkpoint 3) ---
ui.trainModelBtn.addEventListener("click", () => {
  startModelTraining();
});

ui.clearBrainBtn.addEventListener("click", async () => {
  if (!confirm("Delete the saved neural network from this browser? (Your recorded dataset clips will be kept.)")) {
    return;
  }
  if (state.trainedModel) {
    state.trainedModel.dispose();
    state.trainedModel = null;
  }
  state.trainedLabels = [];
  state.isLivePredicting = false;
  state.liveFrameBuffer = [];
  await clearTrainedBrain();

  ui.clearBrainBtn.hidden = true;
  ui.livePredictToggle.checked = false;
  ui.livePredictToggle.disabled = true;
  ui.trainStatus.textContent = "Untrained";
  ui.trainProgress.style.width = "0%";
  ui.metricEpoch.textContent = "-- / --";
  ui.metricLoss.textContent = "--";
  ui.metricValAcc.textContent = "--";

  updateTrainReadiness(ui, dataset, state.isTraining, getPendingUntrainedLabels(), false);
  syncBrainVisibility();
});

// --- Sentence Strip Controls (Speak, Undo, Clear) ---
ui.sentenceSpeakBtn.addEventListener("click", () => {
  if (state.sentenceWords.length === 0 || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(state.sentenceWords.join(" "));
  utterance.rate = 0.98;
  window.speechSynthesis.speak(utterance);
});

ui.sentenceUndoBtn.addEventListener("click", () => {
  if (state.sentenceWords.length === 0) return;
  state.sentenceWords.pop();
  state.lastAppendedWord = state.sentenceWords[state.sentenceWords.length - 1] || null;
  renderSentenceStrip(ui, state.sentenceWords, Boolean(state.trainedModel));
});

ui.sentenceClearBtn.addEventListener("click", () => {
  state.sentenceWords = [];
  state.lastAppendedWord = null;
  state.candidateLabel = null;
  state.candidateStartTime = 0;
  renderSentenceStrip(ui, state.sentenceWords, Boolean(state.trainedModel));
});

ui.livePredictToggle.addEventListener("change", (event) => {
  state.isLivePredicting = event.target.checked && Boolean(state.trainedModel);
  state.liveFrameBuffer = [];
  state.framesSinceLastPredict = 0;
  state.candidateLabel = null;
  state.candidateStartTime = 0;
  syncBrainVisibility();
});

ui.thresholdSlider.addEventListener("input", (event) => {
  const pct = Number(event.target.value) || 75;
  state.confidenceThreshold = pct / 100;
  ui.thresholdValue.textContent = `${pct}%`;
});

// Clean up webcam stream if the user closes or refreshes the tab
window.addEventListener("beforeunload", () => {
  stopWebcam(state.mediaStream, videoEl);
});

// Initialize Dataset UI & restore any saved neural network from IndexedDB
refreshClassesList();
restoreSavedBrain();

// Automatically kick off model loading & camera setup when the studio opens
startSession();
