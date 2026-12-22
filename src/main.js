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
  getUIElements,
  setAppViewState,
  updateHudTelemetry,
  updateInspector,
  renderDatasetClasses,
  renderSelectedClassClips,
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

  // Dataset Recording State
  selectedClass: null,
  isRecording: false,
  isCountingDown: false,
  recordBuffer: [], // Will hold 30 frames
  FRAMES_PER_SEQUENCE: 30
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
  state.latestHands = [];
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
      
      // 3. Update the UI Progress Bar
      const progressPct = (state.recordBuffer.length / state.FRAMES_PER_SEQUENCE) * 100;
      ui.recordProgress.style.width = `${progressPct}%`;
      ui.recordStatus.textContent = `Recording... ${state.recordBuffer.length}/${state.FRAMES_PER_SEQUENCE}`;

      // 4. Check if we hit 30 frames
      if (state.recordBuffer.length >= state.FRAMES_PER_SEQUENCE) {
        // Save to dataset and stop recording
        dataset.addSequence(state.selectedClass, [...state.recordBuffer]);
        stopRecording();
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
  
  state.isRecording = true;
  state.isCountingDown = true;
  ui.recordBtn.disabled = true;
  ui.undoClipBtn.disabled = true;
  ui.recordProgress.style.width = "0%";
  ui.recordProgress.style.background = "var(--accent-amber)"; // Amber for countdown
  
  // 3-second visual countdown
  for (let i = 3; i > 0; i--) {
    ui.recordStatus.textContent = `Starting in ${i}...`;
    await new Promise(r => setTimeout(r, 1000));
  }
  
  // Blast off!
  state.isCountingDown = false;
  state.recordBuffer = [];
  ui.recordProgress.style.background = "var(--status-emerald)"; // Green for active record
  ui.recordStatus.textContent = "Recording...";
}

function stopRecording() {
  state.isRecording = false;
  state.isCountingDown = false;
  state.recordBuffer = [];
  ui.recordStatus.textContent = "Saved!";
  ui.recordProgress.style.background = "var(--accent-cyan)";
  ui.recordBtn.disabled = false;
  
  // Re-render class list and individual clips so the new clip appears immediately
  refreshClassesList();
  
  setTimeout(() => {
    if (!state.isRecording) {
      ui.recordProgress.style.width = "0%";
      ui.recordStatus.textContent = "Ready";
    }
  }, 1500);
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
    refreshClassesList();
  });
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

// --- Tab Navigation ---
ui.tabButtons.forEach(btn => {
  btn.addEventListener("click", () => {
    const targetId = btn.dataset.target;
    // Update button active states
    ui.tabButtons.forEach(b => b.classList.toggle("is-active", b === btn));
    // Show/hide panes
    ui.tabPanes.forEach(pane => {
      if (pane.id === targetId) {
        pane.hidden = false;
      } else {
        pane.hidden = true;
      }
    });
  });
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

// Clean up webcam stream if the user closes or refreshes the tab
window.addEventListener("beforeunload", () => {
  stopWebcam(state.mediaStream, videoEl);
});

// Initialize Dataset UI
refreshClassesList();

// Automatically kick off model loading & camera setup when the studio opens
startSession();
