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
import {
  getUIElements,
  setAppViewState,
  updateHudTelemetry,
  updateInspector,
} from "./ui.js";

// Progressive enhancement for <input type="checkbox" switch> on browsers without native support
if (!("switch" in HTMLInputElement.prototype)) {
  import("input-switch-polyfill");
}

const videoEl = document.getElementById("webcam-video");
const canvasEl = document.getElementById("overlay-canvas");
const ctx = canvasEl.getContext("2d", { alpha: false });
const ui = getUIElements();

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
  }

  // Paint the mirrored webcam feed + skeletal overlay onto the canvas
  renderFrame(ctx, videoEl, state.latestHands, {
    showLandmarkIds: state.showLandmarkIds,
  });

  state.rafId = requestAnimationFrame(processVideoLoop);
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

// Clean up webcam stream if the user closes or refreshes the tab
window.addEventListener("beforeunload", () => {
  stopWebcam(state.mediaStream, videoEl);
});

// Automatically kick off model loading & camera setup when the studio opens
startSession();
