/**
 * handTracker.js — Loads and runs MediaPipe's HandLandmarker locally in the browser.
 *
 * Everything here runs 100% on-device using WebAssembly (WASM) + WebGL GPU acceleration:
 * no video frames ever leave the user's computer.
 */

import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { getTrueHandedness } from "./landmarks.js";

// Pin the official WASM runtime URL to the exact installed @mediapipe/tasks-vision version
// so JavaScript bindings and WebAssembly binaries always stay in sync.
const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

// Official hosted MediaPipe 21-point hand landmark model (float16 for fast browser inference)
const HAND_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

/**
 * Initialize MediaPipe HandLandmarker in VIDEO mode for up to 2 hands.
 * Tries GPU acceleration first and falls back cleanly to CPU if WebGL is unavailable.
 *
 * @returns {Promise<{ landmarker: HandLandmarker, delegate: "GPU" | "CPU" }>}
 */
export async function createHandLandmarker() {
  const visionFileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  const buildOptions = (delegate) => ({
    baseOptions: {
      modelAssetPath: HAND_LANDMARKER_MODEL_URL,
      delegate,
    },
    // "VIDEO" mode tells MediaPipe to track hands smoothly across consecutive frames
    // instead of running a slower full-frame detector from scratch every time.
    runningMode: "VIDEO",
    // Sign language relies heavily on both hands, so we track up to 2 simultaneously.
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    const landmarker = await HandLandmarker.createFromOptions(
      visionFileset,
      buildOptions("GPU")
    );
    return { landmarker, delegate: "GPU" };
  } catch (gpuError) {
    console.warn(
      "GPU delegate unavailable for MediaPipe HandLandmarker; falling back to CPU.",
      gpuError
    );
    const landmarker = await HandLandmarker.createFromOptions(
      visionFileset,
      buildOptions("CPU")
    );
    return { landmarker, delegate: "CPU" };
  }
}

/**
 * Run hand landmark detection on the current <video> frame and measure inference latency.
 *
 * @param {HandLandmarker} landmarker
 * @param {HTMLVideoElement} videoEl
 * @param {number} timestampMs - Strictly increasing timestamp in milliseconds
 * @returns {{ hands: Array<{ handedness: "Left"|"Right", score: number, rawLandmarks: Array<{x:number,y:number,z:number}> }>, latencyMs: number }}
 */
export function detectHandsOnFrame(landmarker, videoEl, timestampMs) {
  const startMs = performance.now();
  const result = landmarker.detectForVideo(videoEl, timestampMs);
  const latencyMs = performance.now() - startMs;

  const rawHandList = result?.landmarks || [];
  const rawHandednessList = result?.handedness || [];

  const hands = rawHandList.map((rawLandmarks, idx) => {
    const topCategory = rawHandednessList[idx]?.[0];
    return {
      handedness: getTrueHandedness(topCategory?.categoryName),
      score: topCategory?.score ?? 0,
      rawLandmarks,
    };
  });

  return { hands, latencyMs };
}
