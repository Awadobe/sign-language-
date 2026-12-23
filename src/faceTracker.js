/**
 * faceTracker.js — Checkpoint 4 (Part A): Local MediaPipe FaceLandmarker for Lip Tracking.
 *
 * WHY WE ONLY KEEP 20 LIP LANDMARKS (INSTEAD OF ALL 478 FACE POINTS):
 * Sign language mouthing ("mouth morphemes") helps separate signs that share very
 * similar handshapes (for example, "Nice" vs. "Name"). Passing all 478 face points
 * (1,434 numbers per frame!) would overwhelm a tiny in-browser neural network with
 * irrelevant cheek/forehead noise. Extracting just 20 outer + inner lip landmarks
 * (60 mouth-centered numbers) gives the AI pure lip-shape & opening cues with almost
 * zero extra compute.
 */

import { FilesetResolver, FaceLandmarker } from "@mediapipe/tasks-vision";

const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

const FACE_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// 12 outer lip contour indices (ordered clockwise around the mouth)
export const OUTER_LIP_INDICES = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91];

// 8 inner lip contour indices (ordered clockwise around the inner opening)
export const INNER_LIP_INDICES = [78, 82, 13, 312, 308, 317, 14, 87];

// Combined 20 lip landmarks (20 × 3 axes = 60 floats per frame)
export const LIP_LANDMARK_INDICES = [...OUTER_LIP_INDICES, ...INNER_LIP_INDICES];
export const LIP_LANDMARK_COUNT = LIP_LANDMARK_INDICES.length; // 20

/**
 * Initialize MediaPipe FaceLandmarker in VIDEO mode for 1 face.
 * Lazy-loaded only when the user enables Lip Tracking so startup stays instant.
 *
 * @returns {Promise<{ landmarker: FaceLandmarker, delegate: "GPU" | "CPU" }>}
 */
export async function createFaceLandmarker() {
  const visionFileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  const buildOptions = (delegate) => ({
    baseOptions: {
      modelAssetPath: FACE_LANDMARKER_MODEL_URL,
      delegate,
    },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: false,
  });

  try {
    const landmarker = await FaceLandmarker.createFromOptions(
      visionFileset,
      buildOptions("GPU")
    );
    return { landmarker, delegate: "GPU" };
  } catch (gpuError) {
    console.warn(
      "GPU delegate unavailable for MediaPipe FaceLandmarker; falling back to CPU.",
      gpuError
    );
    const landmarker = await FaceLandmarker.createFromOptions(
      visionFileset,
      buildOptions("CPU")
    );
    return { landmarker, delegate: "CPU" };
  }
}

/**
 * Run FaceLandmarker on the current <video> frame and extract only the 20 lip points.
 *
 * @param {FaceLandmarker} landmarker
 * @param {HTMLVideoElement} videoEl
 * @param {number} timestampMs
 * @returns {{
 *   lipLandmarks: Array<{ x: number, y: number, z: number }> | null,
 *   outerLip: Array<{ x: number, y: number, z: number }> | null,
 *   innerLip: Array<{ x: number, y: number, z: number }> | null,
 *   latencyMs: number
 * }}
 */
export function detectLipsOnFrame(landmarker, videoEl, timestampMs) {
  const startMs = performance.now();
  const result = landmarker.detectForVideo(videoEl, timestampMs);
  const latencyMs = performance.now() - startMs;

  const face = result?.faceLandmarks?.[0];
  if (!face || face.length < 400) {
    return { lipLandmarks: null, outerLip: null, innerLip: null, latencyMs };
  }

  const outerLip = OUTER_LIP_INDICES.map((idx) => face[idx]);
  const innerLip = INNER_LIP_INDICES.map((idx) => face[idx]);
  const lipLandmarks = [...outerLip, ...innerLip];

  return { lipLandmarks, outerLip, innerLip, latencyMs };
}
