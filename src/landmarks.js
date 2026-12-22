/**
 * landmarks.js — Hand skeleton topology & wrist-relative coordinate math.
 *
 * MediaPipe's HandLandmarker outputs 21 3D points per hand:
 *   - x: 0.0 (left edge of camera frame) to 1.0 (right edge)
 *   - y: 0.0 (top edge of camera frame)  to 1.0 (bottom edge)
 *   - z: relative depth where smaller (more negative) values are closer to the camera
 */

/**
 * Pairs of landmark indices representing the bones of a human hand.
 * Drawing a line between each [start, end] pair creates the 21-point skeleton.
 */
export const HAND_CONNECTIONS = [
  // Palm arch
  [0, 1],
  [0, 5],
  [0, 17],
  [5, 9],
  [9, 13],
  [13, 17],
  // Thumb
  [1, 2],
  [2, 3],
  [3, 4],
  // Index finger
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle finger
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring finger
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky finger
  [17, 18],
  [18, 19],
  [19, 20],
];

/**
 * The four representative joints highlighted in the "What the AI Sees" table.
 */
export const INSPECTED_LANDMARKS = [
  { id: 0, name: "Wrist" },
  { id: 4, name: "Thumb Tip" },
  { id: 8, name: "Index Tip" },
  { id: 12, name: "Middle Tip" },
];

/**
 * Subtract Landmark #0 (Wrist) from every joint on a hand.
 *
 * WHY WE DO THIS (Position Invariance):
 * Raw coordinates tell us *where* your hand is on screen (top-left vs. bottom-right).
 * If a sign classifier trained on raw coordinates, raising your hand in a slightly
 * different spot would look like a totally different set of numbers.
 *
 * By subtracting the wrist's (x, y, z) from all 21 joints:
 *   - Wrist (#0) ALWAYS becomes (0.00, 0.00, 0.00)
 *   - Every fingertip coordinate now describes its offset *relative to your wrist*
 *   - Moving your hand across the frame no longer changes the gesture's numbers!
 *
 * @param {Array<{x: number, y: number, z: number}>} landmarks - 21 raw landmarks for one hand
 * @returns {Array<{x: number, y: number, z: number}>} 21 wrist-relative landmarks
 */
export function normalizeWristRelative(landmarks) {
  if (!landmarks || landmarks.length === 0) {
    return [];
  }

  const wrist = landmarks[0];

  return landmarks.map((point) => ({
    x: point.x - wrist.x,
    y: point.y - wrist.y,
    z: point.z - wrist.z,
  }));
}

/**
 * Mirror raw X coordinate for display/inspection on a selfie-mirrored camera feed.
 *
 * In raw webcam coordinates, x = 0 is the camera's left edge (which appears on
 * the right side once we flip the video horizontally like a mirror). Flipping
 * `1 - x` keeps x increasing left-to-right as the user sees themselves on screen.
 *
 * @param {Array<{x: number, y: number, z: number}>} landmarks
 * @returns {Array<{x: number, y: number, z: number}>}
 */
export function mirrorLandmarksX(landmarks) {
  return landmarks.map((point) => ({
    x: 1 - point.x,
    y: point.y,
    z: point.z,
  }));
}

/**
 * Normalize MediaPipe's handedness label for our mirrored webcam display.
 *
 * VERIFIED LIVE QUIRK NOTE:
 * When passing an unflipped HTML <video> stream directly to MediaPipe's
 * HandLandmarker `detectForVideo()`, MediaPipe's label ("Left" / "Right") already
 * matches the signer's physical hand (e.g., holding up your physical Left hand
 * returns "Left", and holding up your physical Right hand returns "Right").
 * We keep this helper centralized so any camera-orientation adjustment stays in one place.
 *
 * @param {string} rawLabel - "Left" or "Right" from MediaPipe
 * @returns {"Left" | "Right" | "Unknown"}
 */
export function getTrueHandedness(rawLabel) {
  if (rawLabel === "Left" || rawLabel === "Right") return rawLabel;
  return "Unknown";
}

/**
 * Format a numeric coordinate with fixed 2-decimal precision and aligned sign
 * (e.g., "+0.14", "-0.08", " 0.00") so monospace table columns never jitter.
 *
 * @param {number} value
 * @param {boolean} showPlusSign - Show explicit +/- signs in wrist-relative mode
 * @returns {string}
 */
export function formatCoord(value, showPlusSign = false) {
  // Avoid displaying "-0.00" caused by IEEE 754 negative zero
  const safe = Math.abs(value) < 0.0005 ? 0 : value;
  const formatted = safe.toFixed(2);
  if (showPlusSign && safe > 0) {
    return `+${formatted}`;
  }
  return formatted;
}
