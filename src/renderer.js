/**
 * renderer.js — High-DPI canvas rendering for mirrored webcam video + hand skeletons.
 *
 * WHY WE DRAW BOTH VIDEO AND SKELETON ON ONE CANVAS:
 * Drawing the video frame and the 21-point landmarks into the exact same coordinate
 * system guarantees that joints never drift away from your fingers when the browser
 * window resizes or changes aspect ratio.
 */

import { HAND_CONNECTIONS } from "./landmarks.js";

// Visual color palettes distinguishing Right vs. Left hand
const HAND_THEMES = {
  Right: {
    bone: "rgba(34, 211, 238, 0.88)", // Electric cyan
    jointFill: "#22D3EE",
    jointStroke: "#06212A",
    wristGlow: "rgba(34, 211, 238, 0.35)",
  },
  Left: {
    bone: "rgba(245, 158, 11, 0.88)", // Soft amber
    jointFill: "#F59E0B",
    jointStroke: "#2A1803",
    wristGlow: "rgba(245, 158, 11, 0.35)",
  },
};

/**
 * Keep the canvas pixel buffer synced to its displayed CSS size × devicePixelRatio
 * so lines and landmark index numbers stay razor-sharp on Retina/HiDPI displays.
 *
 * @param {HTMLCanvasElement} canvas
 * @returns {() => void} cleanup function to disconnect the observer
 */
export function observeCanvasSize(canvas) {
  const syncSize = () => {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetWidth = Math.max(1, Math.round(rect.width * dpr));
    const targetHeight = Math.max(1, Math.round(rect.height * dpr));

    if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
      canvas.width = targetWidth;
      canvas.height = targetHeight;
    }
  };

  syncSize();
  const observer = new ResizeObserver(syncSize);
  observer.observe(canvas);

  return () => observer.disconnect();
}

/**
 * Compute where the video frame fits inside the canvas while preserving its natural
 * aspect ratio (object-fit: contain). Using "contain" ensures raised signing hands
 * near the top or edges of the camera frame are never cropped off.
 *
 * @param {number} canvasW
 * @param {number} canvasH
 * @param {number} videoW
 * @param {number} videoH
 */
function computeVideoRect(canvasW, canvasH, videoW, videoH) {
  if (!videoW || !videoH) {
    return { x: 0, y: 0, width: canvasW, height: canvasH };
  }

  const videoAspect = videoW / videoH;
  const canvasAspect = canvasW / canvasH;

  let drawW;
  let drawH;

  if (canvasAspect > videoAspect) {
    // Canvas is wider than the video: fit by height, center horizontally
    drawH = canvasH;
    drawW = drawH * videoAspect;
  } else {
    // Canvas is taller than the video: fit by width, center vertically
    drawW = canvasW;
    drawH = drawW / videoAspect;
  }

  return {
    x: (canvasW - drawW) / 2,
    y: (canvasH - drawH) / 2,
    width: drawW,
    height: drawH,
  };
}

/**
 * Render one frame: mirrored webcam video + skeletal overlay for every detected hand
 * + optional lip contour overlay when FaceLandmarker multimodal mode is enabled.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {HTMLVideoElement} video
 * @param {Array<{ handedness: "Left"|"Right", rawLandmarks: Array<{x:number,y:number,z:number}> }>} hands
 * @param {{
 *   showLandmarkIds: boolean,
 *   outerLip?: Array<{x:number,y:number,z:number}> | null,
 *   innerLip?: Array<{x:number,y:number,z:number}> | null
 * }} options
 */
export function renderFrame(ctx, video, hands, options) {
  const { width: canvasW, height: canvasH } = ctx.canvas;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Clear entire canvas with studio dark slate
  ctx.fillStyle = "#06090F";
  ctx.fillRect(0, 0, canvasW, canvasH);

  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    return;
  }

  // 1. Compute exact rectangle where the video will be drawn
  const rect = computeVideoRect(canvasW, canvasH, video.videoWidth, video.videoHeight);

  // 2. Draw the webcam video horizontally mirrored (selfie view)
  //    Translating to the right edge of `rect` and scaling X by -1 flips the frame
  //    so moving your hand right moves it right on screen—natural for signers.
  ctx.save();
  ctx.translate(rect.x + rect.width, rect.y);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, rect.width, rect.height);
  ctx.restore();

  // 3. Draw optional lip contour overlay (Checkpoint 4: Multimodal Fusion)
  if (options.outerLip && options.innerLip) {
    drawLipContour(ctx, options.outerLip, options.innerLip, rect, dpr);
  }

  // 4. Draw skeletal overlays for each detected hand (up to 2)
  for (const hand of hands) {
    drawHandSkeleton(ctx, hand, rect, dpr, options.showLandmarkIds);
  }
}

/**
 * Draw crisp outer & inner lip contours on the mirrored canvas so users can see
 * mouth-shape tracking live during Multimodal (Hands + Lips) experiments.
 */
function drawLipContour(ctx, outerLip, innerLip, rect, dpr) {
  const outerPts = outerLip.map((lm) => projectLandmark(lm, rect));
  const innerPts = innerLip.map((lm) => projectLandmark(lm, rect));

  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  // Outer lip ring (vivid violet-magenta)
  if (outerPts.length > 2) {
    ctx.beginPath();
    ctx.moveTo(outerPts[0].x, outerPts[0].y);
    for (let i = 1; i < outerPts.length; i++) {
      ctx.lineTo(outerPts[i].x, outerPts[i].y);
    }
    ctx.closePath();
    ctx.strokeStyle = "rgba(232, 121, 249, 0.9)";
    ctx.lineWidth = 2.0 * dpr;
    ctx.stroke();
  }

  // Inner lip opening (soft lavender fill + stroke)
  if (innerPts.length > 2) {
    ctx.beginPath();
    ctx.moveTo(innerPts[0].x, innerPts[0].y);
    for (let i = 1; i < innerPts.length; i++) {
      ctx.lineTo(innerPts[i].x, innerPts[i].y);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(232, 121, 249, 0.16)";
    ctx.fill();
    ctx.strokeStyle = "rgba(240, 171, 252, 0.85)";
    ctx.lineWidth = 1.5 * dpr;
    ctx.stroke();
  }

  // Subtle lip landmark dots
  ctx.fillStyle = "#F0ABFC";
  for (const pt of outerPts) {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 2.2 * dpr, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

/**
 * Clear the canvas when the camera is stopped.
 *
 * @param {CanvasRenderingContext2D} ctx
 */
export function clearCanvas(ctx) {
  ctx.fillStyle = "#06090F";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
}

/**
 * Map a single MediaPipe normalized landmark (0..1) into mirrored canvas pixels.
 *
 * MIRRORED COORDINATE MAPPING:
 * Because we mirrored the video horizontally, a landmark at raw x = 0.20 (near the
 * camera's left edge) now appears at (1 - 0.20) = 0.80 across the drawn video box.
 * Adding `rect.x` and `rect.y` keeps the overlay locked to the video at any window size.
 */
function projectLandmark(point, rect) {
  return {
    x: rect.x + (1 - point.x) * rect.width,
    y: rect.y + point.y * rect.height,
  };
}

/**
 * Draw bones, 21 joints, highlighted #0 Wrist anchor, and optional joint IDs (0–20).
 */
function drawHandSkeleton(ctx, hand, rect, dpr, showLandmarkIds) {
  const theme = HAND_THEMES[hand.handedness] || HAND_THEMES.Right;
  const points = hand.rawLandmarks.map((lm) => projectLandmark(lm, rect));

  ctx.save();

  // --- A. Bone connections ---
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 2.6 * dpr;
  ctx.strokeStyle = theme.bone;

  ctx.beginPath();
  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const start = points[startIdx];
    const end = points[endIdx];
    if (!start || !end) continue;
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
  }
  ctx.stroke();

  // --- B. Regular joints (#1–#20) ---
  for (let i = 1; i < points.length; i++) {
    const pt = points[i];
    const isFingertip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
    const radius = (isFingertip ? 5.2 : 3.8) * dpr;

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = theme.jointFill;
    ctx.fill();
    ctx.lineWidth = 1.6 * dpr;
    ctx.strokeStyle = theme.jointStroke;
    ctx.stroke();
  }

  // --- C. Highlight Landmark #0 (Wrist Anchor) ---
  const wrist = points[0];
  if (wrist) {
    // Soft outer halo
    ctx.beginPath();
    ctx.arc(wrist.x, wrist.y, 13 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = theme.wristGlow;
    ctx.fill();

    // Crisp amber anchor ring
    ctx.beginPath();
    ctx.arc(wrist.x, wrist.y, 8 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#0B0F17";
    ctx.fill();
    ctx.lineWidth = 2.5 * dpr;
    ctx.strokeStyle = "#F59E0B";
    ctx.stroke();

    // Bright center pin
    ctx.beginPath();
    ctx.arc(wrist.x, wrist.y, 3.2 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
  }

  // --- D. Optional Landmark IDs (0–20) ---
  if (showLandmarkIds) {
    ctx.font = `600 ${Math.round(10.5 * dpr)}px "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const label = String(i);
      const offsetY = i === 0 ? 18 * dpr : -12 * dpr;
      const textWidth = ctx.measureText(label).width;
      const pillW = textWidth + 8 * dpr;
      const pillH = 14 * dpr;
      const bx = pt.x - pillW / 2;
      const by = pt.y + offsetY - pillH / 2;

      // High-contrast dark pill behind each joint index so numbers stay readable on video
      ctx.fillStyle = "rgba(11, 15, 23, 0.86)";
      ctx.strokeStyle = i === 0 ? "#F59E0B" : theme.jointFill;
      ctx.lineWidth = 1 * dpr;
      drawRoundedRect(ctx, bx, by, pillW, pillH, 4 * dpr);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = i === 0 ? "#FDE68A" : "#F3F4F6";
      ctx.fillText(label, pt.x, pt.y + offsetY + 0.5 * dpr);
    }
  }

  ctx.restore();
}

function drawRoundedRect(ctx, x, y, width, height, radius) {
  ctx.beginPath();
  ctx.roundRect(x, y, width, height, radius);
  ctx.closePath();
}
