/**
 * benchmark.js — Checkpoint 4 (Part B): Local Brain vs. Cloud Vision AI (Gemini)
 *
 * WHY THIS EXPERIMENT MATTERS (Core Hypothesis from concept-note.md):
 * Cloud multimodal LLMs (like Gemini Vision) can recognize general visual concepts
 * zero-shot from raw pixels, but they must upload video frames over the internet and
 * run huge neural networks in a data center (~800–2,500 ms per guess).
 *
 * Our local TensorFlow.js model sees ONLY 126–186 lightweight 3D skeleton coordinates
 * (Hands + Lips) and runs 100% on-device (~5–20 ms). This module lets you race both
 * AIs on the EXACT SAME live sign and log Accuracy & Latency (ms) side by side.
 */

import { GoogleGenAI } from "@google/genai";

export const DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite";

/**
 * Capture a lightweight JPEG snapshot (base64, without data-URL prefix) from the
 * mirrored webcam canvas so we can send Start / Mid / End keyframes to Gemini Vision.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {number} [targetWidth=360]
 * @returns {string} raw base64 JPEG payload
 */
export function captureKeyframeBase64(canvas, targetWidth = 360) {
  const aspect = canvas.height / Math.max(1, canvas.width);
  const w = Math.min(targetWidth, canvas.width || targetWidth);
  const h = Math.max(1, Math.round(w * aspect));

  const tmp = document.createElement("canvas");
  tmp.width = w;
  tmp.height = h;
  const tmpCtx = tmp.getContext("2d");
  tmpCtx.drawImage(canvas, 0, 0, w, h);

  const dataUrl = tmp.toDataURL("image/jpeg", 0.72);
  return dataUrl.split(",")[1] || "";
}

/**
 * Send 3 chronological keyframes (Start, Mid, End of a 2-second sign) to Gemini Vision
 * via the official @google/genai SDK and measure exact round-trip cloud latency.
 *
 * @param {{
 *   apiKey: string,
 *   keyframesBase64: string[],
 *   vocabulary: string[],
 *   modelName?: string
 * }} params
 * @returns {Promise<{ label: string, confidence: number, reasoning: string, latencyMs: number }>}
 */
export async function classifyWithGemini({
  apiKey,
  keyframesBase64,
  vocabulary,
  modelName = DEFAULT_GEMINI_MODEL,
}) {
  const cleanKey = (apiKey || "").trim();
  if (!cleanKey) {
    throw new Error("Enter a Gemini API key first (kept only in your browser session).");
  }
  if (!keyframesBase64 || keyframesBase64.length === 0) {
    throw new Error("No video keyframes captured for cloud benchmark.");
  }

  const ai = new GoogleGenAI({ apiKey: cleanKey });

  const vocabList = vocabulary.map((v) => `"${v}"`).join(", ");
  const prompt = [
    "You are evaluating a sign-language recognition benchmark.",
    `These ${keyframesBase64.length} chronological frames (Start, Middle, End) show a person performing ONE sign from this exact vocabulary: [${vocabList}].`,
    "Choose the single best-matching sign from that vocabulary based on hand shape, wrist location, arm motion, and mouth movement. You MUST pick one label from the vocabulary list.",
    'Respond ONLY with valid JSON in this exact shape: {"gesture": "<exact label from the vocabulary>", "confidence": <integer 1-100>, "reasoning": "<one short sentence>"}',
  ].join("\n");

  const contents = [
    prompt,
    ...keyframesBase64.map((base64) => ({
      inlineData: {
        mimeType: "image/jpeg",
        data: base64,
      },
    })),
  ];

  const startMs = performance.now();
  const response = await ai.models.generateContent({
    model: modelName,
    contents,
    config: {
      responseMimeType: "application/json",
      temperature: 0.1,
    },
  });
  const latencyMs = performance.now() - startMs;

  const rawText = (response?.text || "").trim();
  let parsed = null;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    // Fallback if model wrapped JSON in code fences
    const match = rawText.match(/\{[\s\S]*\}/);
    if (match) {
      try {
        parsed = JSON.parse(match[0]);
      } catch {
        parsed = null;
      }
    }
  }

  const rawGesture = typeof parsed?.gesture === "string" ? parsed.gesture.trim() : "Unknown";
  // Match case-insensitively to our exact vocabulary label when possible
  const matchedLabel =
    vocabulary.find((v) => v.toLowerCase() === rawGesture.toLowerCase()) || rawGesture;

  const confNum = Number(parsed?.confidence);
  const confidence = Number.isFinite(confNum)
    ? Math.max(0, Math.min(1, confNum > 1 ? confNum / 100 : confNum))
    : 0;

  return {
    label: matchedLabel,
    confidence,
    reasoning: typeof parsed?.reasoning === "string" ? parsed.reasoning.trim() : "",
    latencyMs,
  };
}

/**
 * Compute aggregate Accuracy %, Average Latency (ms), and Speedup Factor from benchmark trials.
 */
export function summarizeBenchmark(entries) {
  if (!entries || entries.length === 0) {
    return {
      total: 0,
      localAcc: 0,
      localAvgMs: 0,
      cloudAcc: 0,
      cloudAvgMs: 0,
      speedup: 0,
    };
  }

  const total = entries.length;
  let localHits = 0;
  let localMsSum = 0;
  let cloudHits = 0;
  let cloudMsSum = 0;

  for (const row of entries) {
    if (row.localCorrect) localHits += 1;
    if (row.cloudCorrect) cloudHits += 1;
    localMsSum += row.localLatencyMs;
    cloudMsSum += row.cloudLatencyMs;
  }

  const localAvgMs = localMsSum / total;
  const cloudAvgMs = cloudMsSum / total;
  const speedup = localAvgMs > 0 ? cloudAvgMs / localAvgMs : 0;

  return {
    total,
    localAcc: (localHits / total) * 100,
    localAvgMs,
    cloudAcc: (cloudHits / total) * 100,
    cloudAvgMs,
    speedup,
  };
}

/**
 * Export the benchmark table to a clean CSV file for demo slides / write-up.
 */
export function exportBenchmarkCSV(entries) {
  const header = [
    "Trial",
    "Ground Truth",
    "Local Model Mode",
    "Local Prediction",
    "Local Confidence (%)",
    "Local Correct",
    "Local Latency (ms)",
    "Cloud Prediction (Gemini)",
    "Cloud Confidence (%)",
    "Cloud Correct",
    "Cloud Latency (ms)",
    "Timestamp",
  ];

  const escapeCsv = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;

  const lines = [
    header.join(","),
    ...entries.map((row, idx) =>
      [
        idx + 1,
        row.groundTruth,
        row.localMode,
        row.localLabel,
        Math.round((row.localConfidence || 0) * 100),
        row.localCorrect ? "YES" : "NO",
        row.localLatencyMs.toFixed(1),
        row.cloudLabel,
        Math.round((row.cloudConfidence || 0) * 100),
        row.cloudCorrect ? "YES" : "NO",
        row.cloudLatencyMs.toFixed(0),
        row.timestamp,
      ]
        .map(escapeCsv)
        .join(",")
    ),
  ];

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sign-benchmark-results.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
