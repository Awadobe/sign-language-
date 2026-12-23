/**
 * model.js — Checkpoint 3: The "Brain" (In-Browser TensorFlow.js Sequence Classifier)
 *
 * HOW THE NEURAL NETWORK LEARNS SIGN LANGUAGE:
 *   1. Input: Each recorded clip is a 30-frame "flipbook" where every frame has
 *      126 wrist-relative hand numbers → shape [30, 126].
 *   2. Stratified 80/20 Split: For each gesture class, we hold back 20% of clips
 *      as an unseen "final exam" (Validation set) so we know if the AI truly learned
 *      the gesture or merely memorized the training clips (overfitting).
 *   3. Architecture (1D-CNN): Lightweight 1D Convolutional layers slide across
 *      3-frame motion windows to spot movement patterns, then GlobalAveragePooling
 *      summarizes the whole 1-second motion into probabilities (Softmax) for each sign.
 */

import * as tf from "@tensorflow/tfjs";
import { HAND_FEATURE_SIZE, MULTIMODAL_FEATURE_SIZE } from "./dataset.js";

export const SEQUENCE_LENGTH = 60; // ~2.0 seconds at 30 FPS for full arm/chest-to-hand signs
export const FEATURE_SIZE = HAND_FEATURE_SIZE; // Default 126 (hands only)

const BRAIN_MODEL_KEY = "indexeddb://sign-to-text-lab-brain-v1";
const BRAIN_META_KEY = "sign-to-text-lab:brain-meta:v1";

/**
 * Resolve feature width from model mode ("hands" = 126, "multimodal" = 186).
 */
export function getFeatureSizeForMode(mode = "hands") {
  return mode === "multimodal" ? MULTIMODAL_FEATURE_SIZE : HAND_FEATURE_SIZE;
}

/**
 * Pad or slice a single frame to the exact target feature size so legacy 126-float
 * clips and new 186-float (Hands + Lips) clips work seamlessly together.
 */
function fitFrameLength(frame, featureSize) {
  if (!Array.isArray(frame)) return new Array(featureSize).fill(0);
  if (frame.length === featureSize) return [...frame];
  if (frame.length > featureSize) return frame.slice(0, featureSize);
  return [...frame, ...new Array(featureSize - frame.length).fill(0)];
}

/**
 * Resample any recorded sequence (e.g., an older 30-frame clip) to `targetLength`
 * frames using nearest-neighbor time indexing.
 */
function normalizeSequenceLength(seq, targetLength = SEQUENCE_LENGTH, featureSize = FEATURE_SIZE) {
  if (!Array.isArray(seq) || seq.length === 0) {
    return Array.from({ length: targetLength }, () => new Array(featureSize).fill(0));
  }
  if (seq.length === targetLength) return seq;

  const result = [];
  const maxSrcIdx = seq.length - 1;
  for (let i = 0; i < targetLength; i++) {
    const srcIdx = Math.round((i / (targetLength - 1)) * maxSrcIdx);
    result.push(seq[srcIdx]);
  }
  return result;
}

/**
 * Convert a 60-frame sequence into model-ready hybrid features:
 *   - Finger joints (#1–#20): already wrist-relative (pure hand shape)
 *   - Wrist X & Z (slot #0): converted to motion deltas relative to the hand's
 *     starting position in the clip (`wrist_t - startWrist`), so waving left/right
 *     or moving toward the chest stands out while staying left/right position-invariant!
 *   - Wrist Y (slot #0): centered around screen midpoint (`wrist.y - 0.5`) so the AI
 *     can distinguish forehead height ("hello") from chest height ("my").
 *   - Lip landmarks (indices 126–185, multimodal mode only): already mouth-centered.
 */
function prepareSequenceFeatures(seq, featureSize = FEATURE_SIZE) {
  const resampled = normalizeSequenceLength(seq, SEQUENCE_LENGTH, featureSize);
  const processed = resampled.map((frame) => fitFrameLength(frame, featureSize));

  // Process Hand 1 (offset 0) and Hand 2 (offset 63) independently
  for (const offset of [0, 63]) {
    // Find the first frame where this hand actually has a non-zero wrist coordinate
    let startX = null;
    let startZ = null;
    for (let t = 0; t < processed.length; t++) {
      const wx = processed[t][offset + 0];
      const wy = processed[t][offset + 1];
      const wz = processed[t][offset + 2];
      if (wx !== 0 || wy !== 0 || wz !== 0) {
        startX = wx;
        startZ = wz;
        break;
      }
    }

    // Legacy clips (recorded before wrist tracking) have 0,0,0 — leave them safely at 0
    if (startX === null) continue;

    for (let t = 0; t < processed.length; t++) {
      const wx = processed[t][offset + 0];
      const wy = processed[t][offset + 1];
      const wz = processed[t][offset + 2];
      if (wx === 0 && wy === 0 && wz === 0) continue;

      // Emphasize horizontal & depth wrist trajectory relative to clip start
      processed[t][offset + 0] = (wx - startX) * 1.5;
      // Preserve vertical height (negative = forehead, positive = chest)
      processed[t][offset + 1] = wy - 0.5;
      processed[t][offset + 2] = (wz - startZ) * 1.5;
    }
  }

  return processed;
}

/**
 * Fisher-Yates shuffle (returns a new shuffled copy of an array).
 */
function shuffleArray(items) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/**
 * Split recorded dataset into 80% Training and 20% Validation per class (stratified).
 * Every included class gets at least 1 clip in Validation so validation accuracy
 * tests ALL gestures fairly.
 *
 * @param {import('./dataset.js').GestureDataset} dataset
 * @returns {{
 *   labels: string[],
 *   trainX: number[][][],
 *   trainY: number[],
 *   valX: number[][][],
 *   valY: number[],
 * }}
 */
export function buildTrainValSplit(dataset, mode = "hands", rawSplit = null) {
  const featureSize = getFeatureSizeForMode(mode);

  // If a raw split was already created (for fair A/B comparison on the exact same clips),
  // reuse the exact same train/val clip assignments and just project to `featureSize`.
  if (rawSplit) {
    return {
      labels: rawSplit.labels,
      featureSize,
      trainX: rawSplit.trainPairs.map((p) => prepareSequenceFeatures(p.seq, featureSize)),
      trainY: rawSplit.trainPairs.map((p) => p.classIndex),
      valX: rawSplit.valPairs.map((p) => prepareSequenceFeatures(p.seq, featureSize)),
      valY: rawSplit.valPairs.map((p) => p.classIndex),
    };
  }

  const labels = dataset.getTrainableClasses(2);
  if (labels.length < 2) {
    throw new Error(
      "Record at least 2 clips each for at least 2 different gestures before training."
    );
  }

  const trainPairs = [];
  const valPairs = [];

  labels.forEach((label, classIndex) => {
    const clips = shuffleArray(dataset.data[label] || []);
    // Reserve ~20% (at least 1 clip) for the unseen validation "exam"
    const valCount = Math.max(1, Math.round(clips.length * 0.2));
    const splitIndex = Math.max(1, clips.length - valCount);

    clips.slice(0, splitIndex).forEach((seq) => {
      trainPairs.push({ seq, classIndex });
    });
    clips.slice(splitIndex).forEach((seq) => {
      valPairs.push({ seq, classIndex });
    });
  });

  // Shuffle combined training set so batches contain a healthy mix of every gesture
  const shuffledTrain = shuffleArray(trainPairs);
  const shuffledVal = shuffleArray(valPairs);

  return {
    labels,
    featureSize,
    rawSplit: { labels, trainPairs: shuffledTrain, valPairs: shuffledVal },
    trainX: shuffledTrain.map((p) => prepareSequenceFeatures(p.seq, featureSize)),
    trainY: shuffledTrain.map((p) => p.classIndex),
    valX: shuffledVal.map((p) => prepareSequenceFeatures(p.seq, featureSize)),
    valY: shuffledVal.map((p) => p.classIndex),
  };
}

/**
 * Create a compact temporal 1D-CNN sequence classifier for [60, featureSize] clips.
 *
 * @param {number} numClasses
 * @param {number} [featureSize=126]
 * @returns {tf.Sequential}
 */
function createSequenceClassifier(numClasses, featureSize = FEATURE_SIZE) {
  const model = tf.sequential();

  // Layer 1: Scan 5-frame motion snippets across the 60-frame clip
  model.add(
    tf.layers.conv1d({
      inputShape: [SEQUENCE_LENGTH, featureSize],
      filters: 32,
      kernelSize: 5,
      padding: "same",
      activation: "relu",
    })
  );
  model.add(tf.layers.maxPooling1d({ poolSize: 3 })); // 60 → 20 time steps
  model.add(tf.layers.dropout({ rate: 0.2 }));

  // Layer 2: Combine motion snippets into higher-level gesture motifs
  model.add(
    tf.layers.conv1d({
      filters: 48,
      kernelSize: 3,
      padding: "same",
      activation: "relu",
    })
  );
  model.add(tf.layers.maxPooling1d({ poolSize: 4 })); // 20 → 5 ordered time buckets

  // Flatten keeps Start → Early → Mid → Late → End order intact
  model.add(tf.layers.flatten());

  // Dense decision layer
  model.add(tf.layers.dense({ units: 32, activation: "relu" }));
  model.add(tf.layers.dropout({ rate: 0.25 }));

  // Output layer: Softmax turns raw scores into probabilities that sum to 100%
  model.add(tf.layers.dense({ units: numClasses, activation: "softmax" }));

  model.compile({
    optimizer: tf.train.adam(0.002),
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  return model;
}

/**
 * Train a fresh neural network directly in the browser on your recorded dataset.
 *
 * @param {import('./dataset.js').GestureDataset} dataset
 * @param {{
 *   epochs?: number,
 *   onEpochEnd?: (metrics: { epoch: number, totalEpochs: number, loss: number, acc: number, valLoss: number, valAcc: number }) => void
 * }} options
 * @returns {Promise<{
 *   model: tf.Sequential,
 *   labels: string[],
 *   trainCount: number,
 *   valCount: number,
 *   finalValAcc: number,
 *   finalLoss: number
 * }>}
 */
/**
 * Gentle training-only data augmentation for small sign-language datasets:
 * Creates realistic variations (slight time shift + tiny coordinate noise) ONLY
 * on training clips (never on Validation!) so a 5-clip dataset generalizes cleanly
 * instead of confusing similar signs like "Nice", "Stop", and "Name".
 */
function augmentSequence(seq, shiftFrames = 0, noiseStd = 0.012) {
  const len = seq.length;
  return seq.map((_, t) => {
    const srcIdx = Math.max(0, Math.min(len - 1, t + shiftFrames));
    const frame = seq[srcIdx];
    return frame.map((v) => {
      // Keep zero-padded absent hands/lips cleanly at 0
      if (v === 0) return 0;
      return v + (Math.random() * 2 - 1) * noiseStd;
    });
  });
}

function expandTrainingWithAugmentation(trainX, trainY) {
  const augX = [];
  const augY = [];
  for (let i = 0; i < trainX.length; i++) {
    // 1. Original clip
    augX.push(trainX[i]);
    augY.push(trainY[i]);
    // 2. Slightly earlier start (-3 frames) + tiny angle jitter
    augX.push(augmentSequence(trainX[i], -3, 0.012));
    augY.push(trainY[i]);
    // 3. Slightly later start (+3 frames) + tiny angle jitter
    augX.push(augmentSequence(trainX[i], 3, 0.012));
    augY.push(trainY[i]);
  }
  return { augX, augY };
}

export async function trainGestureModel(dataset, options = {}) {
  const epochs = options.epochs ?? 30;
  const mode = options.mode ?? "hands";
  const { labels, featureSize, trainX, trainY, valX, valY } = buildTrainValSplit(
    dataset,
    mode,
    options.rawSplit || null
  );
  const numClasses = labels.length;

  // Triple the training set with gentle time-shift & jitter (Validation stays 100% untouched!)
  const { augX, augY } = expandTrainingWithAugmentation(trainX, trainY);

  // Convert JS arrays into GPU/CPU TensorFlow tensors
  const xTrainTensor = tf.tensor3d(augX, [augX.length, SEQUENCE_LENGTH, featureSize]);
  const yTrainIndices = tf.tensor1d(augY, "int32");
  const yTrainTensor = tf.oneHot(yTrainIndices, numClasses);

  const xValTensor = tf.tensor3d(valX, [valX.length, SEQUENCE_LENGTH, featureSize]);
  const yValIndices = tf.tensor1d(valY, "int32");
  const yValTensor = tf.oneHot(yValIndices, numClasses);

  const model = createSequenceClassifier(numClasses, featureSize);

  let finalValAcc = 0;
  let finalLoss = 0;

  try {
    const batchSize = Math.min(16, Math.max(2, trainX.length));

    await model.fit(xTrainTensor, yTrainTensor, {
      epochs,
      batchSize,
      shuffle: true,
      validationData: [xValTensor, yValTensor],
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const loss = logs?.loss ?? 0;
          const acc = logs?.acc ?? logs?.accuracy ?? 0;
          const valLoss = logs?.val_loss ?? 0;
          const valAcc = logs?.val_acc ?? logs?.val_accuracy ?? 0;

          finalLoss = loss;
          finalValAcc = valAcc;

          if (options.onEpochEnd) {
            options.onEpochEnd({
              epoch: epoch + 1,
              totalEpochs: epochs,
              loss,
              acc,
              valLoss,
              valAcc,
            });
          }

          // Yield one animation frame so the UI progress bar & metrics stay silky smooth
          await tf.nextFrame();
        },
      },
    });

    return {
      model,
      labels,
      mode,
      featureSize,
      trainCount: trainX.length,
      valCount: valX.length,
      finalValAcc,
      finalLoss,
    };
  } finally {
    // Always free training tensors to prevent browser GPU memory leaks
    xTrainTensor.dispose();
    yTrainIndices.dispose();
    yTrainTensor.dispose();
    xValTensor.dispose();
    yValIndices.dispose();
    yValTensor.dispose();
  }
}

/**
 * Controlled A/B Experiment (Checkpoint 4):
 * Train Model A (Hands Only, 126 features) and Model B (Hands + Lips, 186 features)
 * on the EXACT SAME 80/20 train/validation split so the accuracy comparison is 100% fair!
 *
 * @param {import('./dataset.js').GestureDataset} dataset
 * @param {{ epochs?: number, onProgress?: (stage: string, pct: number) => void }} options
 */
export async function compareHandsVsMultimodal(dataset, options = {}) {
  const epochs = options.epochs ?? 30;
  const { rawSplit, valX } = buildTrainValSplit(dataset, "multimodal");

  // Train Model A: Hands Only (126 floats)
  const handsRes = await trainGestureModel(dataset, {
    epochs,
    mode: "hands",
    rawSplit,
    onEpochEnd: ({ epoch, totalEpochs }) => {
      if (options.onProgress) {
        options.onProgress(
          `Training Model A (Hands Only) · Epoch ${epoch}/${totalEpochs}`,
          (epoch / (totalEpochs * 2)) * 100
        );
      }
    },
  });

  // Measure single-clip inference speed for Model A
  const sampleSeq = rawSplit.valPairs[0]?.seq || [];
  const t0A = performance.now();
  predictSequence(handsRes.model, handsRes.labels, sampleSeq, "hands");
  const handsLatencyMs = performance.now() - t0A;

  // Train Model B: Hands + Lips (186 floats)
  const multiRes = await trainGestureModel(dataset, {
    epochs,
    mode: "multimodal",
    rawSplit,
    onEpochEnd: ({ epoch, totalEpochs }) => {
      if (options.onProgress) {
        options.onProgress(
          `Training Model B (Hands + Lips) · Epoch ${epoch}/${totalEpochs}`,
          50 + (epoch / (totalEpochs * 2)) * 100
        );
      }
    },
  });

  // Measure single-clip inference speed for Model B
  const t0B = performance.now();
  predictSequence(multiRes.model, multiRes.labels, sampleSeq, "multimodal");
  const multiLatencyMs = performance.now() - t0B;

  return {
    labels: handsRes.labels,
    trainCount: handsRes.trainCount,
    valCount: valX.length,
    handsOnly: {
      model: handsRes.model,
      valAcc: handsRes.finalValAcc,
      loss: handsRes.finalLoss,
      latencyMs: handsLatencyMs,
    },
    multimodal: {
      model: multiRes.model,
      valAcc: multiRes.finalValAcc,
      loss: multiRes.finalLoss,
      latencyMs: multiLatencyMs,
    },
    deltaAcc: multiRes.finalValAcc - handsRes.finalValAcc,
  };
}

/**
 * Run live prediction on the latest 60-frame sliding window.
 * Automatically inspects the model's input shape (126 vs. 186) so both Hands-Only
 * and Multimodal (Hands + Lips) models work without any shape mismatch.
 *
 * @param {tf.Sequential} model
 * @param {string[]} labels
 * @param {number[][]} frameBuffer
 * @param {"hands"|"multimodal"|null} [modeOverride=null]
 */
export function predictSequence(model, labels, frameBuffer, modeOverride = null) {
  const modelFeatureSize = model?.inputs?.[0]?.shape?.[2];
  const featureSize = modeOverride
    ? getFeatureSizeForMode(modeOverride)
    : modelFeatureSize || FEATURE_SIZE;

  const prepared = prepareSequenceFeatures(frameBuffer, featureSize);

  const probabilities = tf.tidy(() => {
    const input = tf.tensor3d([prepared], [1, SEQUENCE_LENGTH, featureSize]);
    const output = model.predict(input);
    return Array.from(output.dataSync());
  });

  const scores = labels
    .map((label, idx) => ({
      label,
      confidence: probabilities[idx] ?? 0,
    }))
    .sort((a, b) => b.confidence - a.confidence);

  return {
    topLabel: scores[0]?.label ?? "",
    topConfidence: scores[0]?.confidence ?? 0,
    scores,
  };
}

/**
 * Persist the trained TensorFlow.js neural network into the browser's IndexedDB
 * (overwriting the single saved slot so storage never piles up).
 *
 * MEMORY FOOTPRINT:
 * Our compact 1D-CNN has ~32,700 float32 weights ≈ 130 KB (~0.13 MB)—smaller than
 * a single smartphone photo and stored on disk in IndexedDB (not active RAM).
 */
export async function saveTrainedBrain(model, labels, meta = {}) {
  try {
    await model.save(BRAIN_MODEL_KEY);
    const payload = {
      labels,
      mode: meta.mode ?? "hands",
      valAcc: meta.valAcc ?? null,
      trainCount: meta.trainCount ?? null,
      valCount: meta.valCount ?? null,
      savedAt: new Date().toISOString(),
    };
    window.localStorage.setItem(BRAIN_META_KEY, JSON.stringify(payload));
    return true;
  } catch (err) {
    console.warn("Could not save trained brain to IndexedDB:", err);
    return false;
  }
}

/**
 * Reload a previously saved neural network from IndexedDB on page load so live
 * translation works instantly without re-training.
 */
export async function loadTrainedBrain() {
  try {
    const rawMeta = window.localStorage.getItem(BRAIN_META_KEY);
    if (!rawMeta) return null;
    const meta = JSON.parse(rawMeta);
    if (!Array.isArray(meta.labels) || meta.labels.length < 2) return null;

    const model = await tf.loadLayersModel(BRAIN_MODEL_KEY);
    return { model, labels: meta.labels, meta };
  } catch (err) {
    // No saved model yet or browser cleared IndexedDB — start cleanly without error
    return null;
  }
}

/**
 * Remove the saved neural network from IndexedDB and clear its metadata.
 */
export async function clearTrainedBrain() {
  try {
    window.localStorage.removeItem(BRAIN_META_KEY);
    await tf.io.removeModel(BRAIN_MODEL_KEY);
  } catch {
    // Ignore if no model was stored yet
  }
}
