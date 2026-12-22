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

export const SEQUENCE_LENGTH = 60; // ~2.0 seconds at 30 FPS for full arm/chest-to-hand signs
export const FEATURE_SIZE = 126;

/**
 * Resample any recorded sequence (e.g., an older 30-frame clip) to `targetLength`
 * frames using nearest-neighbor time indexing.
 *
 * WHY THIS MATTERS IN ML:
 * Neural networks require every training input to have the exact same tensor shape
 * ([60, 126]). Resampling lets older 30-frame clips work seamlessly alongside new
 * 60-frame clips without throwing a shape mismatch error.
 */
function normalizeSequenceLength(seq, targetLength = SEQUENCE_LENGTH) {
  if (!Array.isArray(seq) || seq.length === 0) {
    return Array.from({ length: targetLength }, () => new Array(FEATURE_SIZE).fill(0));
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
export function buildTrainValSplit(dataset) {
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
      trainPairs.push({ seq: normalizeSequenceLength(seq), classIndex });
    });
    clips.slice(splitIndex).forEach((seq) => {
      valPairs.push({ seq: normalizeSequenceLength(seq), classIndex });
    });
  });

  // Shuffle combined training set so batches contain a healthy mix of every gesture
  const shuffledTrain = shuffleArray(trainPairs);
  const shuffledVal = shuffleArray(valPairs);

  return {
    labels,
    trainX: shuffledTrain.map((p) => p.seq),
    trainY: shuffledTrain.map((p) => p.classIndex),
    valX: shuffledVal.map((p) => p.seq),
    valY: shuffledVal.map((p) => p.classIndex),
  };
}

/**
 * Create a compact, fast 1D-CNN sequence classifier for [30, 126] hand motion clips.
 *
 * @param {number} numClasses
 * @returns {tf.Sequential}
 */
function createSequenceClassifier(numClasses) {
  const model = tf.sequential();

  // Layer 1: Scan short 3-frame motion snippets across the 30-frame clip
  model.add(
    tf.layers.conv1d({
      inputShape: [SEQUENCE_LENGTH, FEATURE_SIZE],
      filters: 32,
      kernelSize: 3,
      padding: "same",
      activation: "relu",
    })
  );

  // Dropout randomly turns off 20% of neurons during training to prevent memorizing noise
  model.add(tf.layers.dropout({ rate: 0.2 }));

  // Layer 2: Combine short movements into higher-level gesture patterns
  model.add(
    tf.layers.conv1d({
      filters: 64,
      kernelSize: 3,
      padding: "same",
      activation: "relu",
    })
  );

  // GlobalAveragePooling condenses the 30 frames into one summary vector,
  // making predictions resilient even if you start a sign slightly early or late.
  model.add(tf.layers.globalAveragePooling1d());

  // Dense decision layer
  model.add(tf.layers.dense({ units: 32, activation: "relu" }));
  model.add(tf.layers.dropout({ rate: 0.2 }));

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
export async function trainGestureModel(dataset, options = {}) {
  const epochs = options.epochs ?? 30;
  const { labels, trainX, trainY, valX, valY } = buildTrainValSplit(dataset);
  const numClasses = labels.length;

  // Convert JS arrays into GPU/CPU TensorFlow tensors
  const xTrainTensor = tf.tensor3d(trainX, [trainX.length, SEQUENCE_LENGTH, FEATURE_SIZE]);
  const yTrainIndices = tf.tensor1d(trainY, "int32");
  const yTrainTensor = tf.oneHot(yTrainIndices, numClasses);

  const xValTensor = tf.tensor3d(valX, [valX.length, SEQUENCE_LENGTH, FEATURE_SIZE]);
  const yValIndices = tf.tensor1d(valY, "int32");
  const yValTensor = tf.oneHot(yValIndices, numClasses);

  const model = createSequenceClassifier(numClasses);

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
 * Run live prediction on the latest 30-frame sliding window.
 * Uses `tf.tidy()` so every temporary tensor is automatically cleaned up after inference.
 *
 * @param {tf.Sequential} model
 * @param {string[]} labels
 * @param {number[][]} frameBuffer - Array of 30 frames (each length 126)
 * @returns {{ topLabel: string, topConfidence: number, scores: Array<{ label: string, confidence: number }> }}
 */
export function predictSequence(model, labels, frameBuffer) {
  const probabilities = tf.tidy(() => {
    const input = tf.tensor3d([frameBuffer], [1, SEQUENCE_LENGTH, FEATURE_SIZE]);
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
