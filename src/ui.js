/**
 * ui.js — DOM updates for the HUD telemetry pills, camera states, and
 * "What the AI Sees" Landmark Inspector panel.
 */

import {
  INSPECTED_LANDMARKS,
  formatCoord,
  mirrorLandmarksX,
  normalizeWristRelative,
} from "./landmarks.js";

/**
 * Grab all DOM elements once at startup to avoid repeated document queries in the 60fps loop.
 */
export function getUIElements() {
  const coordsRows = new Map();
  document.querySelectorAll("#coords-tbody tr[data-landmark-id]").forEach((row) => {
    const id = Number(row.dataset.landmarkId);
    coordsRows.set(id, {
      x: row.querySelector('[data-axis="x"]'),
      y: row.querySelector('[data-axis="y"]'),
      z: row.querySelector('[data-axis="z"]'),
    });
  });

  return {
    stageFrame: document.getElementById("stage-frame"),
    stageOverlay: document.getElementById("stage-overlay"),
    overlayLoading: document.getElementById("overlay-loading"),
    overlayIdle: document.getElementById("overlay-idle"),
    overlayError: document.getElementById("overlay-error"),
    loadingTitle: document.getElementById("loading-title"),
    loadingSubtitle: document.getElementById("loading-subtitle"),
    errorTitle: document.getElementById("error-title"),
    errorMessage: document.getElementById("error-message"),

    cameraToggleBtn: document.getElementById("camera-toggle-btn"),
    cameraToggleLabel: document.getElementById("camera-toggle-label"),
    overlayStartBtn: document.getElementById("overlay-start-btn"),
    retryCameraBtn: document.getElementById("retry-camera-btn"),

    hudFps: document.getElementById("hud-fps"),
    hudHands: document.getElementById("hud-hands"),
    hudLatency: document.getElementById("hud-latency"),
    cameraStatusPill: document.getElementById("camera-status-pill"),
    cameraStatusText: document.getElementById("camera-status-text"),

    detectionBadge: document.getElementById("detection-badge"),
    detectionBadgeText: document.getElementById("detection-badge-text"),
    handsCountDisplay: document.getElementById("hands-count-display"),
    handednessPills: document.getElementById("handedness-pills"),

    normalizeToggle: document.getElementById("normalize-toggle"),
    landmarkIdsToggle: document.getElementById("landmark-ids-toggle"),
    lipTrackingToggle: document.getElementById("lip-tracking-toggle"),
    legendLips: document.getElementById("legend-lips"),
    coordModeCaption: document.getElementById("coord-mode-caption"),
    handSelector: document.getElementById("hand-selector"),
    handTabButtons: Array.from(document.querySelectorAll(".hand-tab")),
    coordsRows,

    // Tabs & synced top roadmap strip
    tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanes: Array.from(document.querySelectorAll(".tab-pane")),
    roadmapSteps: Array.from(document.querySelectorAll(".roadmap-step[data-target]")),

    // Dataset UI
    datasetClassesList: document.getElementById("dataset-classes"),
    newClassInput: document.getElementById("new-class-input"),
    addClassBtn: document.getElementById("add-class-btn"),
    recordBtn: document.getElementById("record-btn"),
    recordBtnText: document.getElementById("record-btn-text"),
    countdownSelect: document.getElementById("countdown-select"),
    dataLipToggle: document.getElementById("data-lip-toggle"),
    undoClipBtn: document.getElementById("undo-clip-btn"),
    recordStatus: document.getElementById("record-status"),
    recordProgress: document.getElementById("record-progress"),
    recordedClipsSection: document.getElementById("recorded-clips-section"),
    recordedClipsHeading: document.getElementById("recorded-clips-heading"),
    recordedClipsList: document.getElementById("recorded-clips-list"),
    clearClassClipsBtn: document.getElementById("clear-class-clips-btn"),
    storageStatusBadge: document.getElementById("storage-status-badge"),
    exportDatasetBtn: document.getElementById("export-dataset-btn"),
    importDatasetInput: document.getElementById("import-dataset-input"),
    clearDatasetBtn: document.getElementById("clear-dataset-btn"),

    // Brain / Training & Live Inference UI (Checkpoint 3)
    trainReadinessText: document.getElementById("train-readiness-text"),
    epochsSelect: document.getElementById("epochs-select"),
    trainModelBtn: document.getElementById("train-model-btn"),
    clearBrainBtn: document.getElementById("clear-brain-btn"),
    trainStatus: document.getElementById("train-status"),
    trainProgress: document.getElementById("train-progress"),
    metricEpoch: document.getElementById("metric-epoch"),
    metricLoss: document.getElementById("metric-loss"),
    metricValAcc: document.getElementById("metric-val-acc"),
    livePredictToggle: document.getElementById("live-predict-toggle"),
    thresholdSlider: document.getElementById("threshold-slider"),
    thresholdValue: document.getElementById("threshold-value"),
    confidenceBars: document.getElementById("confidence-bars"),
    predictionHud: document.getElementById("prediction-hud"),
    predictionHudLabel: document.getElementById("prediction-hud-label"),
    predictionHudConf: document.getElementById("prediction-hud-conf"),
    recordHud: document.getElementById("record-hud"),
    recordHudEyebrow: document.getElementById("record-hud-eyebrow"),
    recordHudValue: document.getElementById("record-hud-value"),

    // Translated Sentence Strip UI
    sentenceStrip: document.getElementById("sentence-strip"),
    sentenceOutput: document.getElementById("sentence-output"),
    sentenceSpeakBtn: document.getElementById("sentence-speak-btn"),
    sentenceUndoBtn: document.getElementById("sentence-undo-btn"),
    sentenceClearBtn: document.getElementById("sentence-clear-btn"),

    // Checkpoint 4: Experiment Tab (Multimodal A/B & Gemini Benchmark)
    expLipToggle: document.getElementById("exp-lip-toggle"),
    lipClipsBadge: document.getElementById("lip-clips-badge"),
    compareModelsBtn: document.getElementById("compare-models-btn"),
    activateMultimodalBtn: document.getElementById("activate-multimodal-btn"),
    compareStatus: document.getElementById("compare-status"),
    compareProgress: document.getElementById("compare-progress"),
    abResultsGrid: document.getElementById("ab-results-grid"),
    abHandsAcc: document.getElementById("ab-hands-acc"),
    abHandsMeta: document.getElementById("ab-hands-meta"),
    abMultiAcc: document.getElementById("ab-multi-acc"),
    abMultiMeta: document.getElementById("ab-multi-meta"),
    abDeltaBanner: document.getElementById("ab-delta-banner"),

    geminiApiKeyInput: document.getElementById("gemini-api-key"),
    benchGroundTruthSelect: document.getElementById("bench-ground-truth"),
    benchRunBtn: document.getElementById("bench-run-btn"),
    benchStatus: document.getElementById("bench-status"),
    benchSummary: document.getElementById("bench-summary"),
    benchLocalSummary: document.getElementById("bench-local-summary"),
    benchCloudSummary: document.getElementById("bench-cloud-summary"),
    benchSpeedupPill: document.getElementById("bench-speedup-pill"),
    benchTableWrap: document.getElementById("bench-table-wrap"),
    benchResultsBody: document.getElementById("bench-results-body"),
    benchFooterActions: document.getElementById("bench-footer-actions"),
    benchExportCsvBtn: document.getElementById("bench-export-csv-btn"),
    benchClearBtn: document.getElementById("bench-clear-btn"),
  };
}

/**
 * Switch the viewport between "idle", "loading", "active", and "error" states.
 */
export function setAppViewState(ui, state, detail = {}) {
  ui.overlayLoading.hidden = state !== "loading";
  ui.overlayIdle.hidden = state !== "idle";
  ui.overlayError.hidden = state !== "error";
  ui.stageOverlay.hidden = state === "active";

  if (state === "loading") {
    ui.stageFrame.dataset.state = "loading";
    ui.loadingTitle.textContent = detail.title || "Initializing Hand Landmarker…";
    ui.loadingSubtitle.textContent =
      detail.subtitle || "Loading MediaPipe WASM runtime and local 21-point hand model.";
    setStatusPill(ui.cameraStatusPill, ui.cameraStatusText, "status-loading", "Loading…");
    ui.cameraToggleBtn.disabled = true;
    ui.cameraToggleLabel.textContent = "Starting…";
    ui.cameraToggleBtn.classList.remove("btn-danger");
    ui.cameraToggleBtn.classList.add("btn-primary");
  } else if (state === "active") {
    ui.stageFrame.dataset.state = "active";
    setStatusPill(ui.cameraStatusPill, ui.cameraStatusText, "status-active", "Camera Active");
    ui.cameraToggleBtn.disabled = false;
    ui.cameraToggleLabel.textContent = "Stop Camera";
    ui.cameraToggleBtn.classList.remove("btn-primary");
    ui.cameraToggleBtn.classList.add("btn-danger");
  } else if (state === "error") {
    ui.stageFrame.dataset.state = "error";
    ui.errorTitle.textContent = detail.title || "Camera Error";
    ui.errorMessage.textContent = detail.message || "Unable to access webcam.";
    setStatusPill(ui.cameraStatusPill, ui.cameraStatusText, "status-error", "Camera Blocked");
    ui.cameraToggleBtn.disabled = false;
    ui.cameraToggleLabel.textContent = "Retry Camera";
    ui.cameraToggleBtn.classList.remove("btn-danger");
    ui.cameraToggleBtn.classList.add("btn-primary");
    resetTelemetry(ui);
  } else {
    // idle
    ui.stageFrame.dataset.state = "idle";
    setStatusPill(ui.cameraStatusPill, ui.cameraStatusText, "status-idle", "Camera Idle");
    ui.cameraToggleBtn.disabled = false;
    ui.cameraToggleLabel.textContent = "Start Camera";
    ui.cameraToggleBtn.classList.remove("btn-danger");
    ui.cameraToggleBtn.classList.add("btn-primary");
    resetTelemetry(ui);
  }
}

function setStatusPill(pillEl, textEl, statusClass, text) {
  pillEl.classList.remove("status-idle", "status-loading", "status-active", "status-error");
  pillEl.classList.add(statusClass);
  textEl.textContent = text;
}

export function resetTelemetry(ui) {
  ui.hudFps.textContent = "--";
  ui.hudHands.textContent = "0 / 2";
  ui.hudLatency.textContent = "-- ms";
  updateInspector(ui, [], { wristRelative: ui.normalizeToggle.checked, selectedHandIndex: 0 });
}

/**
 * Update HUD performance counters (FPS, hand count, inference ms).
 */
export function updateHudTelemetry(ui, { fps, handCount, latencyMs }) {
  ui.hudFps.textContent = fps > 0 ? String(Math.round(fps)) : "--";
  ui.hudHands.textContent = `${handCount} / 2`;
  ui.hudLatency.textContent = `${latencyMs.toFixed(1)} ms`;
  ui.stageFrame.dataset.state = handCount > 0 ? "active-detected" : "active";
}

/**
 * Update the right-hand "What the AI Sees" inspector panel with current hand data.
 */
export function updateInspector(ui, hands, { wristRelative, selectedHandIndex }) {
  const count = hands.length;
  ui.handsCountDisplay.textContent = String(count);

  // Update detection status badge
  if (count > 0) {
    const label = count === 1 ? "1 Hand Detected" : "2 Hands Detected";
    setStatusPill(ui.detectionBadge, ui.detectionBadgeText, "status-active", label);
  } else {
    setStatusPill(ui.detectionBadge, ui.detectionBadgeText, "status-idle", "No Hand");
  }

  // Update mode label under Key Landmarks heading
  if (wristRelative) {
    ui.coordModeCaption.textContent = "Wrist-Relative (Wrist = 0.00)";
    ui.coordModeCaption.classList.add("is-normalized");
  } else {
    ui.coordModeCaption.textContent = "Raw Normalized (0.00–1.00)";
    ui.coordModeCaption.classList.remove("is-normalized");
  }

  // Render handedness chips
  ui.handednessPills.replaceChildren();
  if (count === 0) {
    const emptyChip = document.createElement("span");
    emptyChip.className = "hand-chip hand-chip-empty";
    emptyChip.textContent = "None detected";
    ui.handednessPills.appendChild(emptyChip);
  } else {
    hands.forEach((hand) => {
      const chip = document.createElement("span");
      const toneClass = hand.handedness === "Left" ? "hand-chip-left" : "hand-chip-right";
      chip.className = `hand-chip ${toneClass}`;
      const pct = Math.round((hand.score || 0) * 100);
      chip.textContent = `${hand.handedness} (${pct}%)`;
      ui.handednessPills.appendChild(chip);
    });
  }

  // Show Hand 1 / Hand 2 selector only when 2 hands are visible
  ui.handSelector.hidden = count < 2;
  const activeIndex = Math.min(selectedHandIndex, Math.max(0, count - 1));
  if (count >= 2) {
    ui.handTabButtons.forEach((btn, idx) => {
      const hand = hands[idx];
      btn.textContent = hand ? `${hand.handedness}` : `Hand ${idx + 1}`;
      btn.classList.toggle("is-active", idx === activeIndex);
    });
  }

  // Update the 4-row coordinate readout table (#0, #4, #8, #12)
  const inspectedHand = hands[activeIndex];
  if (!inspectedHand) {
    for (const { id } of INSPECTED_LANDMARKS) {
      const cells = ui.coordsRows.get(id);
      if (!cells) continue;
      cells.x.textContent = "--";
      cells.y.textContent = "--";
      cells.z.textContent = "--";
    }
    return;
  }

  // First mirror X so coordinates match what the user sees on the mirrored canvas;
  // then optionally subtract #0 Wrist to demonstrate position invariance.
  const mirrored = mirrorLandmarksX(inspectedHand.rawLandmarks);
  const displayLandmarks = wristRelative ? normalizeWristRelative(mirrored) : mirrored;

  for (const { id } of INSPECTED_LANDMARKS) {
    const pt = displayLandmarks[id];
    const cells = ui.coordsRows.get(id);
    if (!pt || !cells) continue;

    cells.x.textContent = formatCoord(pt.x, wristRelative);
    cells.y.textContent = formatCoord(pt.y, wristRelative);
    cells.z.textContent = formatCoord(pt.z, wristRelative);
  }
}

/**
 * Render the Dataset classes list in the Data tab.
 */
export function renderDatasetClasses(ui, dataset, selectedClass, onSelect, onDelete) {
  ui.datasetClassesList.replaceChildren();

  dataset.classes.forEach(cls => {
    const row = document.createElement("div");
    row.className = `class-row ${cls === selectedClass ? 'is-selected' : ''}`;
    
    // Select class on row click
    row.addEventListener("click", () => onSelect(cls));

    const leftGroup = document.createElement("div");
    leftGroup.style.display = "flex";
    leftGroup.style.alignItems = "center";
    leftGroup.style.gap = "8px";

    const name = document.createElement("span");
    name.className = "class-name";
    name.textContent = cls;

    const count = document.createElement("span");
    count.className = "class-count mono";
    count.textContent = `${dataset.getSampleCount(cls)} clips`;

    leftGroup.appendChild(name);
    leftGroup.appendChild(count);

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "class-delete";
    deleteBtn.textContent = "×";
    deleteBtn.title = `Delete entire "${cls}" gesture class`;
    deleteBtn.setAttribute("aria-label", `Delete entire ${cls} gesture class`);
    deleteBtn.addEventListener("click", (e) => {
      e.stopPropagation(); // don't trigger row selection
      const count = dataset.getSampleCount(cls);
      const warning =
        count > 0
          ? `Delete the entire "${cls}" class AND its ${count} recorded clip(s)?\n\n(Tip: To delete only a bad clip without removing the class, select "${cls}" and delete the clip below.)`
          : `Delete the gesture class "${cls}"?`;
      if (confirm(warning)) {
        onDelete(cls);
      }
    });

    row.appendChild(leftGroup);
    row.appendChild(deleteBtn);

    ui.datasetClassesList.appendChild(row);
  });
}

/**
 * Render individual recorded clips for the currently selected class so users can
 * remove a single inaccurate clip without deleting the gesture class itself.
 */
export function renderSelectedClassClips(ui, dataset, selectedClass, isRecording, onDeleteClip) {
  const count = selectedClass ? dataset.getSampleCount(selectedClass) : 0;

  // Enable "Undo Last" whenever the selected class has at least 1 clip and isn't recording
  ui.undoClipBtn.disabled = !selectedClass || count === 0 || isRecording;

  if (!selectedClass || count === 0) {
    ui.recordedClipsSection.hidden = true;
    ui.recordedClipsList.replaceChildren();
    return;
  }

  ui.recordedClipsSection.hidden = false;
  ui.recordedClipsHeading.textContent = `${selectedClass} · ${count} ${count === 1 ? "clip" : "clips"}`;
  ui.recordedClipsList.replaceChildren();

  const clips = dataset.data[selectedClass] || [];
  for (let i = 0; i < count; i++) {
    const clip = clips[i];
    const hasLips =
      Array.isArray(clip) &&
      clip.some(
        (frame) =>
          Array.isArray(frame) && frame.length >= 186 && frame.slice(126).some((v) => v !== 0)
      );

    const pill = document.createElement("span");
    pill.className = "clip-pill mono";

    const label = document.createElement("span");
    label.textContent = hasLips ? `Clip #${i + 1} · +Lips` : `Clip #${i + 1}`;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "clip-delete";
    removeBtn.textContent = "×";
    removeBtn.title = `Delete Clip #${i + 1} (keeps "${selectedClass}" class)`;
    removeBtn.setAttribute("aria-label", `Delete Clip ${i + 1} from ${selectedClass}`);
    removeBtn.addEventListener("click", () => onDeleteClip(i));

    pill.appendChild(label);
    pill.appendChild(removeBtn);
    ui.recordedClipsList.appendChild(pill);
  }
}

/**
 * Reflect localStorage auto-save status in the Dataset Storage card.
 */
export function updateStorageBadge(ui, dataset) {
  if (!ui.storageStatusBadge) return;
  if (dataset.lastSaveStatus === "quota_error") {
    ui.storageStatusBadge.textContent = "Storage full — Export JSON";
    ui.storageStatusBadge.classList.add("is-warning");
  } else {
    ui.storageStatusBadge.textContent = "Auto-saved locally";
    ui.storageStatusBadge.classList.remove("is-warning");
  }
}

/**
 * Update the Brain tab's dataset readiness summary and Train button enabled state.
 */
export function updateTrainReadiness(ui, dataset, isTraining, untrainedClasses = [], hasUnsyncedData = false) {
  const trainable = dataset.getTrainableClasses(2);
  const trainableClips = trainable.reduce((sum, c) => sum + dataset.getSampleCount(c), 0);

  if (trainable.length < 2) {
    ui.trainReadinessText.textContent = "Need ≥ 2 gestures with ≥ 2 clips each";
    ui.trainReadinessText.classList.remove("is-normalized");
    ui.trainModelBtn.disabled = true;
  } else if (untrainedClasses.length > 0) {
    ui.trainReadinessText.textContent = `Click Train Model to add: ${untrainedClasses.join(", ")}`;
    ui.trainReadinessText.classList.add("is-normalized");
    ui.trainModelBtn.disabled = isTraining;
  } else if (hasUnsyncedData) {
    ui.trainReadinessText.textContent = `Clips updated (${trainableClips} clips) — click Train Model to refresh`;
    ui.trainReadinessText.classList.add("is-normalized");
    ui.trainModelBtn.disabled = isTraining;
  } else {
    ui.trainReadinessText.textContent = `${trainable.length} gestures · ${trainableClips} clips ready (80/20 split)`;
    ui.trainReadinessText.classList.add("is-normalized");
    ui.trainModelBtn.disabled = isTraining;
  }
}

/**
 * Update live training progress bar and Epoch / Loss / Validation Accuracy tiles.
 */
export function updateTrainingMetrics(ui, { epoch, totalEpochs, loss, valAcc }) {
  const pct = totalEpochs > 0 ? (epoch / totalEpochs) * 100 : 0;
  ui.trainProgress.style.width = `${pct}%`;
  ui.metricEpoch.textContent = `${epoch} / ${totalEpochs}`;
  ui.metricLoss.textContent = loss.toFixed(3);
  ui.metricValAcc.textContent = `${Math.round(valAcc * 100)}%`;
}

/**
 * Update the Live Prediction HUD (floating over the camera) and animated confidence bars.
 * Shows every gesture that has >= 2 recorded clips:
 *   - Trained gestures show live animated percentages (0%–100%).
 *   - Recorded gestures not yet in the saved Brain show a clear "Needs training" badge.
 *   - Gestures with 0 or 1 clips are hidden to keep the UI clean and uncluttered.
 */
export function updateLivePredictionUI(
  ui,
  prediction,
  { isPredicting, threshold, labels, pendingLabels = [] }
) {
  ui.predictionHud.hidden = !isPredicting;

  const baseScores = prediction
    ? prediction.scores
    : (labels || []).map((label) => ({ label, confidence: 0 }));

  renderConfidenceBars(ui, baseScores, threshold, pendingLabels);

  if (!isPredicting) {
    ui.predictionHud.classList.remove("is-confident");
    return;
  }

  // No prediction yet (either waiting for hand or filling the first 60-frame window)
  if (!prediction) {
    ui.predictionHud.classList.remove("is-confident");
    ui.predictionHudLabel.textContent = "Listening…";
    ui.predictionHudConf.textContent = "--%";
    return;
  }

  const pct = Math.round(prediction.topConfidence * 100);
  const meetsThreshold = prediction.topConfidence >= threshold;

  ui.predictionHud.classList.toggle("is-confident", meetsThreshold);
  ui.predictionHudLabel.textContent = meetsThreshold ? prediction.topLabel : "Uncertain";
  ui.predictionHudConf.textContent = `${pct}%`;
}

function renderConfidenceBars(ui, scores, threshold, pendingLabels = []) {
  const hasTrained = scores && scores.length > 0;
  const hasPending = pendingLabels && pendingLabels.length > 0;

  if (!hasTrained && !hasPending) {
    ui.confidenceBars.innerHTML =
      '<p class="empty-hint">Record ≥ 2 clips for at least 2 gestures, then click Train Model.</p>';
    return;
  }

  ui.confidenceBars.replaceChildren();

  // 1. Trained gestures (live animated bars)
  (scores || []).forEach((item, idx) => {
    const pct = Math.round(item.confidence * 100);
    const isTop = idx === 0 && item.confidence >= threshold;

    const row = document.createElement("div");
    row.className = `conf-row ${isTop ? "is-top" : ""}`;

    const header = document.createElement("div");
    header.className = "conf-row-header";

    const labelEl = document.createElement("span");
    labelEl.className = "conf-label";
    labelEl.textContent = item.label;

    const pctEl = document.createElement("span");
    pctEl.className = "conf-pct mono";
    pctEl.textContent = `${pct}%`;

    header.appendChild(labelEl);
    header.appendChild(pctEl);

    const track = document.createElement("div");
    track.className = "conf-track";

    const fill = document.createElement("div");
    fill.className = "conf-fill";
    fill.style.width = `${pct}%`;

    track.appendChild(fill);
    row.appendChild(header);
    row.appendChild(track);

    ui.confidenceBars.appendChild(row);
  });

  // 2. Recorded gestures (>=2 clips) not yet trained into the current Brain
  (pendingLabels || []).forEach((label) => {
    const row = document.createElement("div");
    row.className = "conf-row is-untrained";

    const header = document.createElement("div");
    header.className = "conf-row-header";

    const labelEl = document.createElement("span");
    labelEl.className = "conf-label";
    labelEl.textContent = label;

    const badge = document.createElement("span");
    badge.className = "conf-badge-untrained";
    badge.textContent = "Needs training";

    header.appendChild(labelEl);
    header.appendChild(badge);

    const track = document.createElement("div");
    track.className = "conf-track";

    row.appendChild(header);
    row.appendChild(track);
    ui.confidenceBars.appendChild(row);
  });
}

/**
 * Render the Live Translated Sentence Strip (chains recognized words into a phrase).
 */
export function renderSentenceStrip(ui, words, hasTrainedBrain) {
  const hasWords = words.length > 0;
  ui.sentenceSpeakBtn.disabled = !hasWords || !("speechSynthesis" in window);
  ui.sentenceUndoBtn.disabled = !hasWords;
  ui.sentenceClearBtn.disabled = !hasWords;

  ui.sentenceOutput.replaceChildren();

  if (!hasWords) {
    const placeholder = document.createElement("span");
    placeholder.className = "sentence-placeholder";
    placeholder.textContent = hasTrainedBrain
      ? "Brain is ready — sign words in front of the camera to build a sentence…"
      : "Train or load your Brain, then sign words to build a sentence here…";
    ui.sentenceOutput.appendChild(placeholder);
    return;
  }

  words.forEach((word, idx) => {
    const chip = document.createElement("span");
    chip.className = `sentence-word-chip ${idx === words.length - 1 ? "is-latest" : ""}`;
    chip.textContent = word;
    ui.sentenceOutput.appendChild(chip);
  });
}

/**
 * Update Checkpoint 4 Multimodal readiness & Ground-Truth dropdown options.
 */
export function updateExperimentReadiness(ui, dataset, trainedLabels, isBusy) {
  const trainable = dataset.getTrainableClasses(2);
  const lipClips = dataset.getLipClipCount();
  const totalClips = dataset.getTotalSamples();

  if (ui.lipClipsBadge) {
    ui.lipClipsBadge.textContent =
      lipClips > 0
        ? `${lipClips}/${totalClips} clips include lip movement`
        : "0 clips with lip data yet — turn on Lip Tracking & record in 2. Data";
  }

  if (ui.compareModelsBtn) {
    ui.compareModelsBtn.disabled = trainable.length < 2 || isBusy;
  }

  // Sync Ground-Truth dropdown with the currently trained Brain's vocabulary
  if (ui.benchGroundTruthSelect) {
    const prev = ui.benchGroundTruthSelect.value;
    ui.benchGroundTruthSelect.replaceChildren();

    if (!trainedLabels || trainedLabels.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Train Brain first…";
      ui.benchGroundTruthSelect.appendChild(opt);
    } else {
      trainedLabels.forEach((lbl) => {
        const opt = document.createElement("option");
        opt.value = lbl;
        opt.textContent = lbl;
        ui.benchGroundTruthSelect.appendChild(opt);
      });
      if (trainedLabels.includes(prev)) {
        ui.benchGroundTruthSelect.value = prev;
      }
    }
  }

  if (ui.benchRunBtn) {
    ui.benchRunBtn.disabled = !trainedLabels || trainedLabels.length < 2 || isBusy;
  }
}

/**
 * Render side-by-side results for Model A (Hands Only) vs. Model B (Hands + Lips).
 */
export function renderABComparison(ui, result) {
  if (!result || !ui.abResultsGrid) return;
  ui.abResultsGrid.hidden = false;

  const handsPct = Math.round((result.handsOnly.valAcc || 0) * 100);
  const multiPct = Math.round((result.multimodal.valAcc || 0) * 100);
  const deltaPct = Math.round((result.deltaAcc || 0) * 100);

  ui.abHandsAcc.textContent = `${handsPct}%`;
  ui.abHandsMeta.textContent = `126 pts · ${result.handsOnly.latencyMs.toFixed(1)} ms`;

  ui.abMultiAcc.textContent = `${multiPct}%`;
  ui.abMultiMeta.textContent = `186 pts · ${result.multimodal.latencyMs.toFixed(1)} ms`;

  const sign = deltaPct > 0 ? "+" : "";
  ui.abDeltaBanner.textContent =
    deltaPct > 0
      ? `Multimodal Gain: ${sign}${deltaPct}% validation accuracy on the same ${result.valCount}-clip exam`
      : deltaPct === 0
      ? `Tie (${handsPct}% vs ${multiPct}%) on this ${result.valCount}-clip exam — record more clips with lips to see separation`
      : `Delta: ${deltaPct}% (${handsPct}% vs ${multiPct}%) — record clips with Lip Tracking ON for similar signs`;
  ui.abDeltaBanner.classList.toggle("is-gain", deltaPct > 0);
}

/**
 * Render the Head-to-Head Local Brain vs. Gemini Vision benchmark table & summary.
 */
export function renderBenchmarkResults(ui, entries, summary) {
  const hasEntries = entries && entries.length > 0;

  if (ui.benchSummary) ui.benchSummary.hidden = !hasEntries;
  if (ui.benchTableWrap) ui.benchTableWrap.hidden = !hasEntries;
  if (ui.benchFooterActions) ui.benchFooterActions.hidden = !hasEntries;

  if (!hasEntries) return;

  ui.benchLocalSummary.textContent = `${Math.round(summary.localAcc)}% · ${summary.localAvgMs.toFixed(1)} ms`;
  ui.benchCloudSummary.textContent = `${Math.round(summary.cloudAcc)}% · ${Math.round(summary.cloudAvgMs)} ms`;
  ui.benchSpeedupPill.textContent =
    summary.speedup >= 1.5
      ? `Local Brain is ~${Math.round(summary.speedup)}× faster than Cloud Vision (${summary.total} trial${summary.total === 1 ? "" : "s"})`
      : `${summary.total} trial${summary.total === 1 ? "" : "s"} logged`;

  ui.benchResultsBody.replaceChildren();
  entries.forEach((row) => {
    const tr = document.createElement("tr");

    const tdSign = document.createElement("td");
    tdSign.textContent = row.groundTruth;
    tdSign.style.fontWeight = "600";

    const tdLocal = document.createElement("td");
    const localSpan = document.createElement("span");
    localSpan.className = row.localCorrect ? "bench-hit" : "bench-miss";
    localSpan.textContent = `${row.localCorrect ? "✓" : "✗"} ${row.localLabel}`;
    const localMs = document.createElement("span");
    localMs.className = "bench-ms mono";
    localMs.textContent = `${row.localLatencyMs.toFixed(1)} ms (${Math.round(row.localConfidence * 100)}%)`;
    tdLocal.appendChild(localSpan);
    tdLocal.appendChild(localMs);

    const tdCloud = document.createElement("td");
    const cloudSpan = document.createElement("span");
    cloudSpan.className = row.cloudCorrect ? "bench-hit" : "bench-miss";
    cloudSpan.textContent = `${row.cloudCorrect ? "✓" : "✗"} ${row.cloudLabel}`;
    if (row.cloudReasoning) {
      cloudSpan.title = row.cloudReasoning;
    }
    const cloudMs = document.createElement("span");
    cloudMs.className = "bench-ms mono";
    cloudMs.textContent = `${Math.round(row.cloudLatencyMs)} ms (${Math.round(row.cloudConfidence * 100)}%)`;
    tdCloud.appendChild(cloudSpan);
    tdCloud.appendChild(cloudMs);

    tr.appendChild(tdSign);
    tr.appendChild(tdLocal);
    tr.appendChild(tdCloud);
    ui.benchResultsBody.appendChild(tr);
  });
}

