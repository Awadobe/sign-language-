/**
 * dataset.js — Manages our recorded gesture data dictionary, localStorage persistence,
 * and wrist-relative feature extraction.
 *
 * STORAGE CONCEPT:
 * Without persistence, JavaScript variables live only in RAM (wiped on refresh).
 * By auto-saving into `window.localStorage`, your custom gesture classes and
 * recorded clips stay saved privately inside your browser across refreshes.
 */

import { normalizeWristRelative } from "./landmarks.js";

const STORAGE_KEY = "sign-to-text-lab:dataset:v1";
const DEFAULT_CLASSES = ["Hello", "Thank You", "Yes", "No", "Stop"];

export class GestureDataset {
  constructor() {
    this.classes = [...DEFAULT_CLASSES];
    // Shape: { "Hello": [ sequence1, sequence2, ... ], ... }
    // Each sequence is 30 frames × 126 wrist-relative floats.
    this.data = {};
    this.classes.forEach((c) => {
      this.data[c] = [];
    });

    // Track whether the most recent localStorage write succeeded
    this.lastSaveStatus = "ready";

    // Automatically restore any previously saved classes & clips from this browser
    this.loadFromStorage();
  }

  /**
   * Load saved classes and clips from browser localStorage (if present).
   */
  loadFromStorage() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return false;

      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.classes) && parsed.data && typeof parsed.data === "object") {
        this.classes = parsed.classes;
        this.data = parsed.data;
        // Guarantee every listed class has an array entry
        this.classes.forEach((c) => {
          if (!Array.isArray(this.data[c])) this.data[c] = [];
        });
        this.lastSaveStatus = "loaded";
        return true;
      }
    } catch (err) {
      console.warn("Could not load saved dataset from localStorage; using defaults.", err);
    }
    return false;
  }

  /**
   * Persist current classes & clips to browser localStorage.
   * Returns true on success, or false if the browser's ~5MB quota is full.
   */
  saveToStorage() {
    try {
      const payload = {
        version: "1.0",
        updatedAt: new Date().toISOString(),
        classes: this.classes,
        data: this.data,
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      this.lastSaveStatus = "saved";
      return true;
    } catch (err) {
      console.warn("Failed to save dataset to localStorage (quota may be full).", err);
      this.lastSaveStatus = "quota_error";
      return false;
    }
  }

  /**
   * Add a new gesture class label and auto-save.
   */
  addClass(label) {
    const cleanLabel = label.trim();
    if (!cleanLabel || this.classes.includes(cleanLabel)) return false;

    this.classes.push(cleanLabel);
    this.data[cleanLabel] = [];
    this.saveToStorage();
    return true;
  }

  /**
   * Remove a gesture class and all its recorded samples, then auto-save.
   */
  removeClass(label) {
    this.classes = this.classes.filter((c) => c !== label);
    delete this.data[label];
    this.saveToStorage();
  }

  /**
   * Save a single 30-frame recorded sequence to a class and auto-save.
   */
  addSequence(label, sequenceFrames) {
    if (!this.data[label]) {
      this.data[label] = [];
    }
    this.data[label].push(sequenceFrames);
    this.saveToStorage();
  }

  /**
   * Remove a single recorded clip by index without deleting the gesture class itself.
   */
  removeSequenceAt(label, index) {
    if (!this.data[label]) return false;
    if (index < 0 || index >= this.data[label].length) return false;
    this.data[label].splice(index, 1);
    this.saveToStorage();
    return true;
  }

  /**
   * Undo (remove) the most recently recorded clip for a class.
   */
  removeLastSequence(label) {
    if (!this.data[label] || this.data[label].length === 0) return false;
    this.data[label].pop();
    this.saveToStorage();
    return true;
  }

  /**
   * Clear all recorded clips for one class while keeping the class label intact.
   */
  clearClassSamples(label) {
    if (!this.data[label]) return;
    this.data[label] = [];
    this.saveToStorage();
  }

  /**
   * Get the number of recorded sequences for a given class.
   */
  getSampleCount(label) {
    return this.data[label] ? this.data[label].length : 0;
  }

  /**
   * Return classes that have at least `minSamples` recorded clips (ready for training).
   */
  getTrainableClasses(minSamples = 2) {
    return this.classes.filter((c) => this.getSampleCount(c) >= minSamples);
  }

  /**
   * Total recorded clips across all classes.
   */
  getTotalSamples() {
    return this.classes.reduce((sum, c) => sum + this.getSampleCount(c), 0);
  }

  /**
   * Clear all recorded clips across every class (keeps class labels) and auto-save.
   */
  clearAll() {
    this.classes.forEach((c) => {
      this.data[c] = [];
    });
    this.saveToStorage();
  }

  /**
   * Export the entire dataset to a downloaded JSON file as a portable backup.
   */
  exportJSON() {
    const exportObj = {
      version: "1.0",
      classes: this.classes,
      data: this.data,
    };

    const blob = new Blob([JSON.stringify(exportObj)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const downloadAnchor = document.createElement("a");
    downloadAnchor.setAttribute("href", url);
    downloadAnchor.setAttribute("download", "sign-dataset.json");
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
    URL.revokeObjectURL(url);
  }

  /**
   * Import a dataset from a loaded JSON string and persist it to localStorage.
   */
  importJSON(jsonString) {
    try {
      const parsed = JSON.parse(jsonString);
      if (Array.isArray(parsed.classes) && parsed.data && typeof parsed.data === "object") {
        this.classes = parsed.classes;
        this.data = parsed.data;
        this.classes.forEach((c) => {
          if (!Array.isArray(this.data[c])) this.data[c] = [];
        });
        this.saveToStorage();
        return true;
      }
    } catch (e) {
      console.error("Failed to parse dataset JSON", e);
    }
    return false;
  }
}

/**
 * Round floats to 4 decimal places (e.g. 0.1428).
 * Why: Hand coordinates don't need 16 decimals of precision, and rounding shrinks
 * localStorage / JSON size by ~60% so you can store far more clips safely.
 */
function round4(n) {
  return Math.round(n * 10000) / 10000;
}

/**
 * Extracts a flat 126-number feature vector from a single video frame.
 * (21 joints × 3 axes × up to 2 hands = 126 numbers).
 *
 * CORE AI CONCEPT (WRIST-RELATIVE NORMALIZATION):
 * We subtract Wrist (#0) from every joint so our dataset is position-invariant.
 * Moving your hand to a different spot in the camera frame produces the exact same
 * numbers, allowing a small neural network to learn gesture shapes much faster.
 *
 * @param {Array<{rawLandmarks: Array<{x:number,y:number,z:number}>}>} hands
 * @returns {Array<number>} Flat array of 126 floats
 */
export function extractFeatureVector(hands) {
  const vector = new Array(126).fill(0);
  const numHands = Math.min(hands.length, 2);

  for (let i = 0; i < numHands; i++) {
    const relativeLandmarks = normalizeWristRelative(hands[i].rawLandmarks);
    const offset = i * 63; // 21 joints × 3 axes

    relativeLandmarks.forEach((pt, ptIdx) => {
      vector[offset + ptIdx * 3 + 0] = round4(pt.x);
      vector[offset + ptIdx * 3 + 1] = round4(pt.y);
      vector[offset + ptIdx * 3 + 2] = round4(pt.z);
    });
  }

  return vector;
}
