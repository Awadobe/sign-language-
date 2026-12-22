/**
 * dataset.js — Manages our recorded gesture data dictionary and feature extraction.
 */

import { normalizeWristRelative } from "./landmarks.js";

export class GestureDataset {
  constructor() {
    // Default starter gestures
    this.classes = ["Hello", "Thank You", "Yes", "No", "Stop"];
    // this.data looks like: { "Hello": [ [frame1], [frame2], ...], "Yes": [...] }
    this.data = {};
    
    // Initialize empty array for each class
    this.classes.forEach(c => this.data[c] = []);
  }

  /**
   * Add a new gesture class label.
   */
  addClass(label) {
    const cleanLabel = label.trim();
    if (!cleanLabel || this.classes.includes(cleanLabel)) return false;
    
    this.classes.push(cleanLabel);
    this.data[cleanLabel] = [];
    return true;
  }

  /**
   * Remove a gesture class and all its recorded samples.
   */
  removeClass(label) {
    this.classes = this.classes.filter(c => c !== label);
    delete this.data[label];
  }

  /**
   * Save a single 30-frame recorded sequence to a class.
   */
  addSequence(label, sequenceFrames) {
    if (!this.data[label]) {
      this.data[label] = [];
    }
    this.data[label].push(sequenceFrames);
  }

  /**
   * Remove a single recorded clip by index without deleting the gesture class itself.
   */
  removeSequenceAt(label, index) {
    if (!this.data[label]) return false;
    if (index < 0 || index >= this.data[label].length) return false;
    this.data[label].splice(index, 1);
    return true;
  }

  /**
   * Undo (remove) the most recently recorded clip for a class.
   */
  removeLastSequence(label) {
    if (!this.data[label] || this.data[label].length === 0) return false;
    this.data[label].pop();
    return true;
  }

  /**
   * Clear all recorded clips for one class while keeping the class label intact.
   */
  clearClassSamples(label) {
    if (!this.data[label]) return;
    this.data[label] = [];
  }

  /**
   * Get the number of recorded sequences for a given class.
   */
  getSampleCount(label) {
    return this.data[label] ? this.data[label].length : 0;
  }

  /**
   * Clear the entire dataset for a fresh start.
   */
  clearAll() {
    this.classes.forEach(c => this.data[c] = []);
  }

  /**
   * Export the entire dataset to a downloaded JSON file.
   */
  exportJSON() {
    const exportObj = {
      version: "1.0",
      classes: this.classes,
      data: this.data
    };
    
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(exportObj));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", "sign-dataset.json");
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  }

  /**
   * Import a dataset from a loaded JSON string.
   */
  importJSON(jsonString) {
    try {
      const parsed = JSON.parse(jsonString);
      if (parsed.classes && parsed.data) {
        this.classes = parsed.classes;
        this.data = parsed.data;
        return true;
      }
    } catch (e) {
      console.error("Failed to parse dataset JSON", e);
    }
    return false;
  }
}

/**
 * Extracts a flat 126-number feature vector from a single video frame.
 * (21 joints * 3 axes * 2 hands = 126 numbers).
 * 
 * CORE AI CONCEPT (WRIST-RELATIVE NORMALIZATION):
 * We MUST use normalizeWristRelative here so that our recorded dataset is 
 * position-invariant. If we recorded raw coordinates, the neural network would 
 * overfit to where the user was sitting instead of learning the hand shape.
 * 
 * @param {Array<{rawLandmarks: Array}>} hands - Currently detected hands
 * @returns {Array<number>} A flat array of 126 floats.
 */
export function extractFeatureVector(hands) {
  // Initialize with zeros (if 0 or 1 hand is visible, the rest stays zero)
  const vector = new Array(126).fill(0);
  
  // We record up to 2 hands per frame
  const numHands = Math.min(hands.length, 2);
  
  for (let i = 0; i < numHands; i++) {
    // Subtract Wrist (0,0,0) from all joints for this hand
    const relativeLandmarks = normalizeWristRelative(hands[i].rawLandmarks);
    
    const offset = i * 63; // 21 joints * 3 coordinates
    
    relativeLandmarks.forEach((pt, ptIdx) => {
      vector[offset + ptIdx * 3 + 0] = pt.x;
      vector[offset + ptIdx * 3 + 1] = pt.y;
      vector[offset + ptIdx * 3 + 2] = pt.z;
    });
  }
  
  return vector;
}
