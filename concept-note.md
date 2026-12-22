# Concept Note: Sign-to-Text Lab (Multimodal Hand & Lip Recognition)

## 1. Project Overview

**Sign-to-Text Lab** is an experimental, browser-based AI application built for our 2-day Internal AI Challenge Week. It explores real-time translation of hand gestures and lip movements into text to help bridge communication between deaf/mute signers (including informal or non-fluent signers) and hearing individuals.

## 2. Why This Goes Beyond a Base Model

Standard frontier vision-language models (like GPT Vision or Gemini) are strong at analyzing single still images, but they struggle with live sign language for three reasons:

1. **Motion Over Time:** Sign language depends on movement sequences across consecutive frames, not isolated snapshots.
2. **Real-Time Latency:** Streaming raw video to a cloud API is too slow for live conversation.
3. **Lighting & Local Context:** Raw-pixel models degrade in dim lighting and do not recognize custom or informal gestures out of the box.

## 3. Core Experimental Hypothesis

1. **Landmark-Based Sequence ML:** Extracting lightweight 3D skeletal coordinates (hand joints + lip landmarks) locally in the browser and training a compact custom neural network will outperform a general-purpose base vision model on speed and custom gesture accuracy.
2. **Multimodal Fusion:** Combining **hand landmarks + lip movement landmarks** will achieve higher accuracy than hand landmarks alone, especially on similar gestures or in low-light conditions.

## 4. Scope & Learning Goals

* **Primary Focus:** Deepen hands-on understanding of end-to-end Machine Learning (feature extraction, wrist-relative normalization, dataset creation, neural network training, overfitting, and multimodal evaluation).
* **In Scope (48 Hours):** Live webcam landmark extraction (MediaPipe), custom dataset recording (5–10 gestures), in-browser neural network training (TensorFlow.js), live prediction UI, multimodal (Hands vs. Hands+Lips) testing, and benchmarking against a base Vision API.
* **Out of Scope (Phase 2):** Full ASL/BSL dictionary coverage, 3D avatar animation (saved as Phase 2 / Pitch 4), mobile native deployment, or production user accounts.

In Scope (48-Hour Core Build): Browser-based live webcam landmark extraction (MediaPipe), custom recording of 5–10 gestures, in-browser neural network training (TensorFlow.js), live prediction UI, multimodal (hands + lips) comparison test, and side-by-side benchmarking against a base vision API.
Stretch Goal (Only if Core Build Finishes Early): Adding a lightweight Speech-to-Gloss browser tab (Pitch 3) using local Whisper / Web Speech API.
other Scope for This Sprint: Full ASL/BSL dictionary coverage, 3D avatar animation (saved as Phase 2 / Pitch 4), mobile native deployment, or production user accounts.
