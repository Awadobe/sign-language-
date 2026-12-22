# Product Requirements Document (PRD): Sign-to-Text Lab

## 1. Agent Instructions (Mandatory for Antigravity / Codex)

* **Auto-Logging Rule:** After completing each checkpoint or major edit, you MUST automatically append a concise entry to `PROGRESS_LOG.md` summarizing what was built, what files changed, any bugs fixed, and the core AI concept demonstrated.
* **Keep It Modular & Phased:** Build one checkpoint at a time. Do not jump ahead to future checkpoints until the current one is tested and verified.
* **Explain Simply:** Keep code cleanly commented in plain English so a non-engineer can learn how the AI pipeline works.

---

## 2. Tech Stack

* **Frontend & Styling:** HTML5, JavaScript (ES Modules or Vite), **Tailwind CSS** (via CDN or Vite), Lucide Icons.
* **Computer Vision (Local):** `@mediapipe/tasks-vision` (HandLandmarker + FaceLandmarker).
* **Machine Learning (Local):** `@tensorflow/tfjs` (TensorFlow.js for in-browser training & inference).
* **Benchmarking (Day 2):** Frontier Vision API (via user-provided API key).

---

## 3. UI / UX Design Requirements

This must look like a **polished, modern AI Research Studio**—not a plain default webpage.

* **Aesthetic:** Sleek dark-mode interface (`#0B0F19` background, subtle slate/glassmorphic cards with `1px` borders, crisp indigo/emerald/amber accent colors, modern sans-serif typography like Inter + monospace for live coordinates/metrics).
* **Layout:** Responsive 2-column studio layout:
  * **Left Column (60–65%):** Live webcam viewport with rounded corners, subtle glowing status border (e.g., green when hand detected, pulsing red when recording), floating HUD badges (FPS, Active Model, Mode), and crisp neon-styled MediaPipe skeleton overlay.
  * **Right Column (35–40%):** Clean tabbed control & inspector panel (`1. Inspector`, `2. Dataset`, `3. Train`, `4. Benchmark`) so the interface stays uncluttered as new checkpoints are added.
* **Visual Feedback:** Smooth animated confidence bars for predictions, clear recording countdowns, toast notifications for saved/exported data, and clean metric cards for loss/accuracy.

---

## 4. Phased Functional Requirements

### Checkpoint 1: The "Eyes" (Real-Time Landmark Extraction)

* Request webcam access and render a mirrored live video feed on an HTML `<canvas>`.
* Run MediaPipe `HandLandmarker` locally in the browser and draw the 21 hand keypoints + connecting skeleton lines.
* **Inspector Panel ("What the AI Sees"):**
  * Live FPS counter and detection badge (`Hand Detected` / `No Hand`).
  * Live monospace readout of Landmark `#0` (Wrist) and Landmark `#8` (Index Tip) `(x, y, z)` coordinates.
  * Toggle switch: **Wrist-Relative Normalization** (subtracts Landmark `#0` from all other landmarks so the user can see position-invariant math in action).

### Checkpoint 2: The "Data" (Custom Dataset Recorder)

* Allow creating/selecting gesture labels (default starter set: `Hello`, `Thank You`, `Yes`, `No`, `Stop`).
* **Record Clip Button:** Captures a fixed-length sequence (30 consecutive frames, \~1 second) of wrist-normalized landmarks per sample, with a visual countdown/progress ring.
* Display sample count badges per gesture (target: 20–30 clips each) with ability to delete individual classes/clips.
* **Export / Import JSON:** Download and reload the recorded dataset so work is never lost on refresh.

### Checkpoint 3: The "Brain" (In-Browser Training & Live Inference)

* Automatically split recorded data into **80% Training / 20% Validation**.
* Train a lightweight TensorFlow.js sequence classifier directly in the browser.
* Display live training progress: current epoch, training loss, and validation accuracy.
* **Live Prediction HUD:** Show top predicted gesture, animated confidence bars for all classes, and a configurable confidence threshold slider (default `75%`) to filter out noisy guesses.

### Checkpoint 4: The "Experiment" (Multimodal Fusion & Benchmarking)

* Add a toggle to enable MediaPipe `FaceLandmarker` (extracting lip/mouth landmarks).
* Support training and comparing **Model A (Hands Only)** vs. **Model B (Hands + Lips)**.
* Add a **Benchmark Tab** to send a captured test clip/frames to a Frontier Vision API (using an API key input) and log side-by-side accuracy and latency (ms) against the local models.