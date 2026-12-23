# Sign-to-Text Lab — Progress & Learning Log

**Current Project Description:**\
A browser-based AI experiment testing whether a lightweight custom neural network trained on local 3D hand and lip landmarks (MediaPipe + TensorFlow.js) can outperform a base vision model on real-time gesture recognition, latency, and low-light resilience.

---

## Log Entries

*(AI Agent: Append a new entry here after every completed checkpoint or major change.)*

### \[Checkpoint 0\] Project Setup & Planning

* **Status:** Ready to start
* **Summary:** Created `concept-note.md`, `prd.md`, and `PROGRESS_LOG.md`. Scoped the build into 4 phased checkpoints with a modern dark-mode AI Studio UI.
* **Next Step:** Build Checkpoint 1 (Webcam + MediaPipe Hand Landmarker + Live Coordinate Inspector).

---

### \[Checkpoint 1\] The "Eyes" — Real-Time Hand Landmark Extraction

* **Date:** 2026-12-22
* **Status:** Complete & Verified Locally
* **Checkpoint Goal:** Build a clean, modular browser-based webcam and MediaPipe `HandLandmarker` pipeline (`runningMode: "VIDEO"`, `numHands: 2`) with a dark-mode AI Research Studio UI ("Sign-to-Text Lab") and live "What the AI Sees" coordinate inspector featuring wrist-relative normalization.

#### Files Created / Modified
* **GitHub Safety:**
  * `.gitignore` *(created)* — Excludes `node_modules/`, `dist/`, `.vite/`, `.env`, `.env.local`, `.env.*.local`, `.DS_Store`, `Thumbs.db`, and `*.log` so secrets and build artifacts never get committed.
  * `.env.example` *(created)* — Safe placeholder (`GEMINI_API_KEY=your_key_here`) documenting that Day 2 Gemini benchmarking will remain local-only via the official Google Gen AI SDK (`@google/genai` in JS or `google-genai` in Python) and that API keys must never be shipped inside a public frontend bundle.
* **Project Config:**
  * `package.json` & `package-lock.json` *(created)* — Vanilla JS + Vite project setup.
  * `vite.config.js` *(created)* — Excludes `input-switch-polyfill` from Vite's JS pre-bundler so its companion stylesheet resolves cleanly.
* **Application Code:**
  * `index.html` *(created)* — Semantic two-column studio shell with header roadmap strip (Checkpoints 1–4), mirrored camera viewport + HUD pills, and right-side "What the AI Sees" inspector panel.
  * `src/styles.css` *(created)* — Dark-mode studio styling (`#0B0F17` canvas, `#111827` cards, `1px` `rgba(255,255,255,0.08)` borders, `#22D3EE` cyan & `#F59E0B` amber accents, `Inter` + `JetBrains Mono` with `tabular-nums`, accessible switches & responsive layout).
  * `src/camera.js` *(created)* — Webcam stream setup/teardown via `getUserMedia` with plain-English permission/device error states and Retry handling.
  * `src/handTracker.js` *(created)* — Initializes `@mediapipe/tasks-vision` `HandLandmarker` locally via pinned WASM (`0.10.35`) and the official `hand_landmarker.task` float16 model with GPU-to-CPU fallback, `runningMode: "VIDEO"`, and `numHands: 2`.
  * `src/landmarks.js` *(created)* — 21-point hand skeleton topology (`HAND_CONNECTIONS`), wrist-relative subtraction math (`normalizeWristRelative`), mirrored X display helper, and coordinate formatting.
  * `src/renderer.js` *(created)* — High-DPI (`devicePixelRatio`) canvas renderer that draws the mirrored webcam video and aligned 21-joint skeletons into one shared coordinate frame, distinguishing Right (cyan) vs. Left (amber) hands, highlighting `#0 Wrist` as the anchor, and rendering optional joint IDs (`0–20`).
  * `src/ui.js` *(created)* — Updates HUD telemetry pills (FPS, Hands Detected, Inference `ms`), camera status states, handedness badges, and the `#0 Wrist` / `#4 Thumb Tip` / `#8 Index Tip` / `#12 Middle Tip` coordinate table.
  * `src/main.js` *(created)* — Coordinates app lifecycle, `requestAnimationFrame` video-frame loop with `lastVideoTime` deduplication, strictly monotonic timestamps, and inspector toggle wiring.
* **Documentation:**
  * `progress-learning-log.md` *(updated)* — Appended this Checkpoint 1 log entry.

#### Libraries Installed
* `@mediapipe/tasks-vision` (`0.10.35`) — On-device WebAssembly + WebGL hand landmark extraction.
* `vite` (`^6.2.0`, installed `6.4.6`) — Fast local dev server and ES module bundler.
* `input-switch-polyfill` (`^1.12.0`) — Lightweight progressive-enhancement fallback for native `<input type="checkbox" switch>` in browsers without native HTML switch support.

#### How the Pipeline Works Step-by-Step
1. **Model Boot:** `createHandLandmarker()` fetches the official MediaPipe WASM runtime and `hand_landmarker.task` model once and caches the instance in browser memory (trying WebGL GPU first, with automatic CPU fallback).
2. **Camera Capture:** `startWebcam()` requests a local `getUserMedia` stream into a hidden `<video>` element (video never leaves the device).
3. **Frame Loop & Inference:** `requestAnimationFrame` checks whether `video.currentTime` advanced to a fresh camera frame; only when a new frame arrives does it call `handLandmarker.detectForVideo(video, safeTimestamp)` and record inference latency (`ms`) and smoothed FPS.
4. **Mirrored Canvas Rendering:** `renderFrame()` fits the video cleanly inside a DPR-scaled `<canvas>` (`contain` scaling so raised hands are never cropped), flips the image horizontally (`scale(-1, 1)`), and projects each normalized landmark via `screenX = rect.x + (1 - x) * rect.width` and `screenY = rect.y + y * rect.height` so the skeleton stays locked to the hand at any window size.
5. **Wrist-Relative Normalization (Core AI Concept):** When enabled, `normalizeWristRelative()` subtracts Landmark `#0` `(x, y, z)` from every joint on the hand, locking Wrist to `(0.00, 0.00, 0.00)` so fingertip numbers capture *hand shape* rather than screen position (position invariance).

#### Bugs & Quirks Encountered and Fixed
* **MediaPipe Handedness Inversion Check:** Initially assumed passing an unflipped `<video>` element required swapping MediaPipe's `"Left"`/`"Right"` labels. Live webcam testing revealed that MediaPipe's `HandLandmarker` output already matched the signer's physical hand (`Left` for the physical left hand), so `getTrueHandedness()` was updated to preserve MediaPipe's direct label instead of inverting it.
* **Vite Pre-Bundler 404 on Switch Polyfill CSS:** Live browser inspection caught a `404 Not Found` for `node_modules/.vite/deps/input-switch-polyfill.css` because Vite pre-bundled the polyfill's JS without its sibling CSS file, making switches render as checkboxes. Added `vite.config.js` with `optimizeDeps: { exclude: ["input-switch-polyfill"] }` and dark-mode switch tokens in `src/styles.css` so the stylesheet resolves cleanly.
* **Signed Negative Zero (`-0.00`):** Added a tiny threshold guard (`Math.abs(value) < 0.0005 ? 0 : value`) in `formatCoord()` so wrist-relative zeros always render cleanly as `0.00`.

#### Intentionally Deferred Scope
* **Checkpoint 2 (The "Data"):** Gesture label management, 30-frame sequence clip recording, countdown progress UI, and dataset JSON export/import.
* **Checkpoint 3 (The "Brain"):** 80/20 train/validation split, in-browser TensorFlow.js (`@tensorflow/tfjs`) neural network training, live training metrics, and real-time gesture prediction confidence bars.
* **Checkpoint 4 (The "Experiment"):** MediaPipe `FaceLandmarker` lip/mouth tracking, Hands-Only vs. Hands+Lips multimodal comparison, and **Day 2 local-only Gemini benchmarking** via the official Google Gen AI SDK (`@google/genai` or `google-genai`)—plus optional **Pitch 3 Vertex AI fine-tuning** exploration if core milestones finish early.

---

### \[Checkpoint 2\] The "Data" — Custom Dataset Recorder & Clip Management

* **Date:** 2026-12-22
* **Status:** Complete, Refined & Pushed to GitHub/Vercel
* **Checkpoint Goal:** Build an in-browser dataset recorder that captures fixed-length 30-frame (~1 second) wrist-relative hand landmark sequences per gesture class, with JSON export/import and safe clip-level editing.

#### Files Created / Modified
* `src/dataset.js` *(created & updated)* — `GestureDataset` class managing gesture labels, 30-frame sequences, `extractFeatureVector()` (126 floats/frame = 21 joints × 3 axes × up to 2 hands, zero-padded when 1 hand is visible, wrist-relative normalized), JSON export/import, plus `removeLastSequence()`, `removeSequenceAt()`, and `clearClassSamples()`.
* `index.html` & `src/styles.css` *(updated)* — Added tabbed Research Control panel (`1. Eyes (Inspector)` and `2. Data (Recorder)`), gesture class manager, 3-second countdown + progress bar, **Undo Last** button, individual **Recorded Clips** pills (`Clip #1 ×`, `Clip #2 ×`, ...), and **Clear clips** action.
* `src/ui.js` & `src/main.js` *(updated)* — Wired tab switching, recording loop (`30` consecutive frames), individual clip deletion, **Undo Last**, and JSON import/export.

#### User-Testing Fix Applied
* **Deleting Bad Clips Without Deleting the Class:** During live testing, clicking `×` on a gesture class removed the entire class along with its clips. Separated clip deletion from class deletion by adding an **Undo Last** button, per-clip `Clip #N ×` delete pills, and a **Clear clips** button for the selected class—while keeping class deletion clearly labeled with a confirmation tip.

#### Core AI Concept Demonstrated
* **Temporal Sequence Data & Natural Variation:** Each clip captures 30 consecutive frames of wrist-relative hand geometry (~1 second of motion, no audio or face yet). Recording 10–20 takes of the same sign teaches the upcoming neural network to tolerate natural human variation (speed, slight hand tilt, distance from camera) rather than memorizing one frozen pose (preventing overfitting).

---

### \[Checkpoint 3\] Browser Persistence + The "Brain" (In-Browser Training & Live Inference)

* **Date:** 2026-12-22
* **Status:** Complete, Verified & Pushed to GitHub/Vercel
* **Checkpoint Goal:** Add automatic browser persistence (`localStorage`) so custom classes and clips survive page refreshes, and build the in-browser TensorFlow.js neural network trainer + real-time Sign-to-Text prediction HUD.

#### Libraries Installed
* `@tensorflow/tfjs` — In-browser neural network training and inference directly on the user's device.

#### Files Created / Modified
* `src/dataset.js` *(updated)* — Added `localStorage` auto-save & auto-load (`sign-to-text-lab:dataset:v1`), 4-decimal coordinate rounding (`round4`) to shrink storage size by ~60%, `getTrainableClasses()` / `getTotalSamples()` helpers, and graceful `QuotaExceededError` handling.
* `src/model.js` *(created)* — Implemented stratified 80% Training / 20% Validation splitting (`buildTrainValSplit`), a compact 1D-CNN sequence classifier (`Conv1D(32) → Dropout → Conv1D(64) → GlobalAveragePooling1D → Dense(32) → Softmax`) for `[30, 126]` hand motion sequences (`trainGestureModel`), and memory-safe live sliding-window inference (`predictSequence` wrapped in `tf.tidy`).
* `index.html` & `src/styles.css` *(updated)* — Added `Auto-saved locally` badge in Data tab, updated header to Checkpoint 3, added **3. Brain** tab (dataset readiness, Epochs selector, Train Model button, Epoch / Train Loss / Val Accuracy tiles, Live Sign Prediction switch, Confidence Threshold slider defaulting to `75%`, animated per-class confidence bars, and plain-English AI Concept callout), plus the floating **Live Translation HUD** on the camera viewport.
* `src/ui.js` & `src/main.js` *(updated)* — Wired TensorFlow.js training lifecycle, automatic GPU tensor disposal on re-training, rolling 30-frame live prediction buffer (inferring every 3 frames ≈ 10 predictions/sec), and idle hand timeout clearing.

#### Verification
* Production bundle built cleanly (`npm run build`, 0 errors).
* Verified `trainGestureModel()` + `predictSequence()` end-to-end in Node on synthetic 30×126 gesture sequences: 80/20 split ran cleanly, trained in 5 epochs, and classified both test gestures with high confidence.

#### Core AI Concepts Demonstrated
* **State vs. Persistence:** Separating temporary in-memory JavaScript state (RAM) from durable browser storage (`localStorage`) so user data survives refreshes without needing a cloud backend.
* **Stratified 80/20 Train/Validation Split:** Holding back 20% of clips per gesture as an unseen exam to measure true generalization instead of memorization (overfitting).
* **1D Convolutional Sequence Classifier & Softmax Thresholding:** Detecting short motion motifs across a 60-frame (~2s) window, converting scores to probabilities via Softmax, and filtering uncertain background movements with a configurable confidence threshold.
* **Sequence Resampling & Recording UX Refinement:** Reduced default pre-recording countdown from `3s` to `1s` (with a `0s / 1s / 3s` delay selector) and doubled the capture window from `30` frames (~1s) to `60` frames (~2s) so full-motion signs (like bringing a hand to the chest for "my") fit comfortably, with automatic time-resampling so any older 30-frame clips remain compatible during training.
* **Synced Navigation UX Fix (2026-12-23):** Made the top header roadmap strip (`1 Eyes · 2 Data · 3 Brain`) interactive and synced with the Research Control tabs so the top bar and side panel always highlight the exact same active step during live demos.

---

### \[Learning & Demo Write-Up\] Real-World ML Challenges Encountered & How We Solved Them

* **Date:** 2026-12-23
* **Purpose:** Documenting real observations from live testing so we can highlight authentic AI engineering problem-solving during our team & leadership demo.

#### Challenge 1: Pure Wrist-Relative Normalization Erased Arm Motion & Body Height
* **What Happened in Live Testing:** After training on `"nice"`, `"no"`, `"my"`, and `"hello"`, the model recognized **`"nice"` at 100%** live—but dropped to **~24% (`Uncertain`)** on `"my"`, `"hello"`, and `"no"`.
* **Why It Affected the Project:** `"nice"` is a **2-handed sign** (so both halves of the 126-number vector were active, making it immediately distinct). By contrast, `"my"` (hand moving to the **chest**), `"hello"` (hand raised to the **forehead** and opening out), and `"no"` (waving the **wrist**) are all **1-handed signs** that rely on *where* the hand sits vertically and *how* the wrist moves through space. Because Checkpoint 1 zeroed out `#0 Wrist` to `(0, 0, 0)` on every frame, the neural network was blind to wrist movement and forehead-vs.-chest height!
* **How We Solved It (`src/dataset.js` & `src/model.js`):**
  1. **Hybrid Shape + Motion Features:** Kept joints `#1–#20` wrist-relative (preserving clean finger shape) while repurposing the 3 previously empty `#0 Wrist` slots to store mirrored wrist coordinates. During training and live inference (`prepareSequenceFeatures`), `wrist.x` and `wrist.z` are converted into **motion deltas relative to the start of the clip** (capturing waving & chest movement while staying left/right position-invariant), and `wrist.y` is zero-centered around screen midpoint (`wrist.y - 0.5`) so the AI can distinguish forehead height (`"hello"`) from chest height (`"my"`).
  2. **Temporal-Order 1D-CNN:** Replaced `GlobalAveragePooling1D` (which averaged all 60 frames and lost sequence order) with two `MaxPooling1D` layers (`60 → 20 → 5` ordered time buckets) + `Flatten`, enabling the model to tell apart *beginning → middle → end* transitions (such as fingers starting bent and opening up for `"hello"`).

#### Challenge 2: Recording Window & Countdown Friction
* **What Happened:** The initial 3-second countdown felt slow across repeated takes, while 30 frames (~1 second) cut off full-arm gestures like bringing a hand to the chest for `"my"`.
* **How We Solved It:** Changed the default delay to `1s` (with a `0s / 1s / 3s` picker), doubled the capture window to `60` frames (~2 seconds), and added automatic sequence resampling (`normalizeSequenceLength`) so legacy 30-frame clips never crash training.

#### Challenge 3: Safe Data Curation & Browser Persistence
* **What Happened:** Refreshing the page wiped custom classes stored only in RAM, and deleting an inaccurate take initially required deleting the entire gesture class.
* **How We Solved It:** Added automatic `localStorage` persistence with 4-decimal rounding (~60% smaller storage footprint), plus **Undo Last**, individual `Clip #N ×` deletion, and **Clear clips** so noisy takes can be removed and re-trained without losing the class label.

#### Demo Enhancement: Live Translated Sentence Strip & IndexedDB Auto-Saved Brain (2026-12-23)
* **Translated Sentence Strip (`index.html`, `src/styles.css`, `src/ui.js`, `src/main.js`):** Added a dedicated sentence bar directly under the camera viewport that strings recognized signs into a readable phrase as someone signs, with a **2-frame stability check** (blocks 1-frame flickers) and **2.5s duplicate cooldown** (prevents spamming repeated words while holding a sign), plus **Speak** (Web Speech API text-to-speech so hearing listeners can *hear* the translated sentence), **Undo**, and **Clear** buttons.
* **Auto-Saved Brain in IndexedDB (`src/model.js`, `src/main.js`):** Automatically saves the trained TensorFlow.js neural network (`~130 KB` / `~0.13 MB` on disk, overwriting one single slot) to `indexeddb://sign-to-text-lab-brain-v1` and reloads it instantly on startup so live demos work immediately without waiting to re-train, with a **Reset Brain** button if needed.
* **UX Polish From Live Testing (2026-12-23):**
  1. **Tab-Scoped Inference & Sentence Strip:** Hid the Translated Sentence Strip and `LIVE TRANSLATION` HUD on `1. Eyes` and `2. Data` and paused live inference outside `3. Brain` so recording new clips never triggers distracting ghost predictions.
  2. **Stricter Anti-Flicker Sentence Filter:** Raised stability requirement from 2 to **4 consecutive confident predictions (~0.65s)** and enforced a **1.2s pause between any two words** (2.8s for repeats) so hand transitions no longer insert accidental flicker words.
  3. **Decluttered Brain Tab & Pending-Training Rows:** Removed the overcrowded all-class chip wall in `3. Brain` to restore clean whitespace. Now only gestures with **≥ 2 recorded clips** appear directly in the Confidence Bars list—trained gestures animate live (`0%–100%`), while newly recorded gestures not yet trained into the saved Brain (`my`, `Name`) show a clean `Needs training` badge with a prompt to click **Train Model** so the Brain never looks mysteriously stuck on older words.
  4. **Sentence Cooldown Bug Fix (`=== 4` → `>= 4`):** Fixed a subtle bug in `handleSentenceAppend()` where a sign held at 100% (like `Name`) was permanently skipped if its 4th consecutive frame arrived during the 1.2s cooldown from a preceding word (like `Nice`). Switching to `>= 4` and resetting the streak after appending ensures held signs always register as soon as the cooldown clears.
  5. **60-FPS Wall-Clock Stability & Confidence Margin (`700ms` + `25%` lead):** Discovered that on a 60 FPS webcam, counting 4 predictions only lasted ~200ms—so briefly lifting two hands to form `Name` triggered a 200ms false `Nice` right before `Name` locked in. Replaced frame counting with true wall-clock holding (`700ms` continuous) plus a **≥ 25% confidence margin** over the runner-up guess so transition flickers between similar 2-handed signs are completely filtered out.
  6. **Live 0.1s Recording Countdown HUD (`index.html`, `src/styles.css`, `src/main.js`):** Replaced the static `"Starting in 1s…"` text with a smooth `requestAnimationFrame` 0.1-second live countdown (`1.0s → 0.9s → … → 0.1s`) paired with a draining amber progress bar and a floating top-center viewport HUD (`Get Ready` → `● Recording 0/60` → `Saved ✓`) so signers can keep their eyes on the webcam while getting hands into position.

---

### \[Checkpoint 4\] The "Experiment" — Multimodal Fusion (Hands + Lips) & Cloud Vision Benchmark

* **Date:** 2026-12-23
* **What We Built:**
  * **Part A — Multimodal Lip Tracking (`src/faceTracker.js`, `src/renderer.js`, `src/dataset.js`, `src/model.js`):**
    * Added lazy-loaded MediaPipe `FaceLandmarker` (`VIDEO` mode, GPU → CPU fallback) with a synced **Track Lip Movement** toggle in both `1. Eyes` and `4. Experiment`.
    * Extracted **20 key outer + inner lip landmarks** (60 mouth-centered floats) instead of all 478 face points to give the neural network clean lip-shape/opening cues without cheek/forehead noise, rendered live as a crisp magenta lip contour on the mirrored canvas.
    * Upgraded `extractFeatureVector()` to produce **186-float** multimodal frames (`126` hands + `60` lips) while staying 100% backwards-compatible with existing 126-float clips in `localStorage`.
    * Added **`compareHandsVsMultimodal()`** in `src/model.js`, which trains **Model A (Hands Only, 126 pts)** and **Model B (Hands + Lips, 186 pts)** on the **exact same stratified 80/20 split** so validation accuracy and latency comparisons are completely fair, plus a one-click **Use Model B Live** button.
  * **Part B — Local Brain vs. Cloud Vision AI (`src/benchmark.js`, `index.html`, `src/styles.css`, `src/ui.js`, `src/main.js`):**
    * Installed the official Google Gen AI SDK (`@google/genai`) and unlocked the **`4. Experiment`** tab in both the top roadmap strip and Research Control panel.
    * Built a live **Head-to-Head Race**: pick the ground-truth sign, perform it once (with the 1.0s live HUD countdown), and the app captures 60 skeleton frames for our **Local Brain** AND 3 chronological JPEG keyframes (Start, Mid, End) for **Gemini (`gemini-2.5-flash`)**, logging Accuracy %, exact Latency (ms), and Speedup Factor (`~N× faster locally`) into a live table with **Export CSV** for demo slides.
    * Kept API keys strictly client-side (local `.env.local` via `VITE_GEMINI_API_KEY` or password-masked `sessionStorage` input—never committed to GitHub).
* **Core AI Concepts Demonstrated:**
  * **Multimodal Fusion:** Combining two complementary signals (Hands + Lips) into one joint feature vector (`186` floats) so mouthing a word disambiguates signs with nearly identical hand shapes.
  * **Controlled A/B Evaluation:** Evaluating two feature sets on the *exact same* train/validation split removes random-split luck from the accuracy comparison.
  * **Edge vs. Cloud Latency Tradeoff:** Comparing local 3D-skeleton inference (~5–20 ms, zero network, 100% private) against cloud multimodal vision APIs (~800–2,000+ ms over HTTP) on the exact same live gesture.

#### Challenge 4: Two-Handed Sign Confusion (`Stop` / `Nice` / `Name`) — Fixed-Slot Handedness Bug!
* **What Happened in Live Testing:** Signs like `"Stop"`, `"Nice"`, and `"Name"` started getting mixed up with each other.
* **Root Cause Discovered (`src/dataset.js`):** MediaPipe does **not** guarantee consistent array order for detected hands (`hands[0]` vs. `hands[1]` can randomly flip between Right and Left mid-clip!). Writing `hands[0]` to indices `0..62` and `hands[1]` to `63..125` meant Left and Right hands swapped slots unpredictably, scrambling the neural network's inputs.
* **How We Fixed It (`src/dataset.js`, `src/model.js`, `index.html`, `src/ui.js`):**
  1. **Fixed Handedness Slots:** Pinned **Right Hand ALWAYS to indices `0..62`** and **Left Hand ALWAYS to indices `63..125`** so two-handed signs never scramble mid-clip.
  2. **Training-Only Data Augmentation:** Added gentle time-shifts (±3 frames) and tiny coordinate jitter (±0.012) to training clips (leaving Validation 100% untouched) so small 5-clip datasets generalize cleanly across slightly different timing and hand angles.
  3. **In-Place Lip Toggle in `2. Data`:** Added the synced **Include Lip Movement** switch directly inside the `2. Data` Record Sample card plus `+Lips` labels on recorded clip pills so users can immediately see and control lip recording while capturing clips.







