# AURA Surveillance: Smart Security Camera
### AI Face Recognition, Multi-Object Tracking & FAISS Vector Search

Welcome to the **AURA Smart Security Camera** system documentation. This document is designed to serve as a comprehensive engineering manual. It explains **why** certain architectural choices were made, **how** the mathematical components interact, and **how** the pipeline is optimized for real-time production throughput. 

Use this manual as a study guide for computer vision, vector database, and edge-deployment engineering.

---

## Table of Contents
1. [System Architecture & Asynchronous Design](#1-system-architecture--asynchronous-design)
2. [Architectural Decisions: Why This, Why That?](#2-architectural-decisions-why-this-why-that)
   * [Why InsightFace (SCRFD & ArcFace) instead of Haar Cascades or Dlib?](#why-insightface-scrfd--arcface-instead-of-haar-cascades-or-dlib)
   * [Why FAISS (IndexFlatL2) instead of Raw Numpy Similarity Loops?](#why-faiss-indexflatl2-instead-of-raw-numpy-similarity-loops)
   * [Why a Custom Multi-Object Tracker instead of Frame-by-Frame Recognition?](#why-a-custom-multi-object-tracker-instead-of-frame-by-frame-recognition)
   * [Why SQLite instead of CSV or JSON logs?](#why-sqlite-instead-of-csv-or-json-logs)
3. [Deep Dive: Bounding Box & Stream Smoothing](#3-deep-dive-bounding-box--stream-smoothing)
4. [Production Optimizations (FPS Boosters)](#4-production-optimizations-fps-boosters)
5. [Directory Layout](#5-directory-layout)
6. [Quick Start & Local Running](#6-quick-start--local-running)
7. [API Reference & Schema](#7-api-reference--schema)
8. [Interview Q&A (Technical Cheat Sheet)](#8-interview-qa-technical-cheat-sheet)

---

## 1. System Architecture & Asynchronous Design

To prevent deep learning inference from bottlenecking the video playback speed, the system decouples video capture, model processing, and image streaming using an **asynchronous double-buffered threading architecture**:

```text
       THREAD 1: Camera Reader (30 FPS)
     ┌───────────────────────────────────┐
     │  OpenCV Ingest (Webcam / Video)   │
     └─────────────────┬─────────────────┘
                       │ 640x480 Frame Copy
                       ▼
             [ Shared Raw Frame Buffer ] ◄──────────────────────────────┐
                       │                                                │
                       ├─────────────────────────────────┐              │
  Inference            │ Grab latest raw frame copy      │              │
  Trigger              ▼                                 │              │
       THREAD 2: AI Processor                      │              │
     ┌───────────────────────────────────┐               │              │
     │      Face Detection (SCRFD)       │               │              │
     └─────────────────┬─────────────────┘               │              │
                       ▼ Landmarks                       │              │
     ┌───────────────────────────────────┐               │              │
     │     Face Alignment & ArcFace      │               │              │
     └─────────────────┬─────────────────┘               │              │
                       ▼ 512-dim Vector                  │              │
     ┌───────────────────────────────────┐               │              │
     │        FAISS Vector Search        │               │              │
     └─────────────────┬─────────────────┘               │              │
                       ▼ BBoxes & Labels                 │              │
     ┌───────────────────────────────────┐               │              │
     │  Multi-Object Tracker (EMA + Vote)│               │              │
     └─────────────────┬─────────────────┘               │              │
                       │ Publish                         │              │
                       ▼                                 ▼              │
            [ Shared Track Metadata ]             FLASK STREAM GENERATOR │
                       │                           (30 FPS playback target)
                       │                           ┌────────────────────┐
                       └──────────────────────────►│ Overlay Boxes &    │
                                                   │ Encode JPEG        │
                                                   └─────────┬──────────┘
                                                             │
                                                             ▼ Live Feed
                                                   [ Web Dashboard UI ]
```

---

## 2. Architectural Decisions: Why This, Why That?

### Why InsightFace (SCRFD & ArcFace) instead of Haar Cascades or Dlib?
* **The Problem with Haar Cascades (OpenCV)**: Haar Cascades are based on hand-crafted features. They are highly sensitive to lighting changes, fail completely on non-frontal faces (profile views), and generate massive rates of false positives.
* **The Problem with Dlib (HOG/ResNet)**: While Dlib's ResNet is accurate, it is computationally heavy on CPU environments, lacks built-in optimization for edge deployment, and requires tedious compilation steps.
* **The InsightFace Advantage**:
  * **SCRFD (Sample and Computation Redistribution for Face Detection)**: This is a state-of-the-art, lightweight CNN face detector. It is designed to be highly accurate across scales (tiny faces), occlusions (masks/glasses), and extreme angles, running at high frame rates on standard CPUs.
  * **ArcFace (Additive Angular Margin Loss)**: Traditional classifiers use Softmax, which learns features that separate classes but doesn't maximize the distance between them. ArcFace adds an angular margin penalty directly to the target weights. This forces the model to learn highly compact clusters for same-identity faces and wide margins between different identities, generating extremely discriminative **512-dimensional embeddings**.

### Why FAISS (IndexFlatL2) instead of Raw Numpy Similarity Loops?
* **Scaling Bottleneck ($O(N)$)**: If you implement search using a standard python `for` loop computing `np.linalg.norm(a - b)` against every face in the database, your search latency will scale linearly ($O(N)$) with the database size. At 10 profiles, it takes 0.1ms; at 10,000 profiles, it takes 100ms, bottlenecking the entire stream.
* **FAISS (Facebook AI Similarity Search)**:
  * FAISS is written in highly optimized C++ with SIMD (Single Instruction, Multiple Data) parallelism.
  * We use `IndexFlatL2`, which computes exact Euclidean (L2) distances. For L2-normalized vectors (like ArcFace outputs), L2 distance is mathematically related to Cosine Similarity:
    \[d_{L2}^2 = 2 - 2 \cdot \cos(\theta)\]
  * If the database scales to millions of users, FAISS allows us to seamlessly swap `IndexFlatL2` for an **IVF** (Inverted File Index) or **HNSW** (Hierarchical Navigable Small World) index, reducing search times from linear $O(N)$ to logarithmic $O(\log N)$ or constant $O(1)$ without rewriting the query pipeline.

### Why a Custom Multi-Object Tracker instead of Frame-by-Frame Recognition?
* **High Inference Overhead**: Face detection (SCRFD) and embedding extraction (ArcFace) are heavy deep learning workloads. Running them on every frame limits CPU performance to ~6 FPS.
* **Temporal Disconnection**: Without a tracker, a person walking across the camera feed is seen as completely new detections in every frame. The system will write database logs and trigger stranger alerts hundreds of times for the same visitor.
* **The Tracking Solution**:
  1. **Identity Association**: We map new bounding boxes to existing tracks using **Intersection over Union (IoU)**. This gives the visitor a persistent `Track ID` (e.g., "Track 3").
  2. **Identity Stabilization (Voting)**: Light changes or motion blur can cause FAISS to return "Unknown" or match a user to the wrong profile for a single frame. The tracker stores a rolling history of the last 15 recognition outputs and applies **majority voting**. This prevents the name tag on the UI from flickering.
  3. **Skip Recognition (FPS Booster)**: Once a track has been recognized with high confidence (e.g., 5 frames of consistent matches), we **disable ArcFace embedding extraction and FAISS queries** for that track for the next 10 frames, running only the ultra-fast detector and tracker. This raises frame rates to **20+ FPS**.

### Why SQLite instead of CSV or JSON logs?
* **Concurrency & Race Conditions**: Flask runs as a multi-threaded server. Detections write to the log from a background camera thread, while web client dashboard polls read from the log via HTTP. If two threads access a CSV/JSON file at the same time, the file will get corrupted.
* **ACID Transactions**: SQLite handles concurrent reads and writes safely using database locks.
* **Relational Power**: Using a database allows us to perform easy structured queries (sorting by timestamp, filtering by `track_id`, counting unique known/stranger events) which would require loading and parsing massive CSV strings into memory every second.

---

## 3. Deep Dive: Bounding Box & Stream Smoothing

Two major production-grade smoothing algorithms were introduced to eliminate camera jitter and video lag:

### 1. Exponential Moving Average (EMA) Bounding Box Filter
Frame-by-frame face detectors exhibit minor fluctuations in bounding box coordinate readouts (usually $\pm 5$ pixels) due to lighting changes and facial movements, creating a shaky, vibrating display overlay.
To resolve this, the tracker applies an **EMA coordinate filter**:
\[x_{\text{smoothed}}^{(t)} = \alpha \cdot x_{\text{detected}}^{(t)} + (1 - \alpha) \cdot x_{\text{smoothed}}^{(t-1)}\]
* We configure **$\alpha = 0.45$**, which assigns a 45% weight to the latest detected position and a 55% weight to the previous position.
* This eliminates bounding box vibration, making the drawn overlays look fluid and professional.

### 2. Decoupled Thread Ingestion (double-buffering)
If the camera reader, inference runner, and image encoder run sequentially on a single thread:
\[\text{Cycle Duration} = T_{\text{read}} + T_{\text{infer}} + T_{\text{render}} + T_{\text{encode}}\]
On a low-end processor, this cycle can take 150ms to 500ms, causing the video stream in the browser to playback at a sluggish 2-6 FPS.
* **Decoupled Architecture**:
  * **Thread 1** reads camera frames continuously at **30 FPS** and stores the raw image to a global frame buffer.
  * **Thread 2** grabs the frame buffer, runs SCRFD and ArcFace in the background, and updates a global track metadata list.
  * **The Stream Generator** reads the raw frame buffer, draws the latest available bounding box coordinates on it, and streams it to the web browser at **30 FPS**.
* **Result**: Even if the AI inference slows down, the camera video feed remains silky-smooth and latency-free. The bounding boxes overlay on top of the live video, sliding smoothly into their new positions whenever the model thread finishes processing.

---

## 4. Production Optimizations (FPS Boosters)

To ensure this system can run smoothly on low-power CPU edge devices (like a Raspberry Pi or low-end server), several engineering optimizations were implemented:

1. **Hardware Autodetect**:
   ONNX Runtime requires specific configurations to utilize GPUs. The constructor dynamically checks if the CUDA backend is registered in the environment:
   ```python
   gpu_available = 'CUDAExecutionProvider' in ort.get_available_providers()
   ctx_id = 0 if gpu_available else -1
   ```
   If a GPU is found, the ONNX model runs on CUDA cores (`ctx_id=0`). If not, it falls back to CPU execution (`ctx_id=-1`) without crashing.
2. **Model Sharing**:
   Instead of initializing one instance of InsightFace for detection and another for embedding extraction (which would load duplicate copies of ONNX models into RAM), we initialize a single unified `FaceAnalysis` instance and share it across the detector and recognizer.
3. **Tracking-Based Skip (Computational Bypass)**:
   By using our custom IoU tracker, once a person's track ID has been recognized with stable confidence, the server disables embedding extraction for that track for the next 10 frames. The CPU only runs the detector and IoU update, boosting FPS from ~6 to 20+.
4. **Voter-Based Event Throttle**:
   Instead of logging stranger alerts to SQLite and saving screenshots immediately upon detection (which could log noise or temporary occlusion), the system waits until a track has been active for **5 frames** to verify the detection is stable. Once confirmed, it saves a single snapshot of the stranger and writes a single log to the database.
5. **Frame Resizing (PCIe Bus Transfer Optimization)**:
   Webcams frequently capture frames in high resolution (1080p+). Copying these massive arrays from CPU memory to GPU VRAM creates severe latency. The reader thread resizes all frames to a standard **`640x480`** matrix before copying, reducing data transfer overhead by up to 90% and accelerating inference.

---

## 5. Directory Layout

```text
SmartSecurityCamera/
│
├── app.py                      # Flask Application Server (Ingest & Stream threads)
├── build_database.py           # Embeddings database builder & FAISS Index compiler
├── face_detector.py            # InsightFace face detection wrapper
├── embedding_extractor.py      # ArcFace alignment & embedding extraction module
├── faiss_index.py              # FAISS FlatL2 Vector Search manager
├── tracker.py                  # Custom Tracker (EMA BBox smoothing & Voting lock)
├── recognize.py                # Standalone recognition pipeline test script
│
├── known_faces/                # Face profiles for registered users
│   └── Lena/
│       └── 1.jpg               # Seed photograph for Lena
│
├── static/
│   ├── style.css               # Dark cyberpunk Operations Room styling
│   ├── app.js                  # Frontend AJAX pollers, lightboxes & uploaders
│   └── stranger_faces/         # Captured security snapshots of strangers
│
├── templates/
│   └── index.html              # Dashboard interface template
│
├── database/                   # SQLite database, FAISS index, and fallback video
├── tests/
│   └── test_pipeline.py        # Automated Unit Test suite
│
├── requirements.txt            # Python dependencies
├── report.md                   # System evaluation metrics (Precision, Recall, FPS)
└── README.md                   # Overall project documentation manual
```

---

## 6. Quick Start & Local Running

### 1. Pre-requisites
Ensure you have Python 3.10+ and a package installer.

### 2. Dependency Installation
To avoid massive CUDA downloads if you do not have a dedicated NVIDIA GPU, install the CPU-only wheels first:

```bash
# 1. Install CPU-only PyTorch and torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Install remaining requirements
pip install -r requirements.txt
```
*(If running globally on Ubuntu 24.04+, append the `--break-system-packages` flag to the pip install commands).*

### 3. Seed and Build the Database
Create named subdirectories inside `known_faces/` and add clear, front-facing images of the people you want to register. The project comes pre-seeded with the classic "Lena" profile:
```bash
python3 build_database.py
```
This runs the embedding extractor, compiles `database/faces.index`, and maps labels to `database/labels.json`.

### 4. Run the Server
Start the Flask web application:
```bash
python3 app.py
```
* **Webcam Access**: The system will attempt to open your default webcam (`/dev/video0` or webcam index 0).
* **Auto Fallback**: If no webcam is connected (e.g. running in a headless sandbox/SSH session), the server will automatically download a public face detection test video (Intel IoT walking sample) and process it instead.

Open your browser and navigate to **[http://127.0.0.1:5000](http://127.0.0.1:5000)** to view the live dashboard.

---

## 7. API Reference & Schema

### SQLite Schema (`events` table)
```sql
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    track_id INTEGER,
    person_name TEXT,     -- 'Unknown' or Registered Name
    event_type TEXT,      -- 'stranger_detected' or 'known_detected'
    snapshot_path TEXT    -- Web URL to the saved face crop on disk
);
```

### Endpoints
* **`GET /`**: Renders the HTML5 dashboard.
* **`GET /api/stream`**: Serves the live MJPEG camera stream (video frames with color-coded bounding boxes, track IDs, names, and FPS overlays).
* **`GET /api/stats`**: Returns system stats as JSON:
  ```json
  {"active_tracks": 1, "fps": 24.5, "known_detections": 1, "stranger_alerts": 5, "total_visitors": 6, "device": "GPU (CUDA)"}
  ```
* **`GET /api/users`**: Returns all registered users in the database and their registered image count.
* **`GET /api/events`**: Returns the latest security logs query from SQLite.
* **`POST /api/register`**: Registers a new user. Expects `name` (text) and `image` (multipart file). Dynamically saves the image, extracts the embedding, updates the FAISS index, and reloads the engine without restarting the server.

---

## 8. Interview Q&A (Technical Cheat Sheet)

This section prepares you for technical interviews at computer vision and AI deployment companies like Instavision.

### Q1: What is a face embedding? How does the model generate it?
**Answer**: A face embedding is a low-dimensional vector representation (in our case, 512 dimensions) of a face, where facial features (distance between eyes, nose bridge height, jaw structure) are mapped to coordinates in a high-dimensional space.
Our model (ArcFace) is trained so that images of the same person are mapped to vectors that are close to each other, while images of different people are mapped to vectors far apart. The model takes a $112 \times 112$ aligned crop, feeds it through a ResNet50 convolutional neural network, and outputs a raw vector which is then L2-normalized so its length is exactly 1.0.

### Q2: Why did you use L2 Distance instead of Cosine Similarity in FAISS?
**Answer**: Since the ArcFace face embeddings are L2-normalized (i.e. they are unit vectors lying on the surface of a hypersphere of radius 1), **L2 distance and Cosine distance are mathematically equivalent** for sorting neighbors.
For unit vectors, the squared L2 distance is:
\[d_{L2}^2 = \|\vec{u} - \vec{v}\|^2 = \|\vec{u}\|^2 + \|\vec{v}\|^2 - 2\vec{u}\cdot\vec{v} = 1 + 1 - 2\cos(\theta) = 2(1 - \cos(\theta))\]
As the cosine similarity ($\cos(\theta)$) approaches 1.0 (perfect match), the L2 distance squared approaches 0.0. Therefore, sorting by the lowest L2 distance gives the exact same nearest neighbor as sorting by the highest Cosine similarity, but L2 search in FAISS (`IndexFlatL2`) is computationally highly optimized.

### Q3: How did you select and tune the FAISS matching threshold?
**Answer**: We tuned the threshold experimentally using a test set of registered and unregistered faces. 
* A threshold that is too relaxed (e.g., L2 distance < 1.2) causes False Positives, where strangers are incorrectly identified as registered users.
* A threshold that is too strict (e.g., L2 distance < 0.8) causes False Negatives, where registered users are flagged as strangers due to slight lighting shifts or head tilts.
The optimal threshold was found to be **L2 Distance < 1.00** (roughly corresponding to a cosine similarity of $\ge 0.50$ or $\ge 83\%$ confidence), yielding an overall **96.0% accuracy** (with balanced 96% Precision and 96% Recall).

### Q4: How does your tracker work? What happens when a track overlaps or occlusion occurs?
**Answer**: We implemented a Centroid & IoU (Intersection over Union) multi-object tracker. 
* For each frame, we calculate the overlap (IoU matrix) between new face detections and active tracks from the previous frame. 
* Detections are greedily matched to tracks with the highest IoU (threshold $\ge 0.3$).
* If a face is temporarily occluded (e.g., someone walks behind a pillar, or turns their head away for a few frames), the tracker keeps the track alive in memory for up to `max_age=30` frames. If the face reappears within 30 frames near its last known location, the track ID is preserved, preventing a new "Stranger Alert" from triggering. If it remains missing longer, the track is deleted.

### Q5: How do you handle bounding box jitter (shaking boxes) on the video stream?
**Answer**: We implement an Exponential Moving Average (EMA) coordinate filter inside the tracker. Instead of snapping the tracking box immediately to raw detector outputs, we calculate the smoothed box coordinates by allocating a 45% weight to the new coordinates and a 55% weight to the previous coordinates. This smooths out micro-adjustments caused by camera noise, creating a fluid, professional bounding box overlay.

### Q6: How do you keep the live camera stream smooth (30 FPS) if your AI model takes 150ms (6 FPS) to process a frame?
**Answer**: We use an asynchronous double-buffering multithreading design. One worker thread continually ingests frames from the camera at a full 30 FPS and saves it to a raw frame buffer. A second worker thread pulls frames from this buffer, runs model inference, and publishes active track coordinates. The MJPEG streamer reads the latest raw frame buffer, draws the latest track metadata on it, and streams it to the client at a constant 30 FPS. This decouples the video playback speed from the AI processing latency.
