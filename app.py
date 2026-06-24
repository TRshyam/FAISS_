import os
import sys
import time
import json
import sqlite3
import threading
import urllib.request
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify, send_from_directory

# Set custom model directory inside the project to keep everything contained
os.environ['INSIGHTFACE_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.insightface')

from build_database import build_database
from recognize import FaceRecognizer

app = Flask(__name__)

# Config
DATABASE_PATH = os.path.join('database', 'security.db')
STRANGER_FACES_DIR = os.path.join('static', 'stranger_faces')
KNOWN_FACES_DIR = 'known_faces'
FALLBACK_VIDEO_URL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/face-demographics-walking-and-pause.mp4"
FALLBACK_VIDEO_PATH = os.path.join('database', 'fallback_video.mp4')

# Global variables for real-time tracking
recognizer = None
raw_frame = None       # Silk-smooth raw camera frame buffer
latest_tracks = []     # Thread-safe metadata for active tracked targets
processing_fps = 0.0
stats = {
    'total_visitors': 0,
    'known_detections': 0,
    'stranger_alerts': 0,
    'active_tracks': 0
}
logged_tracks = set()  # Keeps track of already logged tracks
lock = threading.Lock()

# ----------------- Database & Folder Init -----------------
def init_db():
    os.makedirs('database', exist_ok=True)
    os.makedirs(STRANGER_FACES_DIR, exist_ok=True)
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            track_id INTEGER,
            person_name TEXT,
            event_type TEXT,
            snapshot_path TEXT
        )
    ''')
    conn.commit()
    conn.close()
    print("[INFO] SQLite database initialized successfully.")

def log_event_to_db(track_id, person_name, event_type, snapshot_path):
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO events (track_id, person_name, event_type, snapshot_path)
            VALUES (?, ?, ?, ?)
        ''', (track_id, person_name, event_type, snapshot_path))
        conn.commit()
        conn.close()
        print(f"[EVENT] Logged: Track {track_id} | {person_name} | {event_type}")
    except Exception as e:
        print(f"[ERROR] Failed to log event to database: {e}")

# ----------------- Fallback Video Downloader -----------------
def download_fallback_video():
    if not os.path.exists(FALLBACK_VIDEO_PATH):
        print(f"[INFO] Downloading sample video for fallback feed from: {FALLBACK_VIDEO_URL}")
        try:
            urllib.request.urlretrieve(FALLBACK_VIDEO_URL, FALLBACK_VIDEO_PATH)
            print("[SUCCESS] Fallback video downloaded successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to download sample video: {e}")

# ----------------- Background Video Reader Worker -----------------
def camera_reader_worker():
    global raw_frame
    
    # Try opening webcam (0)
    cap = cv2.VideoCapture(0)
    using_fallback = False
    
    if not cap.isOpened():
        print("[WARNING] Physical webcam (index 0) not detected for frame capture.")
        download_fallback_video()
        if os.path.exists(FALLBACK_VIDEO_PATH):
            cap = cv2.VideoCapture(FALLBACK_VIDEO_PATH)
            using_fallback = True
            print("[INFO] Frame reader streaming from fallback test video.")
        else:
            print("[ERROR] Fallback video unavailable. Using synthetic test stream.")
            cap = None
            
    while True:
        frame = None
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if using_fallback:
                    # Loop fallback video if we reach the end
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    time.sleep(0.1)
                    continue
        else:
            # Generate synthetic security stream if no camera/video is available
            frame = np.zeros((480, 640, 3), dtype=np.uint8) + 15
            # Draw grid lines to look like a surveillance feed
            cv2.line(frame, (0, 240), (640, 240), (40, 40, 40), 1)
            cv2.line(frame, (320, 0), (320, 480), (40, 40, 40), 1)
            cv2.putText(frame, "SURVEILLANCE FEED [MOCK MODE]", (30, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, time.strftime("%Y-%m-%d %H:%M:%S"), (430, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw a simulated person walking around
            t = time.time()
            x = int(320 + 150 * np.sin(t * 0.5))
            y = int(240 + 80 * np.cos(t * 0.7))
            cv2.circle(frame, (x, y), 40, (100, 100, 100), -1)  # simulated head
            cv2.circle(frame, (x, y - 5), 10, (200, 200, 200), -1)  # simulated face
            time.sleep(0.033) # 30 FPS simulation
            
        if frame is not None:
            # Resize frame to standard size to accelerate host-to-device memory copies
            frame = cv2.resize(frame, (640, 480))
            with lock:
                raw_frame = frame.copy()
        else:
            time.sleep(0.01)

# ----------------- Background Video Processor (Inference) -----------------
def video_processing_worker():
    global raw_frame, latest_tracks, processing_fps, stats, recognizer
    
    frame_count = 0
    start_time = time.time()
    
    # We maintain unique tracks seen for stats tracking
    unique_visitors = set()
    unique_knowns = set()
    
    while True:
        frame = None
        with lock:
            if raw_frame is not None:
                frame = raw_frame.copy()
                
        if frame is None:
            time.sleep(0.01)
            continue
            
        frame_count += 1
        
        # Run deep-learning recognition pipeline on the resized copy
        active_tracks = []
        if recognizer is not None:
            try:
                active_tracks = recognizer.process_frame(frame)
            except Exception as e:
                print(f"[ERROR] Recognition error: {e}")
                
        # Handle tracking, alerts, and database logs metadata
        tracks_metadata = []
        for track in active_tracks:
            tracks_metadata.append({
                'track_id': track.track_id,
                'bbox': list(track.bbox),
                'label': track.label,
                'stable_identity': track.stable_identity,
                'velocity': getattr(track, 'velocity', [0.0, 0.0, 0.0, 0.0]),
                'last_seen': getattr(track, 'last_seen', time.time())
            })
            
            unique_visitors.add(track.track_id)
            label = track.label
            x1, y1, x2, y2 = track.bbox
            
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            is_known = (label != "Unknown")
            if is_known:
                unique_knowns.add(label)
                
            # SQLite Logging + Snapshot saving (triggered once per track when stable)
            if track.track_id not in logged_tracks and len(track.label_votes) >= 5:
                # Crop face snapshot from raw frame copy
                crop = frame[y1:y2, x1:x2]
                snapshot_name = f"{'known' if is_known else 'stranger'}_{track.track_id}_{int(time.time())}.jpg"
                snapshot_path = os.path.join(STRANGER_FACES_DIR, snapshot_name)
                
                # Save snapshot file
                if crop.size > 0:
                    cv2.imwrite(snapshot_path, crop)
                    web_snapshot_path = f"/static/stranger_faces/{snapshot_name}"
                    # If we just captured a stranger, let's trigger a console log
                    if not is_known:
                        print(f"[ALERT] Captured stranger face crop for Track #{track.track_id} -> {snapshot_path}")
                else:
                    web_snapshot_path = ""
                    
                event_type = 'known_detected' if is_known else 'stranger_detected'
                log_event_to_db(track.track_id, label, event_type, web_snapshot_path)
                logged_tracks.add(track.track_id)
                
                # Update statistics counter
                with lock:
                    if is_known:
                        stats['known_detections'] = len(unique_knowns)
                    else:
                        stats['stranger_alerts'] += 1
            
        # Clean up cache
        if len(logged_tracks) > 500:
            logged_tracks.clear()
            
        # Publish track metadata to rendering engine
        with lock:
            latest_tracks = tracks_metadata
            
        # Calculate FPS
        elapsed = time.time() - start_time
        if elapsed >= 1.0:
            processing_fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()
            
        # Shared stats update
        with lock:
            stats['total_visitors'] = len(unique_visitors)
            stats['active_tracks'] = len(tracks_metadata)
            
        # Small sleep to prevent CPU thread thrashing
        time.sleep(0.005)

# ----------------- Flask Web Routes -----------------
@app.route('/')
def index():
    return render_template('index.html')

def gen_mjpeg_stream():
    global raw_frame, latest_tracks, processing_fps, stats
    while True:
        frame_to_stream = None
        current_tracks = []
        current_fps = 0.0
        
        with lock:
            if raw_frame is not None:
                frame_to_stream = raw_frame.copy()
                current_tracks = list(latest_tracks)
                current_fps = processing_fps
                
        if frame_to_stream is None:
            # Generate placeholder frame if camera is loading
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(img, "Initializing Camera Feed...", (120, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 242, 254), 2)
            ret, jpeg = cv2.imencode('.jpg', img)
            frame_bytes = jpeg.tobytes()
        else:
            # Render bounding boxes dynamically on the smooth raw frame
            for track in current_tracks:
                box_last = track['bbox']
                velocity = track.get('velocity', [0.0, 0.0, 0.0, 0.0])
                track_last_seen = track.get('last_seen', time.time())
                label = track['label']
                track_id = track['track_id']
                
                # Extrapolate positions based on elapsed time since the last model inference update
                dt = time.time() - track_last_seen
                dt = min(dt, 0.4)  # Cap extrapolation at 400ms to prevent runaway boxes
                
                x1 = int(box_last[0] + velocity[0] * dt)
                y1 = int(box_last[1] + velocity[1] * dt)
                x2 = int(box_last[2] + velocity[2] * dt)
                y2 = int(box_last[3] + velocity[3] * dt)
                
                h, w = frame_to_stream.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                is_known = (label != "Unknown")
                color = (50, 220, 100) if is_known else (50, 50, 250) # Emerald vs Crimson
                
                cv2.rectangle(frame_to_stream, (x1, y1), (x2, y2), color, 2)
                
                label_text = f"ID {track_id}: {label}"
                cv2.rectangle(frame_to_stream, (x1, y1 - 25), (x1 + len(label_text)*10, y1), color, -1)
                cv2.putText(frame_to_stream, label_text, (x1 + 5, y1 - 7), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
            # Write overlays (FPS & Stats HUD)
            hud_color = (0, 242, 254) # Cyan glow
            cv2.putText(frame_to_stream, f"Inference FPS: {current_fps:.1f}", (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
            cv2.putText(frame_to_stream, f"Tracks: {len(current_tracks)}", (15, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
            
            ret, jpeg = cv2.imencode('.jpg', frame_to_stream)
            frame_bytes = jpeg.tobytes()
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.033) # 30 FPS playback target

@app.route('/api/stream')
def video_stream():
    return Response(gen_mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/events')
def get_events():
    limit = request.args.get('limit', 50, type=int)
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM events ORDER BY timestamp DESC LIMIT ?', (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        events_list = [dict(row) for row in rows]
        return jsonify(events_list)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def get_stats():
    global processing_fps, recognizer
    with lock:
        current_stats = stats.copy()
        current_stats['fps'] = round(processing_fps, 2)
        if recognizer is not None:
            current_stats['device'] = recognizer.device_info
        else:
            current_stats['device'] = 'CPU'
    return jsonify(current_stats)

@app.route('/api/users')
def get_users():
    try:
        users = []
        if os.path.exists(KNOWN_FACES_DIR):
            for name in os.listdir(KNOWN_FACES_DIR):
                user_path = os.path.join(KNOWN_FACES_DIR, name)
                if os.path.isdir(user_path):
                    # Count images
                    images = [f for f in os.listdir(user_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    users.append({
                        'name': name,
                        'images_count': len(images)
                    })
        return jsonify(users)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/register', methods=['POST'])
def register_user():
    global recognizer
    try:
        name = request.form.get('name', '').strip()
        if not name:
            return jsonify({'success': False, 'message': 'Name is required'}), 400
            
        if 'image' not in request.files:
            return jsonify({'success': False, 'message': 'Image file is required'}), 400
            
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No image selected'}), 400
            
        # Create folder for user
        user_dir = os.path.join(KNOWN_FACES_DIR, name)
        os.makedirs(user_dir, exist_ok=True)
        
        # Save image
        ext = os.path.splitext(file.filename)[1]
        if not ext.lower() in ['.jpg', '.jpeg', '.png']:
            return jsonify({'success': False, 'message': 'Invalid file type. Only JPG, JPEG, PNG are supported.'}), 400
            
        img_path = os.path.join(user_dir, f"1{ext}")
        file.save(img_path)
        print(f"[INFO] Registered new face for {name} to {img_path}")
        
        # Rebuild embedding database
        print("[INFO] Rebuilding face database dynamically...")
        build_database()
        
        # Reload FAISS index in the recognizer
        if recognizer is not None:
            recognizer.reload_database()
            
        return jsonify({'success': True, 'message': f'Successfully registered {name}'})
    except Exception as e:
        print(f"[ERROR] User registration failed: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500

# ----------------- Application Entry -----------------
def start_app():
    global recognizer
    
    # 1. Initialize DB schema
    init_db()
    
    # 2. Build database if files do not exist
    embeddings_path = os.path.join('database', 'embeddings.npy')
    if not os.path.exists(embeddings_path):
        print("[INFO] Embeddings not found. Initializing empty database.")
        build_database()
        
    # 3. Load recognizer pipeline
    recognizer = FaceRecognizer()
    
    # 4. Start camera reader worker thread (runs at 30 FPS)
    reader_thread = threading.Thread(target=camera_reader_worker, daemon=True)
    reader_thread.start()
    
    # 5. Start video processing thread (runs inference asynchronously)
    processing_thread = threading.Thread(target=video_processing_worker, daemon=True)
    processing_thread.start()
    
    # 6. Start Flask app
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

if __name__ == '__main__':
    start_app()
