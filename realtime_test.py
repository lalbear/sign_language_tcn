#!/usr/bin/env python3
# ============================================================
# 🎥 Real-Time Sign Language Recognition - Webcam Testing
# ============================================================

import cv2
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import mediapipe as mp
import time
import subprocess
import threading
import platform

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "./sign_model.pth"
LABELS_FILE = "./sign_labels.txt"  # We'll create this

# Sequence parameters
SEQ_LENGTH = 64  # Must match training
BUFFER_SIZE = 64  # How many frames to collect before predicting

# Prediction smoothing
PREDICTION_HISTORY = 10  # Average last N predictions
CONFIDENCE_THRESHOLD = 0.80  # Minimum confidence to show prediction (70%)
TRANSCRIPT_THRESHOLD = 0.70  # Minimum confidence to add to transcript (60%)

# Camera settings
CAMERA_INDEX = 0  # 0 = default webcam, try 1 if issues

# UI Layout
PANEL_WIDTH = 500  # Width of left text panel
TEXT_PANEL_COLOR = (25, 25, 25)  # Dark background for text panel
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Audio Settings
ENABLE_AUDIO = True  # Set to False to disable speech
AUDIO_RATE = 180  # Speech rate (words per minute) - macOS only

# ============================================================
# MODEL DEFINITION (must match training)
# ============================================================

class Chomp1d(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
    
    def forward(self, x):
        return x[:, :, :-self.size]

class TemporalBlock(nn.Module):
    def __init__(self, inp, out, kernel, stride, dil, pad, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(inp, out, kernel, stride, pad, dil),
            Chomp1d(pad), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(out, out, kernel, stride, pad, dil),
            Chomp1d(pad), nn.ReLU(), nn.Dropout(drop)
        )
        self.down = nn.Conv1d(inp, out, 1) if inp != out else None
    
    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return torch.relu(out + res)

class TCN(nn.Module):
    def __init__(self, inp, chs=[64,64,128], k=3, drop=0.25):
        super().__init__()
        layers = []
        for i in range(len(chs)):
            dil = 2**i
            inc = inp if i == 0 else chs[i-1]
            outc = chs[i]
            pad = (k-1) * dil
            layers.append(TemporalBlock(inc, outc, k, 1, dil, pad, drop))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

class MultiBranchTCN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.tcn1 = TCN(input_dim, [128, 128])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        out = self.tcn1(x)
        out = self.pool(out).squeeze(-1)
        return self.fc(out)

# ============================================================
# FEATURE EXTRACTION (must match training)
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

FINGER_ANGLES = [(1,2,3),(2,3,4),(5,6,7),(6,7,8),
                 (9,10,11),(10,11,12),(13,14,15),(14,15,16),
                 (17,18,19),(18,19,20)]

def compute_angle(A, B, C):
    v1, v2 = np.array(A)-np.array(B), np.array(C)-np.array(B)
    denom = (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-9)
    cosang = np.dot(v1,v2)/denom
    return np.arccos(np.clip(cosang, -1, 1))

def frame_features(left, right):
    """Extract features from detected hands (must match training)"""
    def rel_coords(hand):
        if hand is None:
            return np.zeros(63)
        h = np.array(hand)
        base = h[0]
        rel = (h - base) / (np.max(np.linalg.norm(h-base, axis=1)) + 1e-9)
        return rel.flatten()
    
    def hand_angles(hand):
        if hand is None:
            return np.zeros(len(FINGER_ANGLES))
        return np.array([compute_angle(hand[a],hand[b],hand[c]) for a,b,c in FINGER_ANGLES])
    
    def cross_feats(lh, rh):
        if lh is None or rh is None:
            return np.zeros(3)
        def eu(a,b): return np.linalg.norm(np.array(a)-np.array(b))
        wrist = eu(lh[0], rh[0])
        tips = np.mean([eu(lh[i], rh[i]) for i in [4,8,12,16,20]])
        v1 = np.cross(np.array(lh[5])-np.array(lh[0]), np.array(lh[17])-np.array(lh[0]))
        v2 = np.cross(np.array(rh[5])-np.array(rh[0]), np.array(rh[17])-np.array(rh[0]))
        v1, v2 = v1/(np.linalg.norm(v1)+1e-9), v2/(np.linalg.norm(v2)+1e-9)
        angle = np.arccos(np.clip(np.dot(v1,v2), -1, 1))
        return np.array([wrist,tips,angle])
    
    return np.concatenate([rel_coords(left), rel_coords(right),
                           hand_angles(left), hand_angles(right),
                           cross_feats(left, right)])

# ============================================================
# PREDICTION SMOOTHER
# ============================================================

class PredictionSmoother:
    """Smooth predictions over time to reduce jitter"""
    def __init__(self, window_size=10):
        self.history = deque(maxlen=window_size)
        self.confidence_history = deque(maxlen=window_size)
    
    def add(self, prediction, confidence):
        self.history.append(prediction)
        self.confidence_history.append(confidence)
    
    def get_smoothed(self):
        if len(self.history) == 0:
            return None, 0.0
        
        # Vote-based smoothing
        from collections import Counter
        counter = Counter(self.history)
        most_common = counter.most_common(1)[0][0]
        
        # Average confidence
        avg_confidence = np.mean(self.confidence_history)
        
        return most_common, avg_confidence
    
    def reset(self):
        self.history.clear()
        self.confidence_history.clear()

# ============================================================
# TEXT-TO-SPEECH
# ============================================================

def speak_text(text):
    """Speak text using system TTS (runs in background thread)"""
    if not ENABLE_AUDIO:
        return
    
    def _speak():
        try:
            system = platform.system()
            if system == "Darwin":  # macOS
                subprocess.run(['say', '-r', str(AUDIO_RATE), text], 
                             check=False, capture_output=True)
            elif system == "Linux":
                subprocess.run(['espeak', text], 
                             check=False, capture_output=True)
            elif system == "Windows":
                # Windows PowerShell TTS
                ps_command = f'Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text}")'
                subprocess.run(['powershell', '-Command', ps_command],
                             check=False, capture_output=True)
        except Exception as e:
            pass  # Silently fail if TTS not available
    
    # Run in background thread so it doesn't block
    thread = threading.Thread(target=_speak, daemon=True)
    thread.start()

# ============================================================
# TEXT PANEL RENDERER
# ============================================================

class TranscriptPanel:
    """Manages the transcript of recognized signs"""
    def __init__(self, max_words=100):
        self.words = []
        self.max_words = max_words
        self.last_added_word = None  # Track the actual last added word
    
    def add_word(self, word, confidence):
        """Add a word to transcript only if it's different from the last one"""
        # Only add if it's different from the last added word
        if word == self.last_added_word:
            return False
        
        self.words.append((word, confidence))
        if len(self.words) > self.max_words:
            self.words.pop(0)
        
        self.last_added_word = word
        
        # Speak the word
        speak_text(word)
        
        return True
    
    def get_display_text(self):
        """Get formatted transcript text"""
        return " ".join([word for word, _ in self.words])
    
    def clear(self):
        """Clear the transcript"""
        self.words.clear()
        self.last_added_word = None
    
    def render(self, panel, width, height):
        """Render transcript on the panel"""
        # Fill background
        panel[:] = TEXT_PANEL_COLOR
        
        # Header
        cv2.rectangle(panel, (0, 0), (width, 60), (40, 40, 40), -1)
        cv2.putText(panel, "TRANSCRIPT", (15, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        
        # Audio indicator
        audio_text = "🔊 ON" if ENABLE_AUDIO else "🔇 OFF"
        cv2.putText(panel, audio_text, (width - 100, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Word count
        count_text = f"{len(self.words)} signs"
        cv2.putText(panel, count_text, (width - 100, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Separator line
        cv2.line(panel, (0, 60), (width, 60), (100, 100, 100), 2)
        
        # Display words
        if self.words:
            text = self.get_display_text()
            
            # Word wrapping
            words_list = text.split()
            lines = []
            current_line = ""
            
            for word in words_list:
                test_line = current_line + " " + word if current_line else word
                (w, h), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                
                if w < width - 30:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line)
                    current_line = word
            
            if current_line:
                lines.append(current_line)
            
            # Display lines (show last ones if too many)
            max_lines = (height - 100) // 35
            display_lines = lines[-max_lines:] if len(lines) > max_lines else lines
            
            y = 100
            for line in display_lines:
                cv2.putText(panel, line, (15, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y += 35
        else:
            # Show instructions when empty
            instructions = [
                "Start recording gesture",
                "with SPACE key",
                "",
                "Signs with >60% confidence",
                "will appear here",
                "",
                "Only NEW signs are added",
                "(no repetition)"
            ]
            y = 120
            for line in instructions:
                cv2.putText(panel, line, (width//2 - 120, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
                y += 30
        
        # Controls at bottom
        cv2.line(panel, (0, height-80), (width, height-80), (100, 100, 100), 1)
        controls = [
            "[SPACE] Record",
            "[C] Clear",
            "[Q] Quit"
        ]
        y = height - 55
        for control in controls:
            cv2.putText(panel, control, (15, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            y += 20

# ============================================================
# MAIN TESTING FUNCTION
# ============================================================

def test_realtime():
    """Run real-time sign language recognition"""
    
    # Check device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Using Apple Silicon GPU")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ Using NVIDIA GPU")
    else:
        device = torch.device("cpu")
        print("⚠️ Using CPU")
    
    # Load labels
    try:
        with open(LABELS_FILE, 'r') as f:
            LABELS = [line.strip() for line in f.readlines()]
        print(f"📂 Loaded {len(LABELS)} sign classes")
    except FileNotFoundError:
        print(f"❌ ERROR: {LABELS_FILE} not found!")
        print("Run the training script first to generate this file.")
        return
    
    # Load model
    print("🔄 Loading model...")
    input_dim = (21*3*2) + (10*2) + 3
    num_classes = len(LABELS)
    model = MultiBranchTCN(input_dim, num_classes).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"✅ Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        print(f"❌ ERROR: Model file not found: {MODEL_PATH}")
        print("Train the model first!")
        return
    
    # Initialize MediaPipe
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Open webcam
    print(f"🎥 Opening camera {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"❌ ERROR: Could not open camera {CAMERA_INDEX}")
        print("Try changing CAMERA_INDEX to 1 or 2")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    
    print("\n" + "="*60)
    print("🎬 REAL-TIME SIGN LANGUAGE RECOGNITION")
    print("="*60)
    print(f"Audio: {'✅ Enabled' if ENABLE_AUDIO else '❌ Disabled'}")
    print("Controls:")
    print("  [SPACE] - Start/Stop recording gesture")
    print("  [C]     - Clear transcript")
    print("  [R]     - Reset buffer")
    print("  [Q]     - Quit")
    print("\nNote: Only NEW signs are added to transcript")
    print("      (prevents repetitive typing)")
    print("="*60 + "\n")
    
    # Initialize buffers
    frame_buffer = deque(maxlen=BUFFER_SIZE)
    smoother = PredictionSmoother(window_size=PREDICTION_HISTORY)
    transcript = TranscriptPanel(max_words=100)
    
    recording = False
    last_prediction = None
    last_confidence = 0.0
    fps_counter = deque(maxlen=30)
    
    # Create window
    window_name = 'Sign Language Recognition'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    while True:
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break
        
        # Flip for mirror effect
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = hands.process(rgb_frame)
        
        # Extract hand landmarks
        left_hand, right_hand = None, None
        hands_detected = False
        
        if results.multi_hand_landmarks:
            hands_detected = True
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
                
                # Get handedness
                label = results.multi_handedness[i].classification[0].label
                pts = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                
                if label == 'Left':
                    left_hand = pts
                else:
                    right_hand = pts
        
        # Extract features
        features = frame_features(left_hand, right_hand)
        
        # Add to buffer if recording
        if recording and hands_detected:
            frame_buffer.append(features)
        
        # Make prediction if buffer is full AND hands are detected
        current_prediction = None
        current_confidence = 0.0
        
        if len(frame_buffer) >= SEQ_LENGTH and hands_detected:
            # Prepare sequence
            sequence = np.array(list(frame_buffer)[-SEQ_LENGTH:])
            sequence = torch.tensor(sequence.T, dtype=torch.float32).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                output = model(sequence)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                pred_label = LABELS[predicted.item()]
                pred_confidence = confidence.item()
                
                # Add to smoother
                smoother.add(pred_label, pred_confidence)
                
                # Get smoothed prediction
                current_prediction, current_confidence = smoother.get_smoothed()
                last_prediction = current_prediction
                last_confidence = current_confidence
                
                # Add to transcript if confidence is high enough
                # Only adds if it's DIFFERENT from the last added sign
                # This prevents repetitive typing of the same sign
                if current_confidence >= TRANSCRIPT_THRESHOLD:
                    if transcript.add_word(current_prediction, current_confidence):
                        print(f"✅ Added to transcript: {current_prediction} ({current_confidence:.1%})")
                        # Audio is automatically spoken in add_word() function
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps_counter.append(1.0 / (elapsed + 1e-6))
        fps = np.mean(fps_counter)
        
        # Draw UI on video frame
        h, w = frame.shape[:2]
        
        # Status bar at top
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        
        # Recording status
        status_text = "🔴 RECORDING" if recording else "⚪ READY"
        status_color = (0, 0, 255) if recording else (200, 200, 200)
        cv2.putText(frame, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # Buffer status
        buffer_text = f"Buffer: {len(frame_buffer)}/{SEQ_LENGTH}"
        cv2.putText(frame, buffer_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (w-150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Hand detection indicator
        hand_status = "✓ Hands detected" if hands_detected else "✗ No hands"
        hand_color = (0, 255, 0) if hands_detected else (0, 0, 255)
        cv2.putText(frame, hand_status, (w-250, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color, 1)
        
        # Prediction box - ONLY show if hands detected and confidence is good
        if hands_detected and current_prediction and current_confidence > CONFIDENCE_THRESHOLD:
            # Draw prediction box
            box_height = 100
            cv2.rectangle(frame, (0, h-box_height), (w, h), (0, 0, 0), -1)
            
            # Prediction text
            pred_text = f"Sign: {current_prediction.upper()}"
            cv2.putText(frame, pred_text, (20, h-60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            # Confidence bar
            conf_text = f"Confidence: {current_confidence:.1%}"
            cv2.putText(frame, conf_text, (20, h-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Confidence bar
            bar_width = int((w - 40) * current_confidence)
            cv2.rectangle(frame, (20, h-15), (20 + bar_width, h-10), 
                         (0, 255, 0), -1)
        
        # Instructions at bottom (when no prediction or no hands)
        elif not recording:
            cv2.putText(frame, "Press SPACE to start recording gesture", 
                       (w//2 - 250, h-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Create combined display
        text_panel = np.zeros((h, PANEL_WIDTH, 3), dtype=np.uint8)
        transcript.render(text_panel, PANEL_WIDTH, h)
        
        # Combine panels: text panel on left, video on right
        combined = np.hstack([text_panel, frame])
        
        # Show frame
        cv2.imshow(window_name, combined)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord(' '):
            recording = not recording
            if recording:
                frame_buffer.clear()
                smoother.reset()
                print("🔴 Started recording")
            else:
                print("⏸️  Stopped recording")
        elif key == ord('r'):
            frame_buffer.clear()
            smoother.reset()
            last_prediction = None
            last_confidence = 0.0
            print("🔄 Buffer reset")
        elif key == ord('c'):
            transcript.clear()
            print("🗑️  Transcript cleared")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("✅ Cleanup complete")

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    test_realtime()