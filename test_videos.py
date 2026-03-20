#!/usr/bin/env python3
# ============================================================
# 🎥 Video-Based Sign Language Testing
# Test on pre-recorded videos (more stable than real-time)
# ============================================================

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "./sign_model.pth"
LABELS_FILE = "./sign_labels.txt"
TEST_VIDEOS_DIR = "./test_videos"  # Put your test videos here

SEQ_LENGTH = 64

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
# FEATURE EXTRACTION
# ============================================================

mp_hands = mp.solutions.hands

FINGER_ANGLES = [(1,2,3),(2,3,4),(5,6,7),(6,7,8),
                 (9,10,11),(10,11,12),(13,14,15),(14,15,16),
                 (17,18,19),(18,19,20)]

def compute_angle(A, B, C):
    v1, v2 = np.array(A)-np.array(B), np.array(C)-np.array(B)
    denom = (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-9)
    cosang = np.dot(v1,v2)/denom
    return np.arccos(np.clip(cosang, -1, 1))

def frame_features(left, right):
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

def extract_features_from_video(video_path):
    """Extract features from a video file"""
    cap = cv2.VideoCapture(video_path)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.4)
    seq = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame)
        
        left, right = None, None
        if results.multi_hand_landmarks:
            for i, lm in enumerate(results.multi_hand_landmarks):
                label = results.multi_handedness[i].classification[0].label
                pts = [(p.x, p.y, p.z) for p in lm.landmark]
                if label == 'Left':
                    left = pts
                else:
                    right = pts
        
        seq.append(frame_features(left, right))
    
    cap.release()
    hands.close()
    return np.array(seq, dtype=np.float32)

# ============================================================
# PREDICTION
# ============================================================

def predict_video(model, features, device):
    """Predict sign from extracted features"""
    # Handle sequence length
    if len(features) >= SEQ_LENGTH:
        # Use middle section
        start = (len(features) - SEQ_LENGTH) // 2
        features = features[start:start+SEQ_LENGTH]
    else:
        # Pad if too short
        pad = np.zeros((SEQ_LENGTH - len(features), features.shape[1]))
        features = np.concatenate([features, pad], axis=0)
    
    # Convert to tensor
    x = torch.tensor(features.T, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(x)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    return predicted.item(), confidence.item(), probabilities[0].cpu().numpy()

# ============================================================
# MAIN TEST FUNCTION
# ============================================================

def test_videos():
    """Test model on videos in test_videos directory"""
    
    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load labels
    try:
        with open(LABELS_FILE, 'r') as f:
            LABELS = [line.strip() for line in f.readlines()]
        print(f"✅ Loaded {len(LABELS)} sign classes\n")
    except FileNotFoundError:
        print(f"❌ ERROR: {LABELS_FILE} not found!")
        print("Run generate_labels.py first")
        return
    
    # Load model
    print("Loading model...")
    input_dim = (21*3*2) + (10*2) + 3
    model = MultiBranchTCN(input_dim, len(LABELS)).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"✅ Model loaded\n")
    except FileNotFoundError:
        print(f"❌ ERROR: Model not found: {MODEL_PATH}")
        return
    
    # Check test videos directory
    if not os.path.exists(TEST_VIDEOS_DIR):
        print(f"Creating {TEST_VIDEOS_DIR} directory...")
        os.makedirs(TEST_VIDEOS_DIR)
        print(f"\n📁 Please add test videos to {TEST_VIDEOS_DIR}/")
        print("Name them like: sign_name_test1.mp4")
        return
    
    # Get test videos
    video_files = [f for f in os.listdir(TEST_VIDEOS_DIR)
                  if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    if len(video_files) == 0:
        print(f"❌ No videos found in {TEST_VIDEOS_DIR}/")
        print("Add some test videos and try again")
        return
    
    print(f"Found {len(video_files)} test videos\n")
    print("="*70)
    
    # Test each video
    results = []
    for video_file in sorted(video_files):
        video_path = os.path.join(TEST_VIDEOS_DIR, video_file)
        
        print(f"\n📹 Testing: {video_file}")
        print("-" * 70)
        
        # Extract features
        print("   Extracting features...", end=" ")
        features = extract_features_from_video(video_path)
        
        if len(features) == 0:
            print("❌ FAILED (no hands detected)")
            continue
        
        print(f"✓ ({len(features)} frames)")
        
        # Predict
        pred_idx, confidence, probs = predict_video(model, features, device)
        predicted_sign = LABELS[pred_idx]
        
        # Get actual label from filename if available
        actual_sign = None
        for label in LABELS:
            if label.lower() in video_file.lower():
                actual_sign = label
                break
        
        # Display results
        print(f"   🎯 Predicted: {predicted_sign.upper()}")
        print(f"   📊 Confidence: {confidence:.1%}")
        
        if actual_sign:
            is_correct = (predicted_sign.lower() == actual_sign.lower())
            status = "✅ CORRECT" if is_correct else "❌ WRONG"
            print(f"   {status} (Expected: {actual_sign})")
            results.append(is_correct)
        
        # Show top 3 predictions
        top3_idx = np.argsort(probs)[-3:][::-1]
        print(f"   Top 3 predictions:")
        for idx in top3_idx:
            print(f"      {LABELS[idx]}: {probs[idx]:.1%}")
    
    # Summary
    if len(results) > 0:
        accuracy = sum(results) / len(results)
        print("\n" + "="*70)
        print(f"📊 OVERALL ACCURACY: {accuracy:.1%} ({sum(results)}/{len(results)})")
        print("="*70)

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    print("="*70)
    print("🎥 VIDEO-BASED SIGN LANGUAGE TESTING")
    print("="*70)
    test_videos()
