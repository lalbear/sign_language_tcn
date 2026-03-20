# ============================================================
# 🧠 Sign Language Recognition (Bare Hands) – Multi-Branch TCN
# MODIFIED FOR LOCAL MAC EXECUTION
# ============================================================

# STEP 1: Setup
import os, cv2, math, random, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import mediapipe as mp

# ============================================================
# CONFIGURATION - ADJUST THESE PATHS
# ============================================================
DATASET_DIR = "./dataset2.0"  # Your video dataset folder
SAVE_DIR = "./SignFeatures"    # Where to save extracted features
MODEL_SAVE_PATH = "./sign_model.pth"  # Where to save trained model

os.makedirs(SAVE_DIR, exist_ok=True)

# Check if MPS (Apple Silicon GPU) is available, otherwise use CPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("✅ Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using NVIDIA GPU (CUDA)")
else:
    device = torch.device("cpu")
    print("⚠️ Using CPU (slower training)")

# ============================================================
# STEP 2: Feature Extraction from videos
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def compute_angle(A, B, C):
    v1, v2 = np.array(A)-np.array(B), np.array(C)-np.array(B)
    denom = (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-9)
    cosang = np.dot(v1,v2)/denom
    return np.arccos(np.clip(cosang, -1, 1))

FINGER_ANGLES = [(1,2,3),(2,3,4),(5,6,7),(6,7,8),
                 (9,10,11),(10,11,12),(13,14,15),(14,15,16),
                 (17,18,19),(18,19,20)]

def extract_features_from_video(path):
    cap = cv2.VideoCapture(path)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.4)
    seq = []
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"⚠️ Warning: Could not open video {path}")
        hands.close()
        return np.array([])
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(frame)
        left, right = None, None
        if res.multi_hand_landmarks:
            for i, lm in enumerate(res.multi_hand_landmarks):
                label = res.multi_handedness[i].classification[0].label
                pts = [(p.x, p.y, p.z) for p in lm.landmark]
                if label == 'Left': left = pts
                else: right = pts
        seq.append(frame_features(left, right))
    cap.release()
    hands.close()
    return np.array(seq, dtype=np.float32)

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

# ============================================================
# STEP 3: Extract all videos
# ============================================================

def extract_all_videos():
    """Extract features from all videos in the dataset"""
    if not os.path.exists(DATASET_DIR):
        print(f"❌ ERROR: Dataset directory not found: {DATASET_DIR}")
        print("Please check the path and try again.")
        return None
    
    LABELS = sorted([d for d in os.listdir(DATASET_DIR) 
                     if os.path.isdir(os.path.join(DATASET_DIR, d))])
    
    if len(LABELS) == 0:
        print(f"❌ ERROR: No class folders found in {DATASET_DIR}")
        return None
    
    print(f"📂 Found {len(LABELS)} sign classes: {LABELS[:5]}{'...' if len(LABELS)>5 else ''}")
    
    label_to_idx = {lbl:i for i,lbl in enumerate(LABELS)}
    metadata = []
    
    for lbl in tqdm(LABELS, desc="🎥 Extracting videos"):
        label_dir = os.path.join(DATASET_DIR, lbl)
        video_files = [f for f in os.listdir(label_dir) 
                      if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        
        for vid in video_files:
            vpath = os.path.join(label_dir, vid)
            arr = extract_features_from_video(vpath)
            
            if len(arr) == 0:
                print(f"⚠️ Skipping {vid} - no features extracted")
                continue
            
            save_path = os.path.join(SAVE_DIR, f"{lbl}_{os.path.splitext(vid)[0]}.npy")
            np.save(save_path, arr)
            metadata.append((save_path, label_to_idx[lbl]))
    
    print(f"✅ Extracted {len(metadata)} videos. Features saved in {SAVE_DIR}")
    return metadata, LABELS

# ============================================================
# STEP 4: Dataset + Dataloader
# ============================================================

class SignDataset(Dataset):
    def __init__(self, samples, seq_len=64):
        self.samples = samples
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, i):
        path, lbl = self.samples[i]
        x = np.load(path)
        
        # pad/trim to fixed sequence length
        if len(x) >= self.seq_len:
            start = random.randint(0, len(x)-self.seq_len)
            x = x[start:start+self.seq_len]
        else:
            pad = np.zeros((self.seq_len-len(x), x.shape[1]))
            x = np.concatenate([x,pad],axis=0)
        
        x = torch.tensor(x.T, dtype=torch.float32)  # (C,T)
        y = torch.tensor(lbl, dtype=torch.long)
        return x, y

# ============================================================
# STEP 5: Model (Multi-Branch TCN)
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
# STEP 6: Training Function
# ============================================================

def train_model(train_loader, test_loader, model, epochs=30, lr=1e-4):
    """Train the sign language recognition model"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    train_losses, test_losses, f1s = [], [], []
    best_f1 = 0.0
    
    for ep in range(1, epochs+1):
        # Training
        model.train()
        tl = 0
        preds, trues = [], []
        
        for x, y in tqdm(train_loader, desc=f"Epoch {ep}/{epochs} [Train]", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            
            tl += loss.item() * x.size(0)
            preds += out.argmax(1).cpu().tolist()
            trues += y.cpu().tolist()
        
        train_loss = tl / len(train_loader.dataset)
        train_acc = accuracy_score(trues, preds)
        train_f1 = f1_score(trues, preds, average='macro')
        
        # Validation
        model.eval()
        vl = 0
        vp, vt = [], []
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                vl += loss.item() * x.size(0)
                vp += out.argmax(1).cpu().tolist()
                vt += y.cpu().tolist()
        
        val_loss = vl / len(test_loader.dataset)
        val_acc = accuracy_score(vt, vp)
        val_f1 = f1_score(vt, vp, average='macro')
        
        train_losses.append(train_loss)
        test_losses.append(val_loss)
        f1s.append(val_f1)
        
        print(f"Epoch {ep:02d}: TrainLoss={train_loss:.4f} ValLoss={val_loss:.4f} "
              f"ValAcc={val_acc:.3f} ValF1={val_f1:.3f}")
        
        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  💾 Saved best model (F1={best_f1:.3f})")
    
    return train_losses, test_losses, f1s

# ============================================================
# STEP 7: Evaluation and Visualization
# ============================================================

def evaluate_and_plot(model, test_loader, train_losses, test_losses, f1s, LABELS):
    """Generate evaluation plots and confusion matrix"""
    
    # Plot loss curves
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Val Loss')
    plt.legend()
    plt.title("Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.savefig("loss_curves.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # Plot F1 scores
    plt.figure(figsize=(6, 4))
    plt.plot(f1s, label='Val Macro F1', marker='o')
    plt.legend()
    plt.title("Validation F1 Score")
    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")
    plt.grid(True, alpha=0.3)
    plt.savefig("f1_scores.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # Generate confusion matrix
    y_true, y_pred = [], []
    model.eval()
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            y_true += y.cpu().tolist()
            y_pred += out.argmax(1).cpu().tolist()
    
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=LABELS)
    fig, ax = plt.subplots(figsize=(12, 12))
    disp.plot(ax=ax, xticks_rotation=90, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print final metrics
    final_acc = accuracy_score(y_true, y_pred)
    final_f1 = f1_score(y_true, y_pred, average='macro')
    print(f"\n{'='*50}")
    print(f"📊 FINAL RESULTS")
    print(f"{'='*50}")
    print(f"Test Accuracy:  {final_acc:.2%}")
    print(f"Test F1 Score:  {final_f1:.3f}")
    print(f"{'='*50}\n")

# ============================================================
# MAIN EXECUTION PIPELINE
# ============================================================

def main():
    print("="*60)
    print("🤟 SIGN LANGUAGE RECOGNITION TRAINING PIPELINE")
    print("="*60)
    
    # Step 1: Extract features (or load if already exists)
    if os.path.exists(os.path.join(SAVE_DIR, "metadata.npy")):
        print("📦 Loading pre-extracted features...")
        metadata = np.load(os.path.join(SAVE_DIR, "metadata.npy"), allow_pickle=True)
        LABELS = sorted(list(set([m[0].split('/')[-1].split('_')[0] for m in metadata])))
    else:
        print("🎬 Extracting features from videos...")
        result = extract_all_videos()
        if result is None:
            return
        metadata, LABELS = result
        np.save(os.path.join(SAVE_DIR, "metadata.npy"), metadata)
    
    if len(metadata) == 0:
        print("❌ No data to train on!")
        return
    
    print(f"✅ Dataset: {len(metadata)} videos, {len(LABELS)} classes")
    
    # Step 2: Create dataloaders
    print("\n📊 Creating train/test split...")
    random.shuffle(metadata)
    split = int(0.8 * len(metadata))
    
    train_data = SignDataset(metadata[:split])
    test_data = SignDataset(metadata[split:])
    
    train_loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=8, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_data)} | Test samples: {len(test_data)}")
    
    # Step 3: Initialize model
    print(f"\n🏗️ Building model on {device}...")
    input_dim = (21*3*2) + (10*2) + 3  # coords + angles + cross
    num_classes = len(LABELS)
    model = MultiBranchTCN(input_dim, num_classes).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Step 4: Train
    print(f"\n🚀 Starting training for 30 epochs...")
    train_losses, test_losses, f1s = train_model(
        train_loader, test_loader, model, epochs=30, lr=1e-4
    )
    
    # Step 5: Evaluate
    print("\n📈 Generating evaluation plots...")
    evaluate_and_plot(model, test_loader, train_losses, test_losses, f1s, LABELS)
    
    print("✅ Training complete!")
    print(f"💾 Model saved to: {MODEL_SAVE_PATH}")
    print(f"📊 Plots saved: loss_curves.png, f1_scores.png, confusion_matrix.png")

if __name__ == "__main__":
    main()