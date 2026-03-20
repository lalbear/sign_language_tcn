# ⚡ QUICK START - Real-Time Testing

## 📥 You now have 4 new files:
1. `realtime_test.py` - Real-time webcam testing
2. `test_videos.py` - Test on recorded videos (more stable)
3. `generate_labels.py` - Create labels file (MUST RUN FIRST)
4. `TESTING_GUIDE.md` - Full troubleshooting guide

---

## 🚀 Steps to Test Your Model

### Step 1: Generate Labels (REQUIRED - Only once)
```bash
python3 generate_labels.py
```
✅ Creates `sign_labels.txt` from your dataset

### Step 2A: Real-Time Testing (Instant feedback)
```bash
python3 realtime_test.py
```

**Controls:**
- `SPACE` = Start/Stop recording gesture
- `R` = Reset buffer
- `Q` = Quit

**How it works:**
1. Press SPACE
2. Perform your sign (2-3 seconds)
3. Watch prediction appear at bottom
4. Press SPACE again to stop

### Step 2B: Video Testing (More stable if real-time has issues)
```bash
# 1. Create test_videos folder and add videos
mkdir test_videos
# Add videos: test_videos/bathroom_test1.mp4, etc.

# 2. Run testing
python3 test_videos.py
```

---

## ⚠️ CAMERA DIFFERENCE - IMPORTANT!

**Your situation:**
- Training: External webcam with zoom (sat further back)
- Testing: Laptop integrated camera (different FOV)

**Quick fix to try FIRST:**
1. **Sit further back** from laptop camera (3-4 feet instead of 2 feet)
2. **Match your training hand position** (center of frame, chest height)
3. **Similar lighting** to training videos

**If predictions are wrong or low confidence:**

### Option 1: Lower confidence threshold
Edit `realtime_test.py` line 21:
```python
CONFIDENCE_THRESHOLD = 0.25  # Lower from 0.4
```

### Option 2: Quick calibration (30 mins)
1. Record 5 new videos per sign with laptop camera
2. Add to dataset2.0/ folders  
3. Retrain model
4. Model now knows both cameras!

### Option 3: Adjust MediaPipe sensitivity
Edit `realtime_test.py` line 222:
```python
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.3,  # Lower from 0.5
    min_tracking_confidence=0.3    # Lower from 0.5
)
```

---

## 📊 What to Expect

### ✅ Good Results:
- Confidence: 60-95%
- Predictions stable and correct
- Works for most signs

### ⚠️ Need Adjustment:
- Confidence: 30-60%
- Some signs confused
- Predictions jumping around
→ Try fixes above

### ❌ Poor Results:
- Confidence: <30%
- Random predictions
- "No hands detected"
→ Check TESTING_GUIDE.md for debugging

---

## 🐛 Common Issues

**"No such file: sign_labels.txt"**
→ Run `python3 generate_labels.py` first

**"No hands detected" in real-time**
→ Improve lighting, move closer, show palms

**Wrong predictions but high confidence**
→ Check confusion matrix from training
→ Add calibration data with laptop camera

**Low FPS (<15)**
→ Close other applications
→ CPU might be overloaded

**Predictions too jittery**
→ Increase PREDICTION_HISTORY in code (line 19)
→ Hold signs longer (3-4 seconds)

---

## 💡 Pro Tips

1. **Test with your best sign first** - One you recorded many times
2. **Match training distance** - Sit further back if you did during training
3. **Be consistent** - Perform signs the same way each time
4. **Use video testing first** - Record videos with laptop camera, test those
5. **Read TESTING_GUIDE.md** - Comprehensive troubleshooting

---

## 🎯 Next Steps

1. ✅ Generate labels file
2. ✅ Try real-time testing
3. ❓ **If it works**: Awesome! Test all signs
4. ❓ **If low accuracy**: 
   - Adjust distance/lighting
   - Lower confidence threshold
   - Add calibration videos
5. 📊 Check which signs fail (look at predictions)
6. 🔄 Collect more data for failed signs
7. 🚀 Retrain and test again

---

## 📞 Need Help?

**See `TESTING_GUIDE.md` for:**
- Detailed troubleshooting
- Camera calibration steps
- Performance optimization
- Advanced debugging

**Common workflow:**
1. Test real-time → note which signs fail
2. Record test videos with laptop camera
3. Add to dataset2.0/
4. Retrain model
5. Test again → expect 10-20% improvement
6. Iterate until satisfied

Good luck! 🤞
