# 🎥 Real-Time Testing Guide & Camera Troubleshooting

## 🚀 Quick Start

### Step 1: Generate Labels File
```bash
python3 generate_labels.py
```
This creates `sign_labels.txt` needed for testing.

### Step 2: Run Real-Time Testing
```bash
python3 realtime_test.py
```

### Step 3: Using the Interface

**Controls:**
- `SPACE` - Start/Stop recording gesture (press to begin, perform sign, press again)
- `R` - Reset buffer (if prediction gets stuck)
- `Q` - Quit

**How to Test:**
1. Press `SPACE` to start recording
2. Perform your sign (takes ~2-3 seconds to collect 64 frames)
3. Watch the prediction appear at bottom
4. Press `SPACE` again to stop and try another sign

---

## ⚠️ Camera Difference Issues

### Why Different Cameras Cause Problems:

| Issue | Training Camera (External + Zoom) | Testing Camera (Integrated) | Impact |
|-------|-----------------------------------|----------------------------|---------|
| **Field of View** | Narrower (zoomed in) | Wider | ⚠️ Medium |
| **Distance** | Further away | Closer | ⚠️ Medium |
| **Hand Size in Frame** | Smaller | Larger | ✅ Low (normalized) |
| **Depth (Z-axis)** | Different scale | Different scale | ⚠️ Medium |
| **Lighting** | Consistent setup | Variable | ⚠️ Medium |

---

## 🔧 Solutions by Problem Type

### Problem 1: Low Confidence (<40%)
**Symptoms:** Predictions appear but confidence bar is very low

**Fixes:**
1. **Adjust confidence threshold** (if predictions seem correct):
   ```python
   # In realtime_test.py, line 21
   CONFIDENCE_THRESHOLD = 0.25  # Lower from 0.4 to 0.25
   ```

2. **Adjust distance from camera:**
   - If you sat far during training → sit far during testing
   - Match your training setup distance

3. **Check lighting:**
   - Use similar lighting to training videos
   - Avoid backlighting or shadows

### Problem 2: Wrong Predictions
**Symptoms:** Model predicts wrong signs confidently

**Fixes:**
1. **Check which signs get confused:**
   - Look at the confusion matrix from training
   - Similar-looking signs will be confused

2. **Add calibration videos:**
   ```bash
   # Record 3-5 videos with your laptop camera for each sign
   # Add to dataset2.0/
   # Retrain model
   ```

3. **Adjust your hand position:**
   - Try to match the framing from training
   - Keep hands in center of frame
   - Maintain consistent distance

### Problem 3: No Predictions
**Symptoms:** Buffer fills but no prediction shows

**Fixes:**
1. **Check hands detected:** Top-right should show "✓ Hands detected"
   - If not: Improve lighting, move hands closer
   - Ensure palms face camera

2. **Check buffer:** Should show "Buffer: 64/64"
   - If stuck: Press `R` to reset

3. **Lower detection confidence:**
   ```python
   # In realtime_test.py, line 222
   hands = mp_hands.Hands(
       max_num_hands=2,
       min_detection_confidence=0.3,  # Lower from 0.5
       min_tracking_confidence=0.3    # Lower from 0.5
   )
   ```

### Problem 4: Jittery/Unstable Predictions
**Symptoms:** Predictions jump between different signs rapidly

**Fixes:**
1. **Increase smoothing window:**
   ```python
   # In realtime_test.py, line 19
   PREDICTION_HISTORY = 15  # Increase from 10
   ```

2. **Hold sign longer:**
   - Keep performing sign for full 3-4 seconds
   - Don't move between signs too quickly

### Problem 5: Model Expects Two Hands but You Use One
**Symptoms:** Low confidence on one-handed signs

**Fixes:**
1. **Check your dataset:**
   - Did you use one or two hands during training?
   - Be consistent (if trained with one hand, test with one hand)

2. **The model handles this automatically** (missing hand = zeros)
   - Should work, but confidence might be lower

---

## 🎯 Optimal Testing Setup

### Match Your Training Conditions:

1. **Distance from Camera:**
   - Training: Far due to zoom → Testing: Move back from laptop
   - **Try sitting 3-4 feet away instead of 2 feet**

2. **Hand Position:**
   - Keep hands at chest/shoulder height
   - Center hands in frame
   - Same orientation as training

3. **Lighting:**
   - Face a light source (window/lamp)
   - Avoid shadows on hands
   - Consistent brightness

4. **Background:**
   - Simple, uncluttered background
   - Avoid moving objects
   - Different from background won't matter much

---

## 🔍 Debugging Steps

### Step 1: Test with Training Sign
1. Pick a sign you recorded many times
2. Perform it exactly as you did during training
3. Check confidence - should be >60%

### Step 2: Check Real-Time Stats
Watch the interface while testing:
- **FPS:** Should be >20 (if <10, close other apps)
- **Hands detected:** Should show ✓ always
- **Buffer:** Should fill to 64/64 smoothly

### Step 3: Distance Calibration
Try testing at different distances:
- Very close (1 foot) - record result
- Normal (2 feet) - record result
- Far (3-4 feet) - record result
- **Use distance that gives best results**

### Step 4: Recording Test Videos
If real-time doesn't work well, test with videos:
```bash
# Record a test video with your laptop camera
# Name it test_video.mp4

# Create test_video.py:
```

---

## 🆘 Still Not Working?

### Option 1: Quick Fix - Add Calibration Data
**Fastest solution (30 minutes):**
1. Record 5 videos per sign with your laptop camera
2. Add to dataset2.0/ folders
3. Retrain model (will learn both cameras)

### Option 2: Advanced Fix - Domain Adaptation
**Better solution (2-3 hours):**
1. Add data augmentation to training:
   - Random cropping of hands
   - Distance simulation (scale hand size)
   - Brightness variations

### Option 3: Camera Normalization
**Technical solution:**
Add camera-specific normalization:
```python
# Normalize depth values differently per camera
# Scale hand detection based on hand size in frame
```

---

## 📊 Expected Performance

### Good Results:
- **Confidence:** 60-95%
- **Accuracy:** Correct sign 85%+ of time
- **Smoothness:** Stable prediction, minimal jitter

### Acceptable Results:
- **Confidence:** 40-60%
- **Accuracy:** Correct sign 70%+ of time
- **Smoothness:** Some jitter, but mostly correct

### Poor Results (Need fixes):
- **Confidence:** <40%
- **Accuracy:** <60% correct
- **Smoothness:** Random predictions

---

## 💡 Pro Tips

1. **Warm up the camera:** Let it run for 30 seconds before testing
2. **Practice consistency:** Perform signs the same way each time
3. **Start with easy signs:** Test simple, distinctive signs first
4. **Record yourself:** Use screen recording to analyze failures
5. **Check confusion matrix:** Know which signs confuse the model

---

## 🎬 Alternative Testing Method

If real-time is too unstable, test with recorded videos:

```bash
# Record test videos with laptop camera
# Save as: test_videos/sign_name_test1.mp4

# Create simple test script to predict on these videos
# More stable than real-time
```

Would you like me to create this video-based testing script too?

---

## 📞 Next Steps After Testing

1. **Document results:** Note which signs work/fail
2. **Identify patterns:** Camera distance? Lighting? Similar signs?
3. **Collect more data:** Focus on problematic signs
4. **Retrain:** Include new data from laptop camera
5. **Iterate:** Test again, expect 10-20% improvement

The key is matching training and testing conditions as closely as possible!
