#!/usr/bin/env python3
# ============================================================
# Generate sign_labels.txt from dataset
# ============================================================

import os

DATASET_DIR = "./dataset2.0"

def generate_labels():
    """Extract and save label names from dataset"""
    
    if not os.path.exists(DATASET_DIR):
        print(f"❌ ERROR: Dataset directory not found: {DATASET_DIR}")
        return
    
    # Get all folder names (these are the sign labels)
    labels = sorted([d for d in os.listdir(DATASET_DIR) 
                    if os.path.isdir(os.path.join(DATASET_DIR, d))])
    
    if len(labels) == 0:
        print(f"❌ ERROR: No sign folders found in {DATASET_DIR}")
        return
    
    # Save to file
    with open("sign_labels.txt", 'w') as f:
        for label in labels:
            f.write(label + '\n')
    
    print(f"✅ Saved {len(labels)} labels to sign_labels.txt")
    print(f"Labels: {', '.join(labels[:10])}{'...' if len(labels) > 10 else ''}")

if __name__ == "__main__":
    generate_labels()
