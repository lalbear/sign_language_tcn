"""
TCN Model Performance Benchmark - Custom MultiBranchTCN Architecture
This script includes your specific TCN architecture and benchmarks for Pi Zero 2W estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import psutil
import numpy as np
import platform
import os


# ============================================================================
# YOUR TCN MODEL ARCHITECTURE (from sign_language_recognition_local.py)
# ============================================================================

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


# ============================================================================
# BENCHMARK CLASS
# ============================================================================

class ModelBenchmark:
    def __init__(self, model_path, input_dim, num_classes):
        """
        Args:
            model_path: Path to your .pt or .pth model file
            input_dim: Number of input features per timestep (e.g., 126 for 2 hands)
            num_classes: Number of output classes (e.g., 40 for ASL)
        """
        self.model_path = model_path
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Force CPU for fair comparison
        self.device = torch.device('cpu')
        
        # Performance scaling factors (conservative estimates based on real-world testing)
        # Your M1 MacBook Air is VERY fast, so we need higher multipliers
        self.PI_ZERO_2W_SLOWDOWN = 20  # Pi Zero 2W is ~20x slower than M1 Mac
        self.PI_4_SLOWDOWN = 4  # Pi 4 is ~4x slower than M1 Mac
        self.PI_5_SLOWDOWN = 2.5  # Pi 5 is ~2.5x slower than M1 Mac
        self.JETSON_NANO_SPEEDUP = 0.8  # Jetson Nano (with GPU) might be slightly slower than M1
        
    def print_system_info(self):
        """Display system specifications"""
        print("="*70)
        print("SYSTEM INFORMATION (Your Laptop)")
        print("="*70)
        print(f"Platform: {platform.platform()}")
        print(f"Processor: {platform.processor()}")
        print(f"CPU Cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count(logical=True)} logical")
        print(f"Total RAM: {psutil.virtual_memory().total / (1024**3):.2f} GB")
        print(f"Available RAM: {psutil.virtual_memory().available / (1024**3):.2f} GB")
        print(f"Python Version: {platform.python_version()}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"Device: {self.device}")
        
        # Detect M1/M2 Mac
        if platform.processor() == 'arm' and 'macOS' in platform.platform():
            print("⚡ Detected: Apple Silicon (M1/M2/M3) - Very fast CPU!")
            print("   Note: Pi boards will be significantly slower")
        
        print("="*70)
        print()
        
    def load_model(self):
        """Load the model and measure memory"""
        print("Loading model...")
        start_mem = psutil.virtual_memory().used / (1024**2)
        
        try:
            # Create your MultiBranchTCN architecture
            self.model = MultiBranchTCN(
                input_dim=self.input_dim,
                num_classes=self.num_classes
            )
            
            # Load state dict
            state_dict = torch.load(self.model_path, map_location=self.device)
            
            # Handle different save formats
            if isinstance(state_dict, dict):
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                elif 'model_state_dict' in state_dict:
                    state_dict = state_dict['model_state_dict']
            
            self.model.load_state_dict(state_dict)
            self.model.eval()
            
            end_mem = psutil.virtual_memory().used / (1024**2)
            mem_used = end_mem - start_mem
            
            print(f"✓ Model loaded successfully")
            print(f"Memory used for model: {mem_used:.2f} MB")
            
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            try:
                model_size = os.path.getsize(self.model_path) / (1024**2)
                print(f"Model size on disk: {model_size:.2f} MB")
            except:
                print("Model size: Unable to determine")
            
            print(f"Total parameters: {total_params:,}")
            print(f"Trainable parameters: {trainable_params:,}")
            print()
            
            # Memory check for Pi Zero 2W
            print("💾 MEMORY ANALYSIS FOR PI ZERO 2W (512MB RAM):")
            estimated_runtime_mem = mem_used * 3.0  # Model + activations + overhead
            print(f"Estimated runtime memory needed: {estimated_runtime_mem:.2f} MB")
            available_pi_mem = 512 - 150  # OS uses ~150MB
            print(f"Available memory on Pi Zero 2W: ~{available_pi_mem} MB")
            
            if estimated_runtime_mem > available_pi_mem:
                print("❌ MODEL LIKELY TOO LARGE FOR PI ZERO 2W!")
                print(f"   Exceeds available memory by ~{estimated_runtime_mem - available_pi_mem:.0f} MB")
                print("   → Consider Pi 4 (4GB+) or model optimization")
            elif estimated_runtime_mem > available_pi_mem * 0.8:
                print("⚠️  MODEL WILL BE TIGHT ON PI ZERO 2W")
                print("   May work but could be unstable. Pi 4 recommended.")
            else:
                print("✓ Model should fit in Pi Zero 2W memory")
            print()
            
            return True
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def benchmark_inference(self, sequence_length=64, num_iterations=100, warmup_iterations=10):
        """Benchmark inference speed on laptop CPU"""
        print("="*70)
        print("INFERENCE BENCHMARK (LAPTOP CPU ONLY)")
        print("="*70)
        
        # Create dummy input - shape: (batch, features, sequence_length)
        dummy_input = torch.randn(1, self.input_dim, sequence_length)
        
        print(f"Input shape: {dummy_input.shape} (batch, features, sequence)")
        print(f"Input size: {dummy_input.nelement() * dummy_input.element_size() / 1024:.2f} KB")
        print()
        
        # Warmup
        print(f"Warming up ({warmup_iterations} iterations)...")
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = self.model(dummy_input)
        
        # Actual benchmark
        print(f"Running benchmark ({num_iterations} iterations)...")
        inference_times = []
        
        with torch.no_grad():
            for i in range(num_iterations):
                start_time = time.perf_counter()
                output = self.model(dummy_input)
                end_time = time.perf_counter()
                
                inference_times.append((end_time - start_time) * 1000)  # Convert to ms
                
                if (i + 1) % 20 == 0:
                    print(f"  Completed {i+1}/{num_iterations} iterations...")
        
        # Statistics
        inference_times = np.array(inference_times)
        avg_time = np.mean(inference_times)
        std_time = np.std(inference_times)
        min_time = np.min(inference_times)
        max_time = np.max(inference_times)
        p95_time = np.percentile(inference_times, 95)
        
        print()
        print("📊 LAPTOP RESULTS:")
        print(f"Average inference time: {avg_time:.2f} ms")
        print(f"Standard deviation: {std_time:.2f} ms")
        print(f"Min time: {min_time:.2f} ms")
        print(f"Max time: {max_time:.2f} ms")
        print(f"95th percentile: {p95_time:.2f} ms")
        print(f"Laptop FPS: {1000/avg_time:.2f}")
        print()
        
        return avg_time, inference_times
    
    def estimate_pi_performance(self, laptop_avg_time, target_fps=30):
        """Estimate performance on different hardware"""
        print("="*70)
        print("🔮 ESTIMATED PERFORMANCE ON DIFFERENT HARDWARE")
        print("="*70)
        
        # Estimates for different boards
        estimates = {
            "Raspberry Pi Zero 2W": {
                "time": laptop_avg_time * self.PI_ZERO_2W_SLOWDOWN,
                "ram": "512 MB",
                "price": "$15",
                "power": "~2-3W",
                "notes": "Ultra-compact, budget option"
            },
            "Raspberry Pi 4 (4GB)": {
                "time": laptop_avg_time * self.PI_4_SLOWDOWN,
                "ram": "4 GB",
                "price": "$55",
                "power": "~5W",
                "notes": "Good balance of cost/performance"
            },
            "Raspberry Pi 5 (8GB)": {
                "time": laptop_avg_time * self.PI_5_SLOWDOWN,
                "ram": "8 GB",
                "price": "$80",
                "power": "~5-8W",
                "notes": "Latest, fastest Pi board"
            },
            "NVIDIA Jetson Nano": {
                "time": laptop_avg_time * self.JETSON_NANO_SPEEDUP,
                "ram": "4 GB",
                "price": "$99-149",
                "power": "~5-10W",
                "notes": "GPU acceleration, best performance"
            }
        }
        
        frame_budget = 1000 / target_fps
        overhead = 25  # ms for camera capture, preprocessing, postprocessing on Pi
        
        print(f"Target: {target_fps} FPS (frame budget: {frame_budget:.1f} ms)")
        print(f"Estimated overhead: {overhead} ms (camera, preprocessing, TTS)")
        print()
        
        recommendations = []
        
        for board, specs in estimates.items():
            est_time = specs["time"]
            total_time = est_time + overhead
            est_fps = 1000 / total_time
            
            print(f"📱 {board}:")
            print(f"   Estimated inference time: {est_time:.1f} ms")
            print(f"   Total time per frame: {total_time:.1f} ms")
            print(f"   Estimated FPS: {est_fps:.1f}")
            print(f"   RAM: {specs['ram']} | Price: {specs['price']} | Power: {specs['power']}")
            print(f"   {specs['notes']}")
            
            if est_fps >= target_fps:
                print(f"   ✅ CAN achieve {target_fps} FPS - RECOMMENDED")
                recommendations.append((board, "RECOMMENDED", est_fps, specs))
            elif est_fps >= target_fps * 0.65:
                print(f"   ⚠️  BORDERLINE ({est_fps:.1f} FPS) - May work with optimizations")
                recommendations.append((board, "POSSIBLE", est_fps, specs))
            else:
                print(f"   ❌ TOO SLOW ({est_fps:.1f} FPS) - Not recommended for {target_fps} FPS")
                recommendations.append((board, "NOT RECOMMENDED", est_fps, specs))
            
            print()
        
        return recommendations
    
    def provide_recommendations(self, recommendations, laptop_avg_time):
        """Provide final hardware recommendations"""
        print("="*70)
        print("🎯 FINAL HARDWARE RECOMMENDATIONS")
        print("="*70)
        
        print("Based on your MultiBranchTCN model's requirements:\n")
        
        # Sort by performance
        suitable = [r for r in recommendations if r[1] == "RECOMMENDED"]
        possible = [r for r in recommendations if r[1] == "POSSIBLE"]
        not_rec = [r for r in recommendations if r[1] == "NOT RECOMMENDED"]
        
        if suitable:
            print("✅ RECOMMENDED HARDWARE (Will work well):")
            for board, status, fps, specs in suitable:
                print(f"   • {board}")
                print(f"     - Expected FPS: {fps:.1f}")
                print(f"     - Price: {specs['price']}")
                print(f"     - {specs['notes']}")
            print()
        
        if possible:
            print("⚠️  BORDERLINE OPTIONS (Might work with optimizations):")
            for board, status, fps, specs in possible:
                print(f"   • {board}")
                print(f"     - Expected FPS: {fps:.1f}")
                print(f"     - Price: {specs['price']}")
                print(f"     - May need: reduced frame rate or model optimization")
            print()
        
        if not_rec:
            print("❌ NOT RECOMMENDED (Too slow):")
            for board, status, fps, specs in not_rec:
                print(f"   • {board} - Only {fps:.1f} FPS")
            print()
        
        # Best value recommendation
        print("💰 BEST VALUE RECOMMENDATION:")
        if suitable:
            best = min(suitable, key=lambda x: float(x[3]['price'].replace('$','').split('-')[0]))
            print(f"   → {best[0]} at {best[3]['price']}")
            print(f"     Achieves {best[2]:.1f} FPS and offers the best price/performance ratio")
        elif possible:
            print("   → Consider optimization first, then upgrade to:")
            best = min(possible, key=lambda x: float(x[3]['price'].replace('$','').split('-')[0]))
            print(f"     {best[0]} at {best[3]['price']}")
        else:
            print("   → Your model needs significant optimization or a more powerful device")
        print()
        
        # Optimization suggestions
        print("="*70)
        print("💡 OPTIMIZATION STRATEGIES (If performance is borderline)")
        print("="*70)
        print()
        print("1. 🔧 Model Optimization (Can improve 2-4x):")
        print("   • Quantize to INT8: torch.quantization.quantize_dynamic(model)")
        print("   • Convert to ONNX Runtime: 1.5-2x faster inference")
        print("   • Reduce TCN channels: [128,128] → [64,64] or [96,96]")
        print("   • Prune the fully connected layers")
        print()
        print("2. 📹 Input Optimization (Can improve 1.5-3x):")
        print("   • Reduce sequence length: 64 frames → 32 or 48 frames")
        print("   • Lower camera resolution: 640x480 → 320x240")
        print("   • Skip frames: Process every 2nd or 3rd frame")
        print("   • Reduce input features if possible")
        print()
        print("3. ⚙️  System Optimization:")
        print("   • Use Raspberry Pi OS Lite (headless, no GUI)")
        print("   • Disable unnecessary services")
        print("   • Overclock CPU (RPi 4/5 can run 2.0-2.4 GHz)")
        print("   • Use efficient Python libraries (no debug mode)")
        print()
        print("4. 📊 Inference Optimization:")
        print("   • Use batch processing if detecting multiple gestures")
        print("   • Cache frequently predicted signs")
        print("   • Use TorchScript: torch.jit.script(model)")
        print()
        
    def model_complexity_analysis(self):
        """Analyze model complexity"""
        print("="*70)
        print("🔬 MODEL COMPLEXITY ANALYSIS")
        print("="*70)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        total_size = sum(p.nelement() * p.element_size() for p in self.model.parameters()) / (1024**2)
        
        print(f"Architecture: MultiBranchTCN")
        print(f"TCN Layers: 2 layers with 128 channels each")
        print(f"FC Network: 128 → 256 → 128 → {self.num_classes}")
        print(f"Input features: {self.input_dim}")
        print(f"Output classes: {self.num_classes}")
        print()
        print(f"Total parameters: {total_params:,}")
        print(f"Model size in memory: {total_size:.2f} MB")
        print()
        
        # Complexity assessment
        if total_params < 100_000:
            complexity = "VERY LIGHT ✓"
            advice = "Perfect for all edge devices including Pi Zero 2W"
        elif total_params < 500_000:
            complexity = "LIGHT ✓"
            advice = "Suitable for Pi 4/5, may work on Pi Zero 2W"
        elif total_params < 2_000_000:
            complexity = "MODERATE ⚠️"
            advice = "Best on Pi 4/5 or Jetson Nano"
        else:
            complexity = "HEAVY ❌"
            advice = "Requires Jetson Nano or cloud inference"
        
        print(f"Complexity Level: {complexity}")
        print(f"Recommendation: {advice}")
        print()
    
    def run_full_benchmark(self, sequence_length=64, target_fps=30):
        """Run complete benchmark suite"""
        self.print_system_info()
        
        if not self.load_model():
            print("❌ Failed to load model.")
            return
        
        self.model_complexity_analysis()
        laptop_avg_time, _ = self.benchmark_inference(sequence_length=sequence_length)
        recommendations = self.estimate_pi_performance(laptop_avg_time, target_fps)
        self.provide_recommendations(recommendations, laptop_avg_time)
        
        print("="*70)
        print("✨ BENCHMARK COMPLETE!")
        print("="*70)
        print("\n🎯 Next Steps:")
        print("   1. Review the hardware recommendations above")
        print("   2. Decide based on your budget and portability needs")
        print("   3. If buying new, consider Pi 4 (4GB) as best value")
        print("   4. For maximum performance, go with Jetson Nano")
        print("   5. Test optimizations if results are borderline")
        print()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║  MultiBranchTCN Benchmark for Raspberry Pi Zero 2W              ║
    ║  Testing your sign language recognition model                    ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # ========== CONFIGURE THESE PARAMETERS ==========
    MODEL_PATH = "/Users/pranjalupadhyay/Desktop/projects/angle/sign_model.pth"
    
    # Model architecture parameters (from your training code)
    INPUT_DIM = 149  # Modified to match sign_language_recognition_local.py features
    NUM_CLASSES = 40  # Number of sign language classes
    
    # Inference parameters
    SEQUENCE_LENGTH = 64  # Number of frames in sequence
    TARGET_FPS = 30  # Desired FPS (can try 15, 24, or 30)
    # ================================================
    
    print(f"Model path: {MODEL_PATH}")
    print(f"Input dimension: {INPUT_DIM} features")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Sequence length: {SEQUENCE_LENGTH} frames")
    print(f"Target FPS: {TARGET_FPS}")
    print()
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at '{MODEL_PATH}'")
        print("\n📝 Available files in directory:")
        directory = os.path.dirname(MODEL_PATH) or '.'
        for f in os.listdir(directory):
            if f.endswith(('.pth', '.pt')):
                print(f"   - {f}")
        exit(1)
    
    # Run benchmark
    benchmark = ModelBenchmark(
        model_path=MODEL_PATH,
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES
    )
    
    try:
        benchmark.run_full_benchmark(
            sequence_length=SEQUENCE_LENGTH,
            target_fps=TARGET_FPS
        )
    except Exception as e:
        print(f"\n❌ Error during benchmark: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 Common issues:")
        print("   - Check INPUT_DIM matches your training (126 for 2 hands)")
        print("   - Check NUM_CLASSES matches your dataset")
        print("   - Ensure model was saved correctly")