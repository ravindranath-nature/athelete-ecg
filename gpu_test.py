#!/usr/bin/env python3
"""
CUDA Installation Verification Script
Run this script to check if PyTorch can access CUDA properly.
"""

import torch
import sys

def check_cuda_installation():
    """Comprehensive CUDA installation check."""
    
    print("="*60)
    print("CUDA INSTALLATION VERIFICATION")
    print("="*60)
    
    # Basic PyTorch info
    print(f"PyTorch version: {torch.__version__}")
    print(f"Python version: {sys.version}")
    
    # CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"\nCUDA available: {cuda_available}")
    
    if not cuda_available:
        print("\n❌ CUDA is NOT available!")
        print("\nPossible solutions:")
        print("1. Install CUDA-enabled PyTorch:")
        print("   pip uninstall torch torchvision torchaudio")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        print("\n2. Or for CUDA 12.1:")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("\n3. Check if you have NVIDIA GPU and drivers installed")
        return False
    
    print("✅ CUDA is available!")
    
    # Detailed CUDA info
    print(f"\nCUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    # GPU details
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Multi-processors: {props.multi_processor_count}")
    
    # Test tensor operations on GPU
    print("\n" + "="*60)
    print("TESTING GPU OPERATIONS")
    print("="*60)
    
    try:
        # Create tensors on GPU
        device = torch.device("cuda:0")
        print(f"Using device: {device}")
        
        # Test basic operations
        x = torch.randn(1000, 1000).to(device)
        y = torch.randn(1000, 1000).to(device)
        
        print("✅ Created tensors on GPU successfully")
        
        # Matrix multiplication
        z = torch.mm(x, y)
        print("✅ Matrix multiplication on GPU successful")
        
        # Test memory allocation
        memory_allocated = torch.cuda.memory_allocated(device) / 1024**2
        print(f"GPU Memory allocated: {memory_allocated:.1f} MB")
        
        # Test model creation
        model = torch.nn.Linear(1000, 100).to(device)
        output = model(x)
        print("✅ Neural network operations on GPU successful")
        
        # Clear memory
        del x, y, z, model, output
        torch.cuda.empty_cache()
        
        print("\n🎉 All CUDA tests passed! Your setup is ready for GPU training.")
        return True
        
    except Exception as e:
        print(f"❌ GPU operation failed: {str(e)}")
        return False

def benchmark_gpu_vs_cpu():
    """Simple benchmark comparing GPU vs CPU performance."""
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark")
        return
    
    print("\n" + "="*60)
    print("GPU vs CPU BENCHMARK")
    print("="*60)
    
    import time
    
    # Test parameters
    size = 2000
    iterations = 5
    
    # CPU benchmark
    print("Testing CPU performance...")
    cpu_times = []
    for i in range(iterations):
        x_cpu = torch.randn(size, size)
        y_cpu = torch.randn(size, size)
        
        start_time = time.time()
        z_cpu = torch.mm(x_cpu, y_cpu)
        cpu_time = time.time() - start_time
        cpu_times.append(cpu_time)
        print(f"  Iteration {i+1}: {cpu_time:.4f}s")
    
    avg_cpu_time = sum(cpu_times) / len(cpu_times)
    
    # GPU benchmark
    print("\nTesting GPU performance...")
    device = torch.device("cuda:0")
    gpu_times = []
    
    # Warm up GPU
    x_gpu = torch.randn(size, size).to(device)
    y_gpu = torch.randn(size, size).to(device)
    torch.mm(x_gpu, y_gpu)
    torch.cuda.synchronize()
    
    for i in range(iterations):
        x_gpu = torch.randn(size, size).to(device)
        y_gpu = torch.randn(size, size).to(device)
        
        start_time = time.time()
        z_gpu = torch.mm(x_gpu, y_gpu)
        torch.cuda.synchronize()  # Wait for GPU to finish
        gpu_time = time.time() - start_time
        gpu_times.append(gpu_time)
        print(f"  Iteration {i+1}: {gpu_time:.4f}s")
    
    avg_gpu_time = sum(gpu_times) / len(gpu_times)
    
    # Results
    print(f"\nResults ({size}x{size} matrix multiplication):")
    print(f"Average CPU time: {avg_cpu_time:.4f}s")
    print(f"Average GPU time: {avg_gpu_time:.4f}s")
    print(f"Speedup: {avg_cpu_time/avg_gpu_time:.1f}x")
    
    if avg_gpu_time < avg_cpu_time:
        print("🚀 GPU is faster than CPU!")
    else:
        print("⚠️  GPU is slower than CPU (this might indicate an issue)")

if __name__ == "__main__":
    success = check_cuda_installation()
    
    if success:
        benchmark_gpu_vs_cpu()
    
    print("\n" + "="*60)
    print("Verification complete!")
    print("="*60)