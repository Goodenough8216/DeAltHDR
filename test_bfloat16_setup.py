#!/usr/bin/env python3
"""
Quick test script to verify bfloat16 setup is correct
"""

import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("Testing bfloat16 setup for DeAltHDR")
print("=" * 60)

# 1. Check PyTorch version
print(f"\n1. PyTorch version: {torch.__version__}")

# 2. Check CUDA availability
print(f"\n2. CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   CUDA version: {torch.version.cuda}")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
# 3. Check bfloat16 support
print(f"\n3. BFloat16 support:")
print(f"   torch.bfloat16 available: {hasattr(torch, 'bfloat16')}")
if torch.cuda.is_available():
    # Test bfloat16 tensor creation
    try:
        test_tensor = torch.randn(2, 2, dtype=torch.bfloat16, device='cuda')
        print(f"   BFloat16 tensor on GPU: ✅ Success")
    except Exception as e:
        print(f"   BFloat16 tensor on GPU: ❌ Failed - {e}")

# 4. Check TF32 settings
print(f"\n4. TF32 settings (should be False for 'true FP32'):")
print(f"   cuda.matmul.allow_tf32: {torch.backends.cuda.matmul.allow_tf32}")
print(f"   cudnn.allow_tf32: {torch.backends.cudnn.allow_tf32}")

# 5. Try importing the model
print(f"\n5. Model import test:")
try:
    from basicsr.models.dealthdr_model import DeAltHDRModel
    print("   ✅ DeAltHDRModel imported successfully")
    
    # Check if scaler attribute exists
    import inspect
    source = inspect.getsource(DeAltHDRModel.__init__)
    if 'self.scaler' in source:
        print("   ⚠️  Warning: self.scaler still exists in code")
    else:
        print("   ✅ No self.scaler found (correct for bfloat16)")
        
    if 'bfloat16' in source:
        print("   ✅ bfloat16 found in code")
    else:
        print("   ❌ bfloat16 not found in code")
        
    if 'torch.autocast' in source:
        print("   ✅ torch.autocast found in code")
    else:
        print("   ❌ torch.autocast not found in code")
        
except Exception as e:
    print(f"   ❌ Failed to import model: {e}")

# 6. Test autocast context
print(f"\n6. Autocast test:")
try:
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        x = torch.randn(10, 10, device='cuda')
        y = x @ x.T
    print(f"   ✅ Autocast context works")
except Exception as e:
    print(f"   ❌ Autocast failed: {e}")

# 7. Summary
print(f"\n" + "=" * 60)
print("Summary:")
print("=" * 60)
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    if 'A6000' in gpu_name or 'A100' in gpu_name or 'RTX 30' in gpu_name or 'RTX 40' in gpu_name:
        print(f"✅ GPU {gpu_name} supports bfloat16")
    else:
        print(f"⚠️  GPU {gpu_name} may not support bfloat16")
print("\nSetup complete! You can now run training with:")
print("  python train_dealthdr.py -opt options/DeAltHDR.yml")
print("=" * 60)
