"""What can this machine train with?  python -m tinymoe.lm.gpucheck"""
from __future__ import annotations

import time

import torch


def main() -> int:
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("CUDA is NOT available. Most likely the CPU build of PyTorch is installed; run setup.ps1 again.")
        return 1
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {p.name}, compute capability {p.major}.{p.minor}, VRAM {total / 2**30:.1f} GB, free {free / 2**30:.1f} GB")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(2, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("memory-efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)):
        try:
            with sdpa_kernel(be):
                torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            print(f"attention kernel {name}: works")
        except Exception as e:
            print(f"attention kernel {name}: not available ({type(e).__name__})")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        a @ a
    torch.cuda.synchronize()
    print(f"bf16 matmul: {50 * 2 * 4096**3 / (time.perf_counter() - t) / 1e12:.1f} TFLOPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
