import os
import sys
import time
import traceback

import torch

# 确保能 import 项目中的模块（在项目根运行该脚本）
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

def try_import():
    try:
        from net.model import MambaBlock, TransformerBlock
        return MambaBlock, TransformerBlock
    except Exception as e:
        print("import error:", e)
        traceback.print_exc()
        return None, None

def try_instantiate(cls, dim):
    if cls is None:
        return None
    # 尝试几种常见构造器签名
    attempts = [
        (dim,),
        (),
        (dim, None),
        (dim, None, 2.66),
        {"dim": dim},
        {"dim": dim, "num_heads": None},
    ]
    last_exc = None
    for a in attempts:
        try:
            if isinstance(a, dict):
                return cls(**a)
            else:
                return cls(*a)
        except Exception as e:
            last_exc = e
    print(f"Failed to instantiate {cls} with dim={dim}; last error: {last_exc}")
    return None

def test_block(block_cls, name, B=2, C=64, H=64, W=64, device=None):
    print("\n=== Testing:", name, "===\n")
    if block_cls is None:
        print(f"{name} not found, skipping.")
        return

    block = try_instantiate(block_cls, C)
    if block is None:
        print("Could not instantiate block; skip.")
        return

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    block = block.to(device)
    # set to train mode to ensure grads
    block.train()

    x = torch.randn(B, C, H, W, device=device, requires_grad=True)

    print("input shape:", x.shape)
    # count params
    n_params = sum(p.numel() for p in block.parameters())
    print("param count:", n_params)

    # measure forward/backward time and memory
    torch.cuda.empty_cache() if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    try:
        out = block(x)
    except TypeError:
        # try calling forward explicitly
        out = block.forward(x)
    t1 = time.perf_counter()

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated()
    else:
        peak_mem = None

    print("output type:", type(out))
    try:
        out_shape = out.shape
    except Exception:
        out_shape = None
    print("output shape:", out_shape)
    assert out_shape is None or out_shape == x.shape, f"output shape {out_shape} != input shape {x.shape}"

    # simple loss and backward
    loss = out.pow(2).mean()
    print("loss scalar:", float(loss.item()))

    opt = torch.optim.SGD(block.parameters(), lr=1e-3)
    opt.zero_grad()

    t2 = time.perf_counter()
    loss.backward()
    t3 = time.perf_counter()

    # grad checks
    total_params = 0
    zero_grad_count = 0
    none_grad_count = 0
    mean_grad_norm = 0.0
    grad_norms = []
    for p in block.parameters():
        total_params += 1
        if p.grad is None:
            none_grad_count += 1
        else:
            gn = p.grad.detach().norm().item()
            grad_norms.append(gn)
            if gn == 0:
                zero_grad_count += 1

    if grad_norms:
        mean_grad_norm = sum(grad_norms) / len(grad_norms)

    print("backward time: {:.4f}s, forward time: {:.4f}s".format(t3 - t2, t1 - t0))
    if peak_mem is not None:
        print("peak cuda memory (bytes):", peak_mem)
    print("total param tensors:", total_params,
          "| params with grad None:", none_grad_count,
          "| params with zero-norm grad:", zero_grad_count,
          "| mean grad norm (non-None):", mean_grad_norm)

    # one optimization step to ensure optimizer works
    opt.step()
    print("optimizer step OK")

if __name__ == "__main__":
    MambaBlock, TransformerBlock = try_import()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # You can reduce H/W or B if OOM
    test_block(TransformerBlock, "TransformerBlock", B=2, C=64, H=64, W=64, device=device)
    test_block(MambaBlock, "MambaBlock", B=2, C=64, H=64, W=64, device=device)

    print("\nDone. If any test failed, inspect the printed traceback/prints above.")