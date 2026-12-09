import os
import sys
from pathlib import Path
import torch

# Prevent Python bytecode generation in third_party
sys.dont_write_bytecode = True

# Add project root and spoter path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.train_pose import setup_spoter_environment

def test_spoter_patch_equivalence():
    setup_spoter_environment()
    import spoter.spoter_model as sm

    torch.manual_seed(42)
    layer = sm.SPOTERTransformerDecoderLayer(
        d_model=108, nhead=9, dim_feedforward=2048, dropout=0.1, activation="relu"
    )
    layer.eval()

    tgt = torch.randn(1, 1, 108)
    memory = torch.randn(50, 1, 108)

    # 1. Patched layer outputs (direct call and with PyTorch 2.x TransformerDecoder kwargs)
    out_direct = layer(tgt, memory)
    out_kwargs = layer(tgt, memory, tgt_is_causal=False, memory_is_causal=False)

    # 2. Manual mathematical execution of SPOTER decoder layer formula
    with torch.no_grad():
        t = tgt + layer.dropout1(tgt)
        t = layer.norm1(t)
        t2 = layer.multihead_attn(t, memory, memory)[0]
        t = t + layer.dropout2(t2)
        t = layer.norm2(t)
        t2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(t))))
        t = t + layer.dropout3(t2)
        expected = layer.norm3(t)

    diff_direct = (out_direct - expected).abs().max().item()
    diff_kwargs = (out_kwargs - expected).abs().max().item()

    print(f"Max diff (direct): {diff_direct:.2e}")
    print(f"Max diff (with PyTorch 2.x kwargs): {diff_kwargs:.2e}")

    assert diff_direct < 1e-5, f"Direct diff too large: {diff_direct}"
    assert diff_kwargs < 1e-5, f"Kwargs diff too large: {diff_kwargs}"
    print("Test passed: SPOTER patch is mathematically identical to manual forward implementation.")

if __name__ == "__main__":
    test_spoter_patch_equivalence()
