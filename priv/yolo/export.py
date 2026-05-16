"""
Export YOLOv8n weights for the Elixir-side hand-port:

  - Fuse every Conv-BN pair into a single Conv with bias (saves ~40%
    of state-dict tensors and removes one runtime op per block).
  - Walk the model in declaration order, emit a flat little-endian f32
    blob + JSON manifest mirroring the MNIST format.
  - Also dump per-layer reference activations for a fixed input image,
    so the Elixir port can checkpoint against them block-by-block as
    we add layers.

Output layout:

    priv/yolo/
      manifest.json    {layers: [{name, offset, shape}], reference: {layer_idx → output_path}}
      weights.bin      flat f32, fused conv weights + biases in declaration order
      input.bin        1x3x640x640 f32, the test input
      ref_<i>.bin      reference output of top-level layer i, flat f32
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from ultralytics import YOLO

OUT = Path(__file__).parent
WEIGHTS_PT = OUT / "yolov8n.pt"

model = YOLO(str(WEIGHTS_PT))
nn_model = model.model
nn_model.eval()


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Standard inference-time BN folding: returns (fused_weight, fused_bias)."""
    w = conv.weight  # (out, in, kh, kw)
    if conv.bias is None:
        b = torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
    else:
        b = conv.bias

    eps = bn.eps
    gamma = bn.weight  # (out,)
    beta = bn.bias  # (out,)
    mean = bn.running_mean  # (out,)
    var = bn.running_var  # (out,)

    scale = gamma / torch.sqrt(var + eps)  # (out,)
    fused_w = w * scale.reshape(-1, 1, 1, 1)
    fused_b = (b - mean) * scale + beta
    return fused_w.detach().cpu().contiguous().float(), fused_b.detach().cpu().contiguous().float()


# Walk the model and collect every Conv (with optional BN sibling) we'd
# encounter at inference time. Ultralytics' Conv module wraps a Conv2d
# (.conv) + BN (.bn) + SiLU (.act). The Detect head's final 1x1 convs
# have no BN — those need to be exported as plain (weight, bias).
def collect_tensors():
    """Yields (full_name, weight_or_bias_tensor) in walk order."""

    def emit_conv(prefix: str, mod):
        # `mod` may be:
        #   - ultralytics.nn.modules.conv.Conv (has .conv + .bn)
        #   - bare nn.Conv2d (Detect head's cv2.*.2 / cv3.*.2)
        if hasattr(mod, "conv") and hasattr(mod, "bn"):
            w, b = fuse_conv_bn(mod.conv, mod.bn)
            yield f"{prefix}.weight", w
            yield f"{prefix}.bias", b
        elif isinstance(mod, nn.Conv2d):
            yield f"{prefix}.weight", mod.weight.detach().cpu().contiguous().float()
            if mod.bias is not None:
                yield f"{prefix}.bias", mod.bias.detach().cpu().contiguous().float()
        elif hasattr(mod, "named_children"):
            for child_name, child in mod.named_children():
                yield from emit_conv(f"{prefix}.{child_name}", child)

    for top_idx, layer in enumerate(nn_model.model):
        prefix = f"m{top_idx}"
        # Detect head has DFL inside which we treat specially below; for
        # everything else, recursive walk.
        yield from emit_conv(prefix, layer)


# Dummy input — for now zeros. We'll override with a real image and
# capture per-layer reference activations.
input_tensor = torch.zeros(1, 3, 640, 640)

# Try to pre-decode bus.jpg (Ultralytics' canonical test image) at 640x640.
# Falls back to zeros if PIL can't open it (offline) — the architecture
# is the point right now, real images come later.
sample = OUT / "bus.jpg"
if not sample.exists():
    # Ultralytics ships bus.jpg in its package data directory.
    import ultralytics

    src = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    if src.exists():
        img = Image.open(src).convert("RGB").resize((640, 640))
        img.save(sample)

if sample.exists():
    img = Image.open(sample).convert("RGB").resize((640, 640))
    arr = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(640, 640, 3)
    arr = arr.permute(2, 0, 1).unsqueeze(0) / 255.0  # 1x3x640x640
    input_tensor = arr.contiguous()
    print(f"using {sample.name} as test input")
else:
    print("no test image — using zeros")

# Capture per-layer activations.
ref_outputs = {}


def make_hook(idx):
    def hook(_m, _i, output):
        if isinstance(output, torch.Tensor):
            ref_outputs[idx] = output.detach().cpu().contiguous().float()

    return hook


hooks = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(nn_model.model)]
with torch.no_grad():
    final_output = nn_model(input_tensor)
for h in hooks:
    h.remove()

# ── Write the input + per-layer reference outputs ───────────────────────
input_bin = OUT / "input.bin"
input_bin.write_bytes(input_tensor.numpy().tobytes())
print(f"input.bin: {input_tensor.shape} ({input_bin.stat().st_size / 1024:.1f} KB)")

# Reference activations: dump only those that are tensors (Concat/Detect
# can return non-tensor things). The size adds up — we keep this opt-in
# behind a flag if it gets unwieldy. ~40 MB total at the largest stages.
ref_files = {}
for idx, t in ref_outputs.items():
    rf = OUT / f"ref_{idx:02d}.bin"
    rf.write_bytes(t.numpy().tobytes())
    ref_files[idx] = {
        "file": rf.name,
        "shape": list(t.shape),
        "size_bytes": rf.stat().st_size,
    }

# ── Write the fused weights blob ────────────────────────────────────────
weights_bin = OUT / "weights.bin"
manifest = {"layers": [], "reference": ref_files, "input": "input.bin"}
offset = 0

with open(weights_bin, "wb") as f:
    for name, tensor in collect_tensors():
        data = tensor.numpy()
        raw = data.tobytes()
        f.write(raw)
        manifest["layers"].append(
            {
                "name": name,
                "offset": offset,
                "shape": list(data.shape),
                "dtype": "f32",
                "size_bytes": len(raw),
            }
        )
        offset += len(raw)

print(f"weights.bin: {offset / 1024 / 1024:.2f} MB ({len(manifest['layers'])} fused tensors)")

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"wrote manifest.json")
print(f"  reference layers captured: {len(ref_files)}")
print(f"  layers in walk order: {len(manifest['layers'])}")

# Quick sanity print: first 10 + last 5 layer names so we can eyeball
# the order matches the architecture inventory.
print("\nfirst 10 layer names:")
for layer in manifest["layers"][:10]:
    print(f"  {layer['name']:<40} {layer['shape']}")
print("\nlast 5 layer names:")
for layer in manifest["layers"][-5:]:
    print(f"  {layer['name']:<40} {layer['shape']}")
