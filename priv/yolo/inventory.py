"""
Concrete inventory of YOLOv8n: every layer, every weight tensor.

Produces:
  - architecture.txt — flat list of layers (i, type, args, output shape, params)
  - state_dict.txt   — every weight tensor (name, shape, dtype, num elements)
  - summary at the end (layer counts by type, total params)

Run once to plan the Elixir port. Output is large but human-readable.
"""

from pathlib import Path

import torch
from ultralytics import YOLO

OUT = Path(__file__).parent
WEIGHTS = OUT / "yolov8n.pt"

# Ultralytics auto-downloads if missing.
model = YOLO(str(WEIGHTS))
nn_model = model.model  # underlying torch.nn.Module
nn_model.eval()

# ── Architecture: walk the .yaml-driven layer list ──────────────────────
arch_lines = []
arch_lines.append(f"YOLOv8n — full layer inventory")
arch_lines.append(f"Source: {WEIGHTS}")
arch_lines.append(f"Total params: {sum(p.numel() for p in nn_model.parameters()):,}")
arch_lines.append("")

# Run a forward pass with hooks so we capture the actual output shapes
# of each top-level layer (not just declared ones).
shapes = {}


def make_hook(idx, name):
    def hook(_module, _inputs, output):
        if isinstance(output, torch.Tensor):
            shapes[idx] = tuple(output.shape)
        elif isinstance(output, (list, tuple)):
            shapes[idx] = [
                tuple(o.shape) if isinstance(o, torch.Tensor) else type(o).__name__
                for o in output
            ]
        else:
            shapes[idx] = type(output).__name__

    return hook


# nn_model.model is the Sequential of top-level YOLOv8 layers per the yaml.
top_layers = nn_model.model
handles = [layer.register_forward_hook(make_hook(i, layer)) for i, layer in enumerate(top_layers)]
with torch.no_grad():
    nn_model(torch.zeros(1, 3, 640, 640))
for h in handles:
    h.remove()

arch_lines.append("Layer  | Type                | Params      | Output shape")
arch_lines.append("-" * 80)
for i, layer in enumerate(top_layers):
    n_params = sum(p.numel() for p in layer.parameters())
    out_shape = shapes.get(i, "?")
    arch_lines.append(f"{i:>3}    | {layer.__class__.__name__:<20}| {n_params:>10,}  | {out_shape}")

# ── State dict: every weight tensor ─────────────────────────────────────
sd_lines = []
sd_lines.append("YOLOv8n state_dict (post-fuse=False to keep BN visible)")
sd_lines.append("")
total_elems = 0
total_bytes = 0
for name, t in nn_model.state_dict().items():
    n = t.numel()
    b = n * 4  # f32
    total_elems += n
    total_bytes += b
    sd_lines.append(f"{name:<60} {str(tuple(t.shape)):<25} {t.dtype} {n:>10,}")

sd_lines.append("")
sd_lines.append(f"total tensors: {len(nn_model.state_dict())}")
sd_lines.append(f"total elements: {total_elems:,}")
sd_lines.append(f"total bytes f32: {total_bytes:,} ({total_bytes / 1024 / 1024:.2f} MB)")

# ── Type breakdown ──────────────────────────────────────────────────────
from collections import Counter

type_counts = Counter(layer.__class__.__name__ for layer in top_layers)
breakdown = []
breakdown.append("Top-level layer breakdown:")
for cls, n in sorted(type_counts.items(), key=lambda x: -x[1]):
    breakdown.append(f"  {cls:<20} {n}")

# ── Write outputs ───────────────────────────────────────────────────────
(OUT / "architecture.txt").write_text("\n".join(arch_lines + [""] + breakdown))
(OUT / "state_dict.txt").write_text("\n".join(sd_lines))

# Print key facts to stdout.
print("\n".join(arch_lines))
print()
print("\n".join(breakdown))
print()
print(f"state dict: {len(nn_model.state_dict())} tensors, "
      f"{total_elems:,} elements, {total_bytes / 1024 / 1024:.2f} MB")
print(f"\nDetails written to architecture.txt and state_dict.txt")
