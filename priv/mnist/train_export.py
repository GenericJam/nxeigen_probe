"""
Train a tiny MNIST CNN, export weights + a few test images for the
NxEigen on-device smoke test.

Architecture (intentionally small and obvious so the Elixir hand-port is
mechanical):

    Input:   1x28x28 f32, normalised to [0, 1]
    conv1:   1 -> 8 channels, 3x3, padding=valid    -> 8x26x26
    relu
    pool1:   2x2 max pool, stride 2                  -> 8x13x13
    conv2:   8 -> 16 channels, 3x3, padding=valid    -> 16x11x11
    relu
    pool2:   2x2 max pool, stride 2                  -> 16x5x5
    flatten                                          -> 400
    fc:      400 -> 10

Output is raw logits; the Elixir side will softmax + argmax.

Layout on disk:

    priv/mnist/
      manifest.json     index of weights + test images
      weights.bin       one flat little-endian f32 blob, layer order = manifest order
      test_<i>.bin      28*28 f32, pre-normalised
"""
import json
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

OUT = Path(__file__).parent
DEVICE = "cpu"
EPOCHS = 3
BATCH = 128
LR = 1e-3


class MnistCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3)   # 1 -> 8
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3)  # 8 -> 16
        self.fc = nn.Linear(16 * 5 * 5, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = self.fc(x)
        return x


def train():
    # MNIST images are uint8 [0,255]; ToTensor scales to [0,1]. Mean/std
    # normalisation is intentionally OMITTED so the on-device preprocessor
    # is just "divide by 255".
    tf = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(OUT / "data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(OUT / "data", train=False, download=True, transform=tf)

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=512)

    model = MnistCnn().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total = 0
        correct = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
        train_acc = correct / total

        model.eval()
        with torch.no_grad():
            total = 0
            correct = 0
            for x, y in test_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)
        test_acc = correct / total
        print(f"epoch {epoch + 1}: train={train_acc:.4f} test={test_acc:.4f}")

    return model, test_ds


def export(model, test_ds):
    layers = [
        ("conv1.weight", model.conv1.weight),
        ("conv1.bias", model.conv1.bias),
        ("conv2.weight", model.conv2.weight),
        ("conv2.bias", model.conv2.bias),
        ("fc.weight", model.fc.weight),
        ("fc.bias", model.fc.bias),
    ]

    weights_path = OUT / "weights.bin"
    manifest = {"layers": [], "test_images": []}
    offset = 0
    with open(weights_path, "wb") as f:
        for name, tensor in layers:
            data = tensor.detach().cpu().contiguous().float().numpy()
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

    print(f"weights: {offset / 1024:.1f} KB total ({len(layers)} tensors)")

    # Pick the first 5 test images from each different label so the
    # demo button can cycle through and we visually see varied digits.
    chosen = {}
    for img, label in test_ds:
        if label in chosen:
            continue
        chosen[label] = img.squeeze(0).numpy()  # 28x28 f32 already in [0, 1]
        if len(chosen) == 5:
            break

    for label in sorted(chosen):
        arr = chosen[label]
        path = OUT / f"test_{label}.bin"
        path.write_bytes(arr.astype("float32").tobytes())
        # Also dump expected: predict it now with the trained model so
        # the on-device assertion is "got the same answer Python got",
        # not "got the right label" (training noise can flip a digit).
        with torch.no_grad():
            logits = model(torch.from_numpy(arr).unsqueeze(0).unsqueeze(0))
            pred = int(logits.argmax(1).item())
            probs = F.softmax(logits, dim=1)[0].tolist()
        manifest["test_images"].append(
            {
                "true_label": int(label),
                "predicted": pred,
                "logits_top": [round(p, 4) for p in probs],
                "file": path.name,
            }
        )
        print(f"  test_{label}.bin: true={label} predicted={pred}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote manifest.json with {len(layers)} layers, {len(chosen)} test images")


def main():
    model, test_ds = train()
    export(model, test_ds)


if __name__ == "__main__":
    main()
