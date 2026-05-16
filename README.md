# nxeigen_probe

A [Mob](https://github.com/GenericJam/mob) app that probes "can Elixir
do GPU machine learning on a phone?", with YOLOv8n live object
detection as the headline workload.

If you came here from [NxVulkan](https://github.com/GenericJam/nx_vulkan)
docs: **this is the reference integration**. Look at
[`lib/nxeigen_probe/live_yolo_screen.ex`](lib/nxeigen_probe/live_yolo_screen.ex),
[`lib/nxeigen_probe/yolo.ex`](lib/nxeigen_probe/yolo.ex),
[`mob.exs`](mob.exs.template), and the
[`native/nx_vulkan_nif`](native/) symlink for the working pattern.

## What it does

* **Live camera preview** with bounding boxes overlaid on detected
  objects, full-screen.
* **Inference is real** — runs YOLOv8n forward pass on-device, on the
  GPU, returning the same detections as the reference PyTorch model
  (well, within FP16 quantisation noise).
* **Cross-platform** — iPhone uses [EMLX](https://github.com/elixir-nx/emlx)
  (Apple MLX, hits the Neural Engine), Android uses
  [NxVulkan](https://github.com/GenericJam/nx_vulkan) (Vulkan compute
  shaders, hits the GPU). Same `Nx.Backend` interface, same Elixir
  code, different silicon.

## The name (and the journey)

This started as "nxeigen_probe" because the first attempt at Nx-on-
mobile used [NxEigen](https://hex.pm/packages/nx_eigen) — Eigen
linear algebra wrapped as an Nx backend. That got far enough to prove
that Nx + Mob could load a model and run a forward pass on-device,
but Eigen is CPU-only, and we kept hitting the same conclusion:
"this would all be much better on the GPU."

So the project pivoted twice without ever getting renamed:

| Phase | Backend | What we learned |
|---|---|---|
| Phase 1 | NxEigen (CPU, Eigen) | Forward pass works on iOS + Android, but it's seconds-per-frame on tensors that should take milliseconds. CPU is the wrong choice for inference of this size. |
| Phase 2 (iOS) | EMLX (Apple MLX) | Already existed, drops in cleanly. Hits the Neural Engine, multi-FPS YOLO. The iOS story is "done." |
| Phase 3 (Android) | NxVulkan (Vulkan compute) | Built from scratch — Apple has MLX, there was no equivalent for non-Apple mobile GPUs. Now at ~3.9s per YOLO inference on a budget Moto phone (IMG PowerVR BXM-8-256). |

The project name still says "nxeigen" because it's a research repo
and renaming it costs more than the historical fidelity is worth.
NxEigen still appears in mix.exs as a dependency — `lib/nxeigen_probe/
mnist.ex` (a tiny CNN proof point) runs on it for comparison.

## Layout

```
lib/nxeigen_probe/
  app.ex                  - Mob app entry, navigation, on_start
  live_yolo_screen.ex     - the main screen: camera + boxes
  yolo.ex                 - YOLOv8n hand-port (no external Axon dep)
  mnist.ex                - tiny CNN, an NxEigen leftover from Phase 1
  probe_screen.ex         - manual probe screen for tinkering
  *_screen.ex             - misc demo screens (dice, audio, webview)

priv/yolo/                - exported PyTorch weights + manifest +
                            reference tensors used for per-layer
                            verification against the ground truth
                            CPU forward
priv/yolo/bus.jpg         - the classic YOLO test image
priv/yolo/_refs/          - intermediate-layer reference tensors

native/nx_vulkan_nif      - symlink to NxVulkan's rustler crate
                            (for mob_dev's static-NIF discovery)
android/ios/              - standard Mob app shells
```

## Running it

You need a working [Mob](https://github.com/GenericJam/mob) setup:

```bash
mix mob.doctor       # diagnoses the local toolchain
```

Copy `mob.exs.template` to `mob.exs` and update the paths to your
local mob + Elixir installs. The `mob.exs` file is in `.gitignore`
because it contains machine-specific paths.

Then for Android:

```bash
mix deps.get
# First-time symlink (NxVulkan's native crate has to be under
# this app's native/ directory for mob_dev's static-NIF table):
ln -s "$(mix deps.path)/nx_vulkan/native/nx_vulkan_nif" native/nx_vulkan_nif
# Grant CAMERA permission on the device (one-time):
adb -s <serial> shell pm grant com.example.nxeigen_probe android.permission.CAMERA
# Build + push + launch:
mix mob.deploy --native --android --device <serial>
```

For iOS, replace the symlink step (EMLX downloads its own libmlx)
and `--android --device <serial>` with `--ios`.

## Live YOLO

The flow in `live_yolo_screen.ex`:

```
Mob.Permissions.request(:camera)
  → on grant: Mob.Camera.start_preview + start_frame_stream(rgb_f32)
  → handle_info({:camera, :frame, %{bytes:, width:, height:, ...}}, ...)
    → drain mailbox to the latest frame
    → Nx.from_binary(bytes, :f32, backend: backend)
    → Nx.reshape({1, h, w, 3}) |> Nx.transpose(axes: [0, 3, 1, 2])
    → NxeigenProbe.Yolo.forward(input, params)
    → NxeigenProbe.Yolo.extract_detections(output, ...)
    → Mob.Canvas.rect/text overlay
```

Throttle defaults: iOS 100 ms (10 Hz, EMLX-ANE can keep up),
Android 1000 ms (1 Hz, NxVulkan budget GPU runs at ~0.25 fps so
faster delivery would just stack up dropped frames).

## Status / numbers

* **iPhone via EMLX** — multi-FPS, looks live, real-time-ish.
* **Moto G Power 5G (2024), IMG PowerVR BXM-8-256, via NxVulkan** —
  ~3.9s end-to-end (forward + NMS), ~5–6s in the live-camera path
  (extra Kotlin YUV→RGB conversion). See
  [NxVulkan's docs/perf.md](https://github.com/GenericJam/nx_vulkan/blob/main/docs/perf.md)
  for the per-optimization breakdown.

Flagship Android estimates (untested at time of writing): a Pixel 9
Pro or Snapdragon 8 Gen 3 device running the same code is expected
to land in the 0.5–1s range based on raw FLOPS + memory bandwidth
multiples vs the BXM-8-256.

## Why this exists

Two reasons:

1. **It's a forcing function** for [Mob](https://github.com/GenericJam/mob).
   Every wall we hit (the rustler-on-Android decode bug, the
   Android camera frame stream NIF stub, the FP16 alloc round-trip
   for non-f32 results) became an upstream improvement. Real apps
   find real gaps in the framework.

2. **It demonstrates that cross-platform Elixir-on-mobile GPU is
   a real thing**, not just iOS-and-handwave-Android. NxVulkan
   exists because the demo needed it; the demo exists to prove
   NxVulkan + Mob + Nx hangs together end-to-end.

## License

Apache 2.0.
