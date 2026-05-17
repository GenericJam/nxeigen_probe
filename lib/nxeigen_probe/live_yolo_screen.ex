defmodule NxeigenProbe.LiveYoloScreen do
  @moduledoc """
  Live camera → YOLOv8n inference → bounding-box overlay loop.

  Camera frames arrive as `{:camera, :frame, %{bytes, width, height,
  format, ...}}` messages from `Mob.Camera.start_frame_stream/2`. Each
  frame goes straight to NxEigen → EMLX (Metal GPU on iPhone) for
  forward + NMS. Detected boxes are rendered on top of the live preview
  via `Mob.Canvas.rect/5` + `text/4`.

  YOLOv8n weights load once at mount and stay on the EMLX backend so
  every frame reuses the same param tensors (no per-frame copy across
  backends).
  """
  use Mob.Screen

  require Logger

  @model_w 640
  @model_h 640

  # iPhone: EMLX hits the Apple Neural Engine via MLX, ~30ms / frame
  # so 10 Hz capture is fine. Android: NxVulkan compute on whatever
  # GPU the device has; ~4s/frame on the BXM-8-256, so we throttle
  # the camera way down to keep the mailbox empty between inferences.
  defp platform_config do
    case :mob_nif.platform() do
      :ios ->
        %{backend: {EMLX.Backend, device: :gpu}, throttle_ms: 100}

      :android ->
        %{backend: NxVulkan.Backend, throttle_ms: 1000}

      other ->
        Logger.warning("[live_yolo] unknown platform #{inspect(other)} — defaulting to Vulkan")
        %{backend: NxVulkan.Backend, throttle_ms: 1000}
    end
  end

  def mount(_params, _session, socket) do
    cfg = platform_config()

    # Pre-load YOLO params on the GPU backend so the first frame's
    # forward pass doesn't pay weight-upload latency.
    {params, _manifest} =
      try do
        Nx.global_default_backend(cfg.backend)
        NxeigenProbe.Yolo.load(backend: cfg.backend)
      rescue
        e ->
          Logger.error("[live_yolo] failed to load YOLO params: #{Exception.message(e)}")
          {%{}, %{}}
      end

    socket =
      socket
      |> Mob.Socket.assign(:backend, cfg.backend)
      |> Mob.Socket.assign(:throttle_ms, cfg.throttle_ms)
      |> Mob.Socket.assign(:params, params)
      |> Mob.Socket.assign(:detections, [])
      |> Mob.Socket.assign(:fps, 0.0)
      |> Mob.Socket.assign(:last_inference_ms, 0)
      |> Mob.Socket.assign(:frame_count, 0)
      |> Mob.Socket.assign(:dropped_total, 0)
      |> Mob.Socket.assign(:fps_window_start_ms, now_ms())
      |> Mob.Socket.assign(:fps_window_frames, 0)
      |> Mob.Socket.assign(:camera_started, false)
      |> Mob.Permissions.request(:camera)

    {:ok, socket}
  end

  # Camera permission flow: we requested in mount and only start the
  # preview + frame stream once the user grants. On iOS this fires
  # almost immediately because the permission is usually already
  # cached; on Android the system dialog pops up the first time.
  def render(assigns) do
    %{
      detections: detections,
      fps: fps,
      last_inference_ms: ms,
      frame_count: count,
      dropped_total: dropped
    } = assigns

    overlay_ops = detection_overlay(detections)

    status =
      "fps: #{:erlang.float_to_binary(fps, decimals: 1)}  •  inference: #{ms}ms  •  " <>
        "frames: #{count}  •  dropped: #{dropped}  •  detections: #{length(detections)}"

    # 360 dp square fits every phone we care about (narrowest common Android
    # is ~360 dp). Forcing both dims equal makes the camera preview's center
    # crop (PreviewView FILL_CENTER) match the model's square center crop —
    # bboxes drawn in 640-space line up on the visible image.
    ~MOB"""
    <Column background={:background} fill_width={true} fill_height={true}>
      <Box width={360} height={360} background={:surface}>
        <CameraPreview facing="back" />
        <Canvas width={@model_w} height={@model_h} draw={overlay_ops} />
      </Box>
      <Spacer size={8} />
      <Text text={status} text_size={:sm} text_color={:on_surface} padding={:space_sm} />
    </Column>
    """
  end

  # Camera permission flow: we requested in mount and only start the
  # preview + frame stream once the user grants. On iOS this fires
  # almost immediately because the permission is usually already
  # cached; on Android the system dialog pops up the first time.
  def handle_info({:permission, :camera, :granted}, socket) do
    {:noreply, start_camera(socket)}
  end

  def handle_info({:permission, :camera, :denied}, socket) do
    Logger.error("[live_yolo] camera permission denied — no live feed")
    {:noreply, socket}
  end

  def handle_info({:camera, :frame, frame}, socket) do
    # Drain any later camera frames sitting in the mailbox. With ~4s
    # inference on Android and even 1 Hz delivery this only matters on
    # the boundaries, but on iOS at 10 Hz it keeps us on the freshest
    # frame instead of working through stale ones.
    {frame, extra_dropped} = drain_to_latest_frame(frame, 0)

    %{bytes: bytes, width: w, height: h, dropped: dropped, timestamp_ms: _ts} = frame

    {detections, inference_ms} =
      run_yolo(socket.assigns.params, socket.assigns.backend, bytes, w, h)

    {fps, window_start, window_frames} =
      tick_fps(socket.assigns.fps_window_start_ms, socket.assigns.fps_window_frames)

    {:noreply,
     socket
     |> Mob.Socket.assign(:detections, detections)
     |> Mob.Socket.assign(:last_inference_ms, inference_ms)
     |> Mob.Socket.assign(:frame_count, socket.assigns.frame_count + 1)
     |> Mob.Socket.assign(:dropped_total, socket.assigns.dropped_total + dropped + extra_dropped)
     |> Mob.Socket.assign(:fps, fps)
     |> Mob.Socket.assign(:fps_window_start_ms, window_start)
     |> Mob.Socket.assign(:fps_window_frames, window_frames)}
  end

  def handle_info(_msg, socket), do: {:noreply, socket}

  # Pop additional {:camera, :frame, _} messages from the mailbox and
  # return only the newest one. Anything we skip is counted as a drop
  # (so the on-screen "dropped" total reflects BEAM-side queue trimming
  # too, not just native-side OS drops).
  defp drain_to_latest_frame(current, extra) do
    receive do
      {:camera, :frame, newer} -> drain_to_latest_frame(newer, extra + 1)
    after
      0 -> {current, extra}
    end
  end

  defp start_camera(%{assigns: %{camera_started: true}} = socket), do: socket

  defp start_camera(socket) do
    socket
    |> Mob.Camera.start_preview(facing: :back)
    |> Mob.Camera.start_frame_stream(
      width: @model_w,
      height: @model_h,
      format: :rgb_f32,
      facing: :back,
      throttle_ms: socket.assigns.throttle_ms
    )
    |> Mob.Socket.assign(:camera_started, true)
  end

  # ── YOLO call ──────────────────────────────────────────────────────────

  defp run_yolo(params, _backend, _bytes, _w, _h) when map_size(params) == 0 do
    Logger.warning("[live_yolo] running without YOLO params (mount failed?)")
    {[], 0}
  end

  defp run_yolo(params, backend, bytes, w, h) do
    try do
      t0 = System.monotonic_time(:millisecond)

      # Camera frames arrive as interleaved RGB f32 in [0, 1]. The model
      # wants NCHW {1, 3, H, W} on the same backend as the weights.
      input =
        Nx.from_binary(bytes, :f32, backend: backend)
        |> Nx.reshape({1, h, w, 3})
        |> Nx.transpose(axes: [0, 3, 1, 2])

      output = NxeigenProbe.Yolo.forward(input, params)
      # Aggressively low threshold while we're verifying live inference —
      # YOLOv8n on a small camera frame in indoor lighting often peaks
      # below the 0.25 default for everything but obvious objects.
      detections =
        NxeigenProbe.Yolo.extract_detections(output, conf_threshold: 0.25)
        |> Enum.take(20)

      ms = System.monotonic_time(:millisecond) - t0

      {detections, ms}
    rescue
      e ->
        Logger.error("[live_yolo] forward failed: #{Exception.message(e)}")
        {[], 0}
    catch
      kind, reason ->
        Logger.error("[live_yolo] forward caught #{kind}: #{inspect(reason)}")
        {[], 0}
    end
  end

  # ── Drawing ────────────────────────────────────────────────────────────

  defp detection_overlay(detections) do
    # Wrapped in try/rescue so a draw bug never takes down the screen —
    # we'd rather lose the overlay frame than crash mid-stream and stop
    # picking up new camera frames.
    try do
      Enum.flat_map(detections, &detection_ops/1)
    rescue
      e ->
        Logger.error("[live_yolo] overlay build failed: #{Exception.message(e)}")
        []
    end
  end

  defp detection_ops(d) do
    box = d.box
    x = trunc(box.x1)
    y = trunc(box.y1)
    width = trunc(box.x2 - box.x1)
    height = trunc(box.y2 - box.y1)
    label = "#{d.class} #{round(d.confidence * 100)}%"
    color = color_for(d.class_id)

    label_text_size = 18
    label_h = 26
    label_w = 14 + 11 * String.length(label)

    # Hard-clamp the label rect inside the canvas so a partly-offscreen
    # detection still shows a readable label. Top/left/right pinned to
    # the canvas bounds; this can put the label over part of the box
    # itself, which is preferable to having it disappear.
    preferred_y = y - label_h - label_text_size
    label_y = preferred_y |> max(0) |> min(@model_h - label_h)
    label_x = x |> max(0) |> min(@model_w - label_w)

    [
      # Detection box itself — thick coloured stroke.
      Mob.Canvas.rect(x, y, width, height, color: color, width: 4),
      # Fully opaque coloured background pad. Class colours are all
      # bright accents so black text reads cleanly on top.
      Mob.Canvas.rect(label_x, label_y, label_w, label_h, color: color, fill: true),
      Mob.Canvas.text(label_x + 7, label_y + 4, label,
        color: "#000000",
        size: label_text_size,
        weight: :bold
      )
    ]
  end

  @palette ~w(#ff5c93 #5cffaf #ff5c5c #5c8aff #ffe65c #5cffe6 #ff9c5c #c75cff)

  # 80 COCO classes — give common ones distinct colors, fall back to a
  # rotating palette. Keeps demos readable at a glance ("person =
  # green").
  defp color_for(0), do: "#00ff66"
  defp color_for(2), do: "#ff7a00"
  defp color_for(5), do: "#ffd000"
  defp color_for(15), do: "#9b5cff"
  defp color_for(16), do: "#5cd5ff"
  defp color_for(class_id), do: Enum.at(@palette, rem(class_id, length(@palette)))

  # ── FPS tracking ───────────────────────────────────────────────────────
  # Rolling-window FPS over ~1s — recompute every time the window
  # closes. The on-screen value is the *delivered* frame rate, not the
  # camera rate (which is throttled to ~10 Hz by throttle_ms).

  defp tick_fps(window_start_ms, window_frames) do
    now = now_ms()
    next_frames = window_frames + 1
    elapsed = max(now - window_start_ms, 1)
    fps = next_frames * 1000.0 / elapsed

    if elapsed >= 1000 do
      # Window closed — reset and return the just-computed rate.
      {fps, now, 0}
    else
      # Window still filling. Return a running average so the UI
      # doesn't flicker to 0 between window closes.
      {fps, window_start_ms, next_frames}
    end
  end

  defp now_ms, do: System.system_time(:millisecond)
end
