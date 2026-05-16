defmodule NxeigenProbe.Yolo do
  @moduledoc """
  YOLOv8n hand-port — work in progress.

  The PyTorch model has 23 top-level layers (`model.0` … `model.22`).
  We name them `m0` … `m22` in the manifest. Each layer's parameters
  are looked up by their full path (e.g. `m0.weight`, `m2.cv1.weight`,
  `m22.cv2.0.0.weight`).

  The export script (`priv/yolo/export.py`) folds each Conv-BN pair
  into a single Conv with bias, so every "Conv-BN-SiLU" block in our
  forward pass is really just `Nx.conv + bias + silu`. SiLU is
  `x * sigmoid(x)`.
  """

  alias Nx.Tensor

  # ── Loader ────────────────────────────────────────────────────────────

  @doc """
  Load the weight manifest + flat blob from priv/yolo/.

  Returns `{params, manifest}` where:
    * `params` — map of full layer name → Nx tensor (NxEigen backend)
    * `manifest` — the raw JSON manifest, including reference activation
      file pointers for per-layer checkpoints.
  """
  @spec load(keyword()) :: {%{required(String.t()) => Tensor.t()}, map()}
  def load(opts \\ []) do
    backend = Keyword.get(opts, :backend, NxEigen.Backend)
    dir = yolo_dir()
    manifest = dir |> Path.join("manifest.json") |> File.read!() |> Jason.decode!()
    blob = dir |> Path.join("weights.bin") |> File.read!()

    params =
      Enum.into(manifest["layers"], %{}, fn layer ->
        offset = layer["offset"]
        size = layer["size_bytes"]
        shape = layer["shape"] |> List.to_tuple()
        bytes = :binary.part(blob, offset, size)
        tensor = Nx.from_binary(bytes, :f32, backend: backend) |> Nx.reshape(shape)
        {layer["name"], tensor}
      end)

    {params, manifest}
  end

  @doc "Load the 1×3×640×640 test input image."
  @spec load_input(keyword()) :: Tensor.t()
  def load_input(opts \\ []) do
    backend = Keyword.get(opts, :backend, NxEigen.Backend)
    bytes = yolo_dir() |> Path.join("input.bin") |> File.read!()

    Nx.from_binary(bytes, :f32, backend: backend)
    |> Nx.reshape({1, 3, 640, 640})
  end

  @doc """
  Load the reference activation tensor PyTorch produced for top-level
  layer `idx` on the same input. Used for bit-level checkpointing as
  we add layers.
  """
  @spec load_reference(map(), non_neg_integer()) :: Tensor.t() | :unavailable
  def load_reference(manifest, idx) do
    case manifest["reference"][to_string(idx)] do
      nil ->
        :unavailable

      %{"file" => file, "shape" => shape} ->
        bytes = yolo_dir() |> Path.join(file) |> File.read!()

        Nx.from_binary(bytes, :f32, backend: NxEigen.Backend)
        |> Nx.reshape(List.to_tuple(shape))
    end
  end

  # ── Building blocks ───────────────────────────────────────────────────

  @doc """
  Conv-BN-SiLU primitive — every Conv block in YOLOv8 is one of these.

  After BN folding, this is just a strided conv with bias plus SiLU
  activation. SiLU = x * sigmoid(x).

    * `weight` shape: {out_ch, in_ch, kH, kW}
    * `bias` shape:   {out_ch}
    * `opts` — passes through `:strides` and `:padding` to `Nx.conv`.
  """
  @spec conv_bn_silu(Tensor.t(), Tensor.t(), Tensor.t(), keyword()) :: Tensor.t()
  def conv_bn_silu(x, weight, bias, opts \\ []) do
    x
    |> Nx.conv(weight, opts)
    |> add_conv_bias(bias)
    |> silu()
  end

  @doc """
  Plain Conv (no activation, no BN) — used by the Detect head's final
  1×1 convs.
  """
  @spec conv(Tensor.t(), Tensor.t(), Tensor.t(), keyword()) :: Tensor.t()
  def conv(x, weight, bias, opts \\ []) do
    x
    |> Nx.conv(weight, opts)
    |> add_conv_bias(bias)
  end

  defp add_conv_bias(t, bias) do
    {size} = Nx.shape(bias)
    Nx.add(t, Nx.reshape(bias, {1, size, 1, 1}))
  end

  defp silu(t) do
    Nx.multiply(t, Nx.sigmoid(t))
  end

  @doc """
  Bottleneck = two 3x3 Conv-BN-SiLU layers, optional shortcut (residual
  add of the input). Used inside every C2f.

  PyTorch's Bottleneck applies cv1 then cv2 with stride 1, padding 1.
  Shortcut requires `c1 == c2` (we pass `shortcut?` explicitly per the
  YAML config).
  """
  @spec bottleneck(Tensor.t(), %{required(String.t()) => Tensor.t()}, String.t(), boolean()) ::
          Tensor.t()
  def bottleneck(x, params, prefix, shortcut?) do
    out =
      x
      |> conv_bn_silu(params["#{prefix}.cv1.weight"], params["#{prefix}.cv1.bias"],
        padding: [{1, 1}, {1, 1}]
      )
      |> conv_bn_silu(params["#{prefix}.cv2.weight"], params["#{prefix}.cv2.bias"],
        padding: [{1, 1}, {1, 1}]
      )

    if shortcut?, do: Nx.add(x, out), else: out
  end

  @doc """
  C2f = "Cross Stage Partial — Faster" block. The structural unit of
  YOLOv8's backbone and neck.

  Forward (matches Ultralytics' `C2f.forward`):

      y = chunk(cv1(x), 2, axis=1)          # split entry into 2 halves
      for m in bottlenecks: y.append(m(y[-1]))
      out = cv2(concat(y, axis=1))

  YOLOv8n's depth scale (0.33) makes most C2f blocks have just 1
  bottleneck; v8s/m/l/x have more.
  """
  @spec c2f(
          Tensor.t(),
          %{required(String.t()) => Tensor.t()},
          String.t(),
          non_neg_integer(),
          boolean()
        ) :: Tensor.t()
  def c2f(x, params, prefix, n_bottlenecks, shortcut?) do
    entry =
      x
      |> conv_bn_silu(params["#{prefix}.cv1.weight"], params["#{prefix}.cv1.bias"])

    {_, channels, _, _} = Nx.shape(entry)
    half = div(channels, 2)

    h1 = Nx.slice_along_axis(entry, 0, half, axis: 1)
    h2 = Nx.slice_along_axis(entry, half, half, axis: 1)

    chained =
      Enum.reduce(0..(n_bottlenecks - 1)//1, [h2], fn i, acc ->
        latest = hd(acc)
        next = bottleneck(latest, params, "#{prefix}.m.#{i}", shortcut?)
        [next | acc]
      end)
      |> Enum.reverse()

    [h1 | chained]
    |> Nx.concatenate(axis: 1)
    |> conv_bn_silu(params["#{prefix}.cv2.weight"], params["#{prefix}.cv2.bias"])
  end

  # ── Layer dispatch ────────────────────────────────────────────────────

  @doc """
  Forward pass through layer `idx` only — for incremental bring-up.
  Pass the output of the previous layer (or the raw input for idx=0).
  """
  @spec forward_layer(non_neg_integer(), Tensor.t(), %{required(String.t()) => Tensor.t()}) ::
          Tensor.t()
  def forward_layer(0, x, params) do
    # m0: Conv 3→16, kernel 3×3, stride 2, padding 1 (same).
    conv_bn_silu(x, params["m0.weight"], params["m0.bias"],
      strides: [2, 2],
      padding: [{1, 1}, {1, 1}]
    )
  end

  def forward_layer(1, x, params) do
    # m1: Conv 16→32, kernel 3×3, stride 2, padding 1.
    conv_bn_silu(x, params["m1.weight"], params["m1.bias"],
      strides: [2, 2],
      padding: [{1, 1}, {1, 1}]
    )
  end

  def forward_layer(2, x, params), do: c2f(x, params, "m2", 1, true)

  def forward_layer(3, x, params),
    do: conv_bn_silu(x, params["m3.weight"], params["m3.bias"],
      strides: [2, 2], padding: [{1, 1}, {1, 1}])

  def forward_layer(4, x, params), do: c2f(x, params, "m4", 2, true)

  def forward_layer(5, x, params),
    do: conv_bn_silu(x, params["m5.weight"], params["m5.bias"],
      strides: [2, 2], padding: [{1, 1}, {1, 1}])

  def forward_layer(6, x, params), do: c2f(x, params, "m6", 2, true)

  def forward_layer(7, x, params),
    do: conv_bn_silu(x, params["m7.weight"], params["m7.bias"],
      strides: [2, 2], padding: [{1, 1}, {1, 1}])

  def forward_layer(8, x, params), do: c2f(x, params, "m8", 1, true)

  def forward_layer(9, x, params), do: sppf(x, params, "m9")

  @doc """
  SPPF (Spatial Pyramid Pooling — Fast):

      x   = cv1(input)
      y1  = max_pool(x)         (kernel 5, stride 1, padding 2)
      y2  = max_pool(y1)
      y3  = max_pool(y2)
      out = cv2(concat([x, y1, y2, y3], axis=1))

  3 sequential 5×5 max pools are mathematically equivalent to one
  13×13 max pool but faster (Ultralytics' "F" in SPPF).
  """
  @spec sppf(Tensor.t(), %{required(String.t()) => Tensor.t()}, String.t()) :: Tensor.t()
  def sppf(x, params, prefix) do
    x1 = conv_bn_silu(x, params["#{prefix}.cv1.weight"], params["#{prefix}.cv1.bias"])
    y1 = max_pool_5(x1)
    y2 = max_pool_5(y1)
    y3 = max_pool_5(y2)

    [x1, y1, y2, y3]
    |> Nx.concatenate(axis: 1)
    |> conv_bn_silu(params["#{prefix}.cv2.weight"], params["#{prefix}.cv2.bias"])
  end

  defp max_pool_5(x) do
    Nx.window_max(x, {1, 1, 5, 5},
      strides: [1, 1, 1, 1],
      padding: [{0, 0}, {0, 0}, {2, 2}, {2, 2}]
    )
  end

  @doc """
  Nearest-neighbor 2× upsample on H + W (axes 2 and 3 of NCHW).
  Equivalent to PyTorch's `nn.Upsample(scale_factor=2, mode='nearest')`.
  Implemented as broadcast + reshape — no NIF call needed.
  """
  @spec upsample_nearest_2x(Tensor.t()) :: Tensor.t()
  def upsample_nearest_2x(x) do
    {n, c, h, w} = Nx.shape(x)

    x
    |> Nx.reshape({n, c, h, 1, w, 1})
    |> Nx.broadcast({n, c, h, 2, w, 2})
    |> Nx.reshape({n, c, h * 2, w * 2})
  end

  @doc """
  Run the full backbone + neck (m0..m21), capturing every layer's
  output. Returns a map %{0 => tensor, 1 => tensor, ...}. The Detect
  head (m22) is intentionally not run here — it lives in `head/2`
  (still TODO).
  """
  @spec backbone_and_neck(Tensor.t(), %{required(String.t()) => Tensor.t()}) ::
          %{required(non_neg_integer()) => Tensor.t()}
  def backbone_and_neck(input, params) do
    o = %{}

    # ── Backbone (m0..m9) ──────────────────────────────────────────────
    o = put_layer(o, 0, conv_strided(input, params, "m0"))
    o = put_layer(o, 1, conv_strided(o[0], params, "m1"))
    o = put_layer(o, 2, c2f(o[1], params, "m2", 1, true))
    o = put_layer(o, 3, conv_strided(o[2], params, "m3"))
    o = put_layer(o, 4, c2f(o[3], params, "m4", 2, true))
    o = put_layer(o, 5, conv_strided(o[4], params, "m5"))
    o = put_layer(o, 6, c2f(o[5], params, "m6", 2, true))
    o = put_layer(o, 7, conv_strided(o[6], params, "m7"))
    o = put_layer(o, 8, c2f(o[7], params, "m8", 1, true))
    o = put_layer(o, 9, sppf(o[8], params, "m9"))

    # ── Neck (PAN-FPN) ────────────────────────────────────────────────
    o = put_layer(o, 10, upsample_nearest_2x(o[9]))
    o = put_layer(o, 11, Nx.concatenate([o[10], o[6]], axis: 1))
    o = put_layer(o, 12, c2f(o[11], params, "m12", 1, false))

    o = put_layer(o, 13, upsample_nearest_2x(o[12]))
    o = put_layer(o, 14, Nx.concatenate([o[13], o[4]], axis: 1))
    o = put_layer(o, 15, c2f(o[14], params, "m15", 1, false))

    o = put_layer(o, 16, conv_strided(o[15], params, "m16"))
    o = put_layer(o, 17, Nx.concatenate([o[16], o[12]], axis: 1))
    o = put_layer(o, 18, c2f(o[17], params, "m18", 1, false))

    o = put_layer(o, 19, conv_strided(o[18], params, "m19"))
    o = put_layer(o, 20, Nx.concatenate([o[19], o[9]], axis: 1))
    o = put_layer(o, 21, c2f(o[20], params, "m21", 1, false))

    o
  end

  defp conv_strided(x, params, key) do
    conv_bn_silu(x, params["#{key}.weight"], params["#{key}.bias"],
      strides: [2, 2],
      padding: [{1, 1}, {1, 1}]
    )
  end

  defp put_layer(o, idx, tensor), do: Map.put(o, idx, tensor)

  # ── Detect head (m22) ─────────────────────────────────────────────────

  @doc """
  YOLOv8 anchor-free decoupled detection head. Takes the three feature
  maps (P3 = m15, P4 = m18, P5 = m21) and emits a single tensor of
  shape `{1, 84, 8400}` matching Ultralytics' standard inference output:

    * channels 0..3   — bbox in xywh form (centre + size, in pixels at the 640×640 input scale)
    * channels 4..83  — sigmoid'd class probabilities for the 80 COCO classes

  8400 = 80×80 + 40×40 + 20×20 (anchors at strides 8, 16, 32).

  Per scale s ∈ {0, 1, 2}:
    * `cv2.s` = 2× Conv-BN-SiLU(in→64) + 1×1 Conv(64→64, no BN) → reg branch (64ch)
    * `cv3.s` = 2× Conv-BN-SiLU(in→80) + 1×1 Conv(80→80, no BN) → cls branch (80ch)
    * Concat reg + cls along channel = 144ch per anchor location.

  Stack all scales' outputs along the spatial axis → {1, 144, 8400}.
  Then split into reg(64) + cls(80), apply DFL to reg, decode to xywh
  boxes, and sigmoid the cls.
  """
  @spec head(%{required(non_neg_integer()) => Tensor.t()}, %{required(String.t()) => Tensor.t()}) ::
          Tensor.t()
  def head(features, params) do
    # Per-scale: branch through cv2 (reg) and cv3 (cls), concat, flatten spatial.
    flattened =
      [{0, features[15]}, {1, features[18]}, {2, features[21]}]
      |> Enum.map(fn {scale_idx, feat} ->
        reg = detect_branch(feat, params, "m22.cv2.#{scale_idx}", 64)
        cls = detect_branch(feat, params, "m22.cv3.#{scale_idx}", 80)
        per_scale = Nx.concatenate([reg, cls], axis: 1)
        {1, c, h, w} = Nx.shape(per_scale)
        Nx.reshape(per_scale, {1, c, h * w})
      end)

    all = Nx.concatenate(flattened, axis: 2)
    # all = {1, 144, 8400}: 64 reg + 80 cls.
    reg_logits = Nx.slice_along_axis(all, 0, 64, axis: 1)
    cls_logits = Nx.slice_along_axis(all, 64, 80, axis: 1)

    # DFL: reshape to {1, 4, 16, 8400}, softmax over the 16 bins, then
    # weighted sum with weights = [0, 1, ..., 15] → {1, 4, 8400}.
    reg_decoded =
      reg_logits
      |> Nx.reshape({1, 4, 16, 8400})
      |> softmax_axis(2)
      |> dfl_weighted_sum()

    # Decode ltrb distances to xywh in pixel space.
    {anchor_xy, strides} = anchors_and_strides()
    boxes_xywh = decode_ltrb_to_xywh(reg_decoded, anchor_xy, strides)
    class_probs = Nx.sigmoid(cls_logits)

    Nx.concatenate([boxes_xywh, class_probs], axis: 1)
  end

  # cv2/cv3 detection branch: 2× Conv-BN-SiLU then a 1×1 Conv (no BN, has bias).
  defp detect_branch(x, params, prefix, out_ch) do
    x
    |> conv_bn_silu(params["#{prefix}.0.weight"], params["#{prefix}.0.bias"],
      padding: [{1, 1}, {1, 1}]
    )
    |> conv_bn_silu(params["#{prefix}.1.weight"], params["#{prefix}.1.bias"],
      padding: [{1, 1}, {1, 1}]
    )
    |> conv(params["#{prefix}.2.weight"], params["#{prefix}.2.bias"])
    # Sanity check — cv2 always outputs 64ch, cv3 always 80ch.
    |> tap(fn t ->
      {1, c, _, _} = Nx.shape(t)
      ^out_ch = c
    end)
  end

  # Numerically-stable softmax along the given axis.
  defp softmax_axis(t, axis) do
    max = Nx.reduce_max(t, axes: [axis], keep_axes: true)
    exp = Nx.exp(Nx.subtract(t, max))
    Nx.divide(exp, Nx.sum(exp, axes: [axis], keep_axes: true))
  end

  # Multiply each of the 16 bins by its index (0..15) and sum → expected
  # value of the discrete distribution = predicted offset.
  # input: {1, 4, 16, 8400}, output: {1, 4, 8400}.
  defp dfl_weighted_sum(t) do
    # No explicit backend — defers to `Nx.global_default_backend/0`.
    # Caller is responsible for setting that to match the params'
    # backend (NxEigen for the default path, EMLX when iPhone GPU is
    # enabled). Mixing backends here forces every multiply to copy
    # the weights tensor across, which is the difference between a 3
    # minute and a 30 second forward pass.
    weights = Nx.iota({16}, type: :f32) |> Nx.reshape({1, 1, 16, 1})

    Nx.multiply(t, weights)
    |> Nx.sum(axes: [2])
  end

  # Decode ltrb (left/top/right/bottom offsets in cell units) + anchor
  # centres + per-anchor strides → xywh in pixels.
  #
  #   x1y1 = anchor - lt;  x2y2 = anchor + rb
  #   centre = (x1y1 + x2y2) / 2 = anchor + (rb - lt) / 2
  #   wh     = x2y2 - x1y1       = lt + rb
  #   then multiply by stride.
  defp decode_ltrb_to_xywh(reg, anchor_xy, strides) do
    # reg: {1, 4, 8400}. Channels [0..1] = lt, [2..3] = rb.
    lt = Nx.slice_along_axis(reg, 0, 2, axis: 1)
    rb = Nx.slice_along_axis(reg, 2, 2, axis: 1)

    # anchor_xy: {2, 8400}, broadcast to {1, 2, 8400}.
    anchor = Nx.reshape(anchor_xy, {1, 2, 8400})

    centre = Nx.add(anchor, Nx.divide(Nx.subtract(rb, lt), 2.0))
    wh = Nx.add(lt, rb)

    # strides: {8400}, broadcast to {1, 1, 8400}.
    s = Nx.reshape(strides, {1, 1, 8400})

    centre_px = Nx.multiply(centre, s)
    wh_px = Nx.multiply(wh, s)

    Nx.concatenate([centre_px, wh_px], axis: 1)
  end

  # Build the (anchor_xy, strides) tensors for the 8400-anchor grid.
  # Cached as @doc false but materialised lazily on first call so
  # we don't burden module load.
  defp anchors_and_strides do
    # Per Ultralytics' make_anchors: anchor_xy is (x + 0.5, y + 0.5)
    # in cell units (NOT yet scaled by stride). All tensors here use
    # the global default backend (set by the caller before forward/2)
    # so they live alongside the param tensors and don't force copies.
    {grids, strides_chunks} =
      [{80, 8}, {40, 16}, {20, 32}]
      |> Enum.map(fn {n, stride} ->
        coords = Nx.iota({n}, type: :f32) |> Nx.add(0.5)

        sx =
          coords
          |> Nx.reshape({1, n})
          |> Nx.broadcast({n, n})
          |> Nx.reshape({1, n * n})

        sy =
          coords
          |> Nx.reshape({n, 1})
          |> Nx.broadcast({n, n})
          |> Nx.reshape({1, n * n})

        grid = Nx.concatenate([sx, sy], axis: 0)
        stride_t = Nx.broadcast(stride * 1.0, {n * n}) |> Nx.as_type(:f32)
        {grid, stride_t}
      end)
      |> Enum.unzip()

    anchor_xy = Nx.concatenate(grids, axis: 1)
    strides = Nx.concatenate(strides_chunks, axis: 0)
    {anchor_xy, strides}
  end

  @doc """
  Run backbone + neck + head, returning the final {1, 84, 8400} output.
  """
  @spec forward(Tensor.t(), %{required(String.t()) => Tensor.t()}) :: Tensor.t()
  def forward(input, params) do
    features = backbone_and_neck(input, params)
    head(features, params)
  end

  # ── NMS + detection extraction ────────────────────────────────────────

  @doc """
  Decode the head output `{1, 84, 8400}` into a list of detection maps:

      [%{class_id: 5, class: "bus", confidence: 0.88, box: %{x1, y1, x2, y2}}, ...]

  Coordinates are in the 640×640 input space. Caller scales them back to
  original image dimensions if needed.

  Options:
    * `:conf_threshold` — discard anchors below this max-class-prob (default 0.25)
    * `:iou_threshold`  — NMS IoU cut (default 0.45)
    * `:max_detections` — hard cap (default 300)
  """
  @spec extract_detections(Tensor.t(), keyword()) :: [map()]
  def extract_detections(head_output, opts \\ []) do
    conf_th = Keyword.get(opts, :conf_threshold, 0.25)
    iou_th = Keyword.get(opts, :iou_threshold, 0.45)
    max_det = Keyword.get(opts, :max_detections, 300)

    # Squeeze batch dim. {84, 8400}
    out = Nx.squeeze(head_output, axes: [0])

    boxes_xywh = Nx.slice_along_axis(out, 0, 4, axis: 0)
    class_probs = Nx.slice_along_axis(out, 4, 80, axis: 0)

    max_probs = Nx.reduce_max(class_probs, axes: [0]) |> Nx.to_flat_list()
    class_ids = Nx.argmax(class_probs, axis: 0) |> Nx.to_flat_list()

    # boxes_xywh: {4, 8400}. One download for all four channels, then
    # split in Elixir — avoids 4 separate slice + squeeze + to_flat_list
    # round-trips through the GPU backend.
    n = elem(boxes_xywh.shape, 1)
    all_boxes = Nx.to_flat_list(boxes_xywh)
    cx_l = Enum.slice(all_boxes, 0, n)
    cy_l = Enum.slice(all_boxes, n, n)
    w_l = Enum.slice(all_boxes, 2 * n, n)
    h_l = Enum.slice(all_boxes, 3 * n, n)

    candidates =
      [cx_l, cy_l, w_l, h_l, max_probs, class_ids]
      |> Enum.zip()
      |> Enum.reduce([], fn {cx, cy, w, h, prob, cls}, acc ->
        if prob >= conf_th do
          [
            %{
              class_id: cls,
              confidence: prob,
              x1: cx - w / 2,
              y1: cy - h / 2,
              x2: cx + w / 2,
              y2: cy + h / 2
            }
            | acc
          ]
        else
          acc
        end
      end)

    candidates
    |> Enum.sort_by(& &1.confidence, :desc)
    |> nms(iou_th)
    |> Enum.take(max_det)
    |> Enum.map(fn det ->
      %{
        class_id: det.class_id,
        class: coco_class(det.class_id),
        confidence: det.confidence,
        box: %{x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2}
      }
    end)
  end

  # Greedy NMS: keep highest-confidence detection, suppress all others
  # of the same class with IoU > threshold, repeat. O(N²) on the kept
  # set; fine when N is small (typical: 10–100 after thresholding).
  defp nms(sorted_dets, iou_th) do
    do_nms(sorted_dets, [], iou_th)
  end

  defp do_nms([], kept, _), do: Enum.reverse(kept)

  defp do_nms([head | rest], kept, iou_th) do
    survivors =
      Enum.reject(rest, fn d ->
        d.class_id == head.class_id and box_iou(head, d) > iou_th
      end)

    do_nms(survivors, [head | kept], iou_th)
  end

  defp box_iou(a, b) do
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)

    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter

    if union <= 0.0, do: 0.0, else: inter / union
  end

  # ── COCO class names (80 classes, indexed 0..79) ─────────────────────
  @coco ~w(
    person bicycle car motorcycle airplane bus train truck boat traffic_light
    fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow
    elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee
    skis snowboard sports_ball kite baseball_bat baseball_glove skateboard
    surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana
    apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch
    potted_plant bed dining_table toilet tv laptop mouse remote keyboard
    cell_phone microwave oven toaster sink refrigerator book clock vase
    scissors teddy_bear hair_drier toothbrush
  )

  @doc "COCO class name for the given class id (0..79)."
  @spec coco_class(non_neg_integer()) :: String.t()
  def coco_class(idx) when idx in 0..79, do: Enum.at(@coco, idx)
  def coco_class(_), do: "unknown"

  # ── Numerical comparison helper ──────────────────────────────────────

  @doc """
  Compare a hand-port output to the PyTorch reference. Returns a small
  diagnostic map: max absolute diff, mean absolute diff, shape match.
  Floating-point conv ops are not bit-exact across implementations, but
  for fp32 we should see max diff well under 1e-3 if the math is right.
  """
  @spec diff(Tensor.t(), Tensor.t()) :: map()
  def diff(actual, expected) do
    same_shape? = Nx.shape(actual) == Nx.shape(expected)

    if same_shape? do
      delta = Nx.subtract(actual, expected) |> Nx.abs()
      max = delta |> Nx.reduce_max() |> Nx.to_number()
      mean = delta |> Nx.mean() |> Nx.to_number()
      %{shape_match: true, max_abs_diff: max, mean_abs_diff: mean, shape: Nx.shape(actual)}
    else
      %{
        shape_match: false,
        actual_shape: Nx.shape(actual),
        expected_shape: Nx.shape(expected)
      }
    end
  end

  # ── Path resolution (mirrors NxeigenProbe.Mnist.mnist_dir/0) ─────────

  defp yolo_dir do
    case System.get_env("MOB_BEAMS_DIR") do
      nil -> Application.app_dir(:nxeigen_probe, "priv/yolo")
      beams_dir -> Path.join([beams_dir, "priv", "yolo"])
    end
  end
end
