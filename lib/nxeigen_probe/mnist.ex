defmodule NxeigenProbe.Mnist do
  @moduledoc """
  Tiny MNIST CNN running on device through NxEigen — proof point for the
  full YOLO-shaped path (load .bin weights + manifest + hand-roll the
  forward pass with direct Nx ops, no Axon).

  Architecture matches `priv/mnist/train_export.py`:

      Input:   {1, 1, 28, 28}     f32 in [0, 1]
      conv1:   1 -> 8, kernel 3x3, padding :valid    -> {1, 8, 26, 26}
      relu
      pool1:   2x2 max pool, stride 2                 -> {1, 8, 13, 13}
      conv2:   8 -> 16, kernel 3x3, padding :valid    -> {1, 16, 11, 11}
      relu
      pool2:   2x2 max pool, stride 2                 -> {1, 16, 5, 5}
      reshape -> {1, 400}
      fc:      400 -> 10

  Weights are dumped from PyTorch as a single flat little-endian f32 blob
  (`priv/mnist/weights.bin`) with a JSON manifest mapping each layer name
  to its offset/shape inside the blob. Test images are stored as flat
  28*28 f32 blobs (`priv/mnist/test_<label>.bin`).
  """

  alias Nx.Tensor

  @doc """
  Load the manifest + weights from priv. Returns a map of layer name to
  Nx tensor on the NxEigen backend, plus the list of test images from
  the manifest.

  Reads from `mnist_dir/1` so the same loader works in dev (priv on
  host) and on device (priv shipped inside `MOB_BEAMS_DIR/priv/mnist`).
  """
  @spec load() :: {%{required(String.t()) => Tensor.t()}, [map()]}
  def load do
    dir = mnist_dir()
    manifest = dir |> Path.join("manifest.json") |> File.read!() |> Jason.decode!()
    blob = dir |> Path.join("weights.bin") |> File.read!()

    params =
      Enum.into(manifest["layers"], %{}, fn layer ->
        offset = layer["offset"]
        size = layer["size_bytes"]
        shape = layer["shape"] |> Enum.map(& &1) |> List.to_tuple()

        bytes = :binary.part(blob, offset, size)
        tensor = Nx.from_binary(bytes, :f32, backend: NxEigen.Backend) |> Nx.reshape(shape)

        {layer["name"], tensor}
      end)

    {params, manifest["test_images"]}
  end

  @doc """
  Load one of the test images by file name. Returns a 28x28 f32 tensor.
  """
  @spec load_test_image(String.t()) :: Tensor.t()
  def load_test_image(file_name) do
    bytes = mnist_dir() |> Path.join(file_name) |> File.read!()

    Nx.from_binary(bytes, :f32, backend: NxEigen.Backend)
    |> Nx.reshape({1, 1, 28, 28})
  end

  @doc """
  Run the forward pass. Returns `{predicted_class, top_probability}`.

  `params` is the map returned by `load/0`; `image` is a {1, 1, 28, 28}
  f32 tensor.
  """
  @spec predict(%{required(String.t()) => Tensor.t()}, Tensor.t()) :: {integer(), float()}
  def predict(params, image) do
    logits = forward(params, image)
    probs = softmax(logits)
    pred = probs |> Nx.argmax(axis: 1) |> Nx.squeeze() |> Nx.to_number()
    top = probs |> Nx.reduce_max(axes: [1]) |> Nx.squeeze() |> Nx.to_number()
    {pred, top}
  end

  @doc """
  Full forward pass — returns the raw logits tensor {1, 10}.
  """
  @spec forward(%{required(String.t()) => Tensor.t()}, Tensor.t()) :: Tensor.t()
  def forward(params, x) do
    x
    |> Nx.conv(params["conv1.weight"], padding: :valid)
    |> Nx.add(reshape_conv_bias(params["conv1.bias"]))
    |> Nx.max(0.0)
    |> pool2x2()
    |> Nx.conv(params["conv2.weight"], padding: :valid)
    |> Nx.add(reshape_conv_bias(params["conv2.bias"]))
    |> Nx.max(0.0)
    |> pool2x2()
    |> Nx.reshape({1, 400})
    |> Nx.dot(Nx.transpose(params["fc.weight"]))
    |> Nx.add(params["fc.bias"])
  end

  # 2x2 max pool with stride 2 over the spatial dims only (batch + channel
  # window dims are 1 so they aren't reduced).
  defp pool2x2(x) do
    Nx.window_max(x, {1, 1, 2, 2}, strides: [1, 1, 2, 2])
  end

  # Conv bias is per-output-channel; broadcast it to (1, C, 1, 1) so it
  # adds correctly over the spatial dims. We don't use Nx's
  # `Nx.add(t, b)` because the auto-broadcast wants the trailing dims to
  # match — manually reshaping is clearer.
  defp reshape_conv_bias(bias) do
    {size} = Nx.shape(bias)
    Nx.reshape(bias, {1, size, 1, 1})
  end

  defp softmax(t) do
    max = Nx.reduce_max(t, axes: [1], keep_axes: true)
    exp = Nx.exp(Nx.subtract(t, max))
    Nx.divide(exp, Nx.sum(exp, axes: [1], keep_axes: true))
  end

  # Same MOB_BEAMS_DIR trick the rest of the app uses for the migrations
  # path — on device, priv lives under MOB_BEAMS_DIR/priv. In dev, fall
  # back to the app's priv dir.
  defp mnist_dir do
    case System.get_env("MOB_BEAMS_DIR") do
      nil -> Application.app_dir(:nxeigen_probe, "priv/mnist")
      beams_dir -> Path.join([beams_dir, "priv", "mnist"])
    end
  end
end
