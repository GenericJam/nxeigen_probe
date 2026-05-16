defmodule NxeigenProbe.ProbeScreen do
  @moduledoc """
  Two probes:
    * NxEigen op — smoke test that the C++ NIF is statically linked
      and reachable.
    * CNN forward pass — Conv → ReLU → Flatten → Dense via direct Nx
      ops, exercising the multi-op pipeline (the same path YOLO will
      take). Hand-rolled rather than via Axon because Axon's
      defn-evaluator path triggers a known NxEigen `right_shift_nif`
      bug somewhere internal; direct Nx routes around it.
  """
  use Mob.Screen

  require Logger

  def mount(_params, _session, socket) do
    {:ok,
     Mob.Socket.assign(socket,
       result: nil,
       error: nil,
       axon_result: nil,
       axon_error: nil,
       mnist_result: nil,
       mnist_error: nil,
       mnist_index: 0,
       yolo_result: nil,
       yolo_error: nil,
       yolo_status: nil
     )}
  end

  def render(assigns) do
    %{
      result: result,
      error: error,
      axon_result: axon_result,
      axon_error: axon_error,
      mnist_result: mnist_result,
      mnist_error: mnist_error
    } = assigns

    status =
      cond do
        error -> "error: #{error}"
        result -> "ok: #{result}"
        true -> "(idle)"
      end

    axon_status =
      cond do
        axon_error -> "error: #{axon_error}"
        axon_result -> "ok: #{axon_result}"
        true -> "(idle)"
      end

    mnist_status =
      cond do
        mnist_error -> "error: #{mnist_error}"
        mnist_result -> "ok: #{mnist_result}"
        true -> "(idle)"
      end

    yolo_status =
      cond do
        assigns[:yolo_error] -> "error: #{assigns[:yolo_error]}"
        assigns[:yolo_result] -> assigns[:yolo_result]
        assigns[:yolo_status] -> assigns[:yolo_status]
        true -> "(idle)"
      end

    ~MOB"""
    <Scroll background={:background}>
      <Column background={:background} padding={:space_lg}>
        <Text text="NxEigen probe" text_size={:xl} text_color={:on_surface} padding={:space_sm} />
        <Text text="Eigen-backed Nx; same NIF-cross-compile question as EXLA, smaller surface." text_size={:sm} text_color={:muted} padding={4} />
        <Spacer size={24} />

        <Button text="Run NxEigen op"
                background={:primary} text_color={:on_primary}
                text_size={:lg} padding={:space_md} fill_width={true}
                on_tap={{self(), :run}} />
        <Spacer size={8} />
        <Text text={status} text_size={:sm} text_color={status_color(error, result)} padding={4} />
        <Spacer size={20} />

        <Text text="CNN forward pass (Conv -> ReLU -> Dense)" text_size={:lg} text_color={:on_surface} padding={4} />
        <Text text="Direct Nx ops via NxEigen, fixed input + deterministic weights." text_size={:sm} text_color={:muted} padding={4} />
        <Spacer size={8} />

        <Button text="Run CNN"
                background={:primary} text_color={:on_primary}
                text_size={:lg} padding={:space_md} fill_width={true}
                on_tap={{self(), :run_axon}} />
        <Spacer size={8} />
        <Text text={axon_status} text_size={:sm} text_color={status_color(axon_error, axon_result)} padding={4} />
        <Spacer size={20} />

        <Text text="MNIST (trained CNN, real weights)" text_size={:lg} text_color={:on_surface} padding={4} />
        <Text text="Tap to cycle through 5 test digits (0, 1, 2, 4, 7). Loads weights from priv." text_size={:sm} text_color={:muted} padding={4} />
        <Spacer size={8} />

        <Button text="Classify next digit"
                background={:primary} text_color={:on_primary}
                text_size={:lg} padding={:space_md} fill_width={true}
                on_tap={{self(), :run_mnist}} />
        <Spacer size={8} />
        <Text text={mnist_status} text_size={:sm} text_color={status_color(mnist_error, mnist_result)} padding={4} />
        <Spacer size={20} />

        <Text text="YOLOv8n object detection (3.16M params)" text_size={:lg} text_color={:on_surface} padding={4} />
        <Text text="Hand-ported architecture, BN-folded weights, NMS in pure Nx. Runs on bus.jpg (Ultralytics demo image)." text_size={:sm} text_color={:muted} padding={4} />
        <Spacer size={8} />

        <Button text="Detect — NxEigen (CPU, scalar)"
                background={:primary} text_color={:on_primary}
                text_size={:lg} padding={:space_md} fill_width={true}
                on_tap={{self(), :run_yolo}} />
        <Spacer size={8} />
        <Text text={yolo_status} text_size={:sm} text_color={status_color(assigns[:yolo_error], assigns[:yolo_result])} padding={4} />
        <Spacer size={12} />

        <Button text="Detect — EMLX (Metal GPU)"
                background={:primary} text_color={:on_primary}
                text_size={:lg} padding={:space_md} fill_width={true}
                on_tap={{self(), :run_yolo_emlx}} />
        <Spacer size={8} />
      </Column>
    </Scroll>
    """
  end

  defp status_color(error, result) do
    cond do
      error -> :muted
      result -> :primary
      true -> :muted
    end
  end

  def handle_info({:tap, :run}, socket) do
    {res, err} =
      try do
        t =
          Nx.tensor([1, 2, 3, 4], backend: NxEigen.Backend)
          |> Nx.add(10)
          |> Nx.sum()
          |> Nx.to_number()

        {"sum([1,2,3,4] + 10) = #{t}", nil}
      rescue
        e -> {nil, Exception.message(e)}
      catch
        kind, reason -> {nil, "#{kind}: #{inspect(reason)}"}
      end

    Logger.info("[nx_eigen] result=#{inspect(res)} error=#{inspect(err)}")

    {:noreply,
     socket
     |> Mob.Socket.assign(:result, res)
     |> Mob.Socket.assign(:error, err)}
  end

  def handle_info({:tap, :run_axon}, socket) do
    {res, err} = run_cnn_forward_pass()
    Logger.info("[cnn] result=#{inspect(res)} error=#{inspect(err)}")

    {:noreply,
     socket
     |> Mob.Socket.assign(:axon_result, res)
     |> Mob.Socket.assign(:axon_error, err)}
  end

  def handle_info({:tap, :run_mnist}, socket) do
    idx = socket.assigns.mnist_index

    {res, err, next_idx} =
      try do
        {params, tests} = NxeigenProbe.Mnist.load()
        test = Enum.at(tests, rem(idx, length(tests)))
        image = NxeigenProbe.Mnist.load_test_image(test["file"])
        {pred, prob} = NxeigenProbe.Mnist.predict(params, image)

        true_label = test["true_label"]
        match = if pred == test["predicted"], do: "✓", else: "✗"

        msg =
          "digit=#{true_label}: predicted=#{pred} (#{Float.round(prob * 100, 1)}%) #{match} matches Python"

        {msg, nil, idx + 1}
      rescue
        e -> {nil, Exception.message(e), idx}
      catch
        kind, reason -> {nil, "#{kind}: #{inspect(reason)}", idx}
      end

    Logger.info("[mnist] result=#{inspect(res)} error=#{inspect(err)}")

    {:noreply,
     socket
     |> Mob.Socket.assign(:mnist_result, res)
     |> Mob.Socket.assign(:mnist_error, err)
     |> Mob.Socket.assign(:mnist_index, next_idx)}
  end

  def handle_info({:tap, :run_yolo}, socket) do
    run_yolo_async(self(), backend: NxEigen.Backend, label: "NxEigen")
    Logger.info("[yolo] forward pass started (NxEigen)")

    {:noreply,
     socket
     |> Mob.Socket.assign(:yolo_status, "running on NxEigen (CPU)... ~3min")
     |> Mob.Socket.assign(:yolo_result, nil)
     |> Mob.Socket.assign(:yolo_error, nil)}
  end

  def handle_info({:tap, :run_yolo_emlx}, socket) do
    run_yolo_async(self(),
      backend: {EMLX.Backend, device: :gpu},
      label: "EMLX/Metal"
    )

    Logger.info("[yolo] forward pass started (EMLX/Metal GPU)")

    {:noreply,
     socket
     |> Mob.Socket.assign(:yolo_status, "running on EMLX/Metal GPU...")
     |> Mob.Socket.assign(:yolo_result, nil)
     |> Mob.Socket.assign(:yolo_error, nil)}
  end

  defp run_yolo_async(parent, opts) do
    backend = Keyword.fetch!(opts, :backend)
    label = Keyword.fetch!(opts, :label)

    spawn_link(fn ->
      {res, err} =
        try do
          # Crucial: set the global backend FIRST so internal Nx.iota /
          # Nx.broadcast calls inside Yolo.head (anchors, DFL weights)
          # land on the same backend as the params. A backend mismatch
          # forces every multiply to copy across, killing perf.
          Nx.global_default_backend(backend)

          {params, _manifest} = NxeigenProbe.Yolo.load(backend: backend)
          input = NxeigenProbe.Yolo.load_input(backend: backend)

          t0 = System.monotonic_time(:millisecond)
          output = NxeigenProbe.Yolo.forward(input, params)
          ms = System.monotonic_time(:millisecond) - t0

          detections = NxeigenProbe.Yolo.extract_detections(output) |> Enum.take(5)

          summary =
            detections
            |> Enum.map(fn d -> "#{d.class} #{Float.round(d.confidence * 100, 0) |> round()}%" end)
            |> Enum.join(", ")

          msg = "[#{label} #{ms}ms] #{length(detections)} detections: #{summary}"
          {msg, nil}
        rescue
          e -> {nil, "[#{label}] #{Exception.message(e)}"}
        catch
          kind, reason -> {nil, "[#{label}] #{kind}: #{inspect(reason)}"}
        end

      send(parent, {:yolo_done, res, err})
    end)
  end

  def handle_info({:yolo_done, res, err}, socket) do
    Logger.info("[yolo] result=#{inspect(res)} error=#{inspect(err)}")

    {:noreply,
     socket
     |> Mob.Socket.assign(:yolo_result, res)
     |> Mob.Socket.assign(:yolo_error, err)
     |> Mob.Socket.assign(:yolo_status, nil)}
  end

  def handle_info(_msg, socket), do: {:noreply, socket}

  # Hand-rolled CNN forward pass: Conv (1→2, 3x3) → bias → ReLU →
  # Flatten → Dense (128→4). Direct Nx ops, deterministic input +
  # deterministic weights. Same number on iPhone + Android verifies
  # the multi-op pipeline (conv + reduction + matmul + bias + relu).
  defp run_cnn_forward_pass do
    try do
      b = NxEigen.Backend

      input = Nx.iota({1, 1, 8, 8}, type: :f32, backend: b)
      k1 = Nx.iota({2, 1, 3, 3}, type: :f32, backend: b) |> Nx.divide(18.0) |> Nx.subtract(0.5)
      b1 = Nx.tensor([0.1, -0.1], type: :f32, backend: b) |> Nx.reshape({1, 2, 1, 1})

      x =
        input
        |> Nx.conv(k1, padding: :same)
        |> Nx.add(b1)
        |> Nx.max(0)
        |> Nx.reshape({1, 2 * 8 * 8})

      k2 = Nx.iota({128, 4}, type: :f32, backend: b) |> Nx.divide(512.0) |> Nx.subtract(0.25)
      b2 = Nx.tensor([0.0, 0.0, 0.0, 0.0], type: :f32, backend: b)
      logits = x |> Nx.dot(k2) |> Nx.add(b2)

      values =
        logits |> Nx.to_flat_list() |> Enum.map(&Float.round(&1, 2)) |> inspect()

      total = logits |> Nx.sum() |> Nx.to_number() |> Float.round(2)
      {"#{values}, sum=#{total}", nil}
    rescue
      e -> {nil, Exception.message(e)}
    catch
      kind, reason -> {nil, "#{kind}: #{inspect(reason)}"}
    end
  end
end
