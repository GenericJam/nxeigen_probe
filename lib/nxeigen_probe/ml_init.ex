defmodule NxeigenProbe.MLInit do
  @moduledoc """
  Picks the right Nx backend for this build. Called from
  `Mob.App.on_start/0` once the app and its deps have started.

  On iOS device + simulator: EMLX (Apple's MLX, statically linked into the
  app via mob_dev's MLX integration). Falls back to `Nx.BinaryBackend`
  (pure Elixir) when the NIF can't load — keeps the app running even if
  MLX isn't available on this build (e.g. an Android build that hasn't
  cross-compiled MLX yet).

  The default device is `:cpu` because v1 of the EMLX iOS integration
  ships CPU-only. Update to `:gpu` once the Metal variant lands.
  """
  require Logger

  @doc "Configure the global Nx backend. Returns the chosen backend module."
  def configure do
    case Application.ensure_all_started(:emlx) do
      {:ok, _} ->
        Nx.global_default_backend({EMLX.Backend, device: :cpu})
        Logger.info("Nx backend: EMLX (cpu)")
        EMLX.Backend

      {:error, reason} ->
        Logger.warning("EMLX failed to start: #{inspect(reason)}; using Nx.BinaryBackend")
        Nx.global_default_backend(Nx.BinaryBackend)
        Nx.BinaryBackend
    end
  end
end
