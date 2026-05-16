defmodule NxeigenProbe.MixProject do
  use Mix.Project

  def project do
    [
      app: :nxeigen_probe,
      version: "0.1.0",
      elixir: "~> 1.18",
      start_permanent: false,
      deps: deps(),
      erlc_paths: ["src"],
      erlc_options: [:debug_info]
    ]
  end

  def application do
    [extra_applications: [:logger, :nx_vulkan]]
  end

  defp deps do
    [
      # Apple GPU / Neural Engine on iOS, Metal on Mac.
      {:emlx, "~> 0.2"},
      # Mob framework — clone from github.com/GenericJam/mob and point
      # the :mob_dir in mob.exs at your local checkout. Use the
      # android-camera-frames branch (or later) for live frame stream
      # support on Android.
      {:mob, github: "GenericJam/mob", branch: "android-camera-frames"},
      {:mob_dev, github: "GenericJam/mob_dev", only: :dev, runtime: false},
      {:ecto_sqlite3, "~> 0.18"},
      {:nx, "~> 0.10"},
      # NxEigen — historical: this project started as a probe of
      # Nx-over-Eigen on mobile (hence the name). Still here as the
      # comparison point for the MNIST screen; YOLO pivoted to
      # EMLX/NxVulkan because Eigen is CPU-only.
      {:nx_eigen, "~> 0.1"},
      {:axon, "~> 0.7"},
      # Vulkan compute Nx backend for Android (and Mac/Linux/Windows
      # via the standard Vulkan loader). See:
      #   https://github.com/GenericJam/nx_vulkan/blob/main/docs/mob_integration.md
      {:nx_vulkan, github: "GenericJam/nx_vulkan"}
    ]
  end
end
