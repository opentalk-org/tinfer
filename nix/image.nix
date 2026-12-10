{pkgs, server}: pkgs.dockerTools.buildLayeredImage {
  name = "tinfer";
  tag = "latest";
  contents = [server pkgs.ffmpeg-headless pkgs.cacert];
  extraCommands = ''
    mkdir -p etc/tinfer
    cp ${../deploy/config.yaml} etc/tinfer/config.yaml
  '';
  config = {
    Cmd = ["${server}/bin/tinfer" "/etc/tinfer/config.yaml"];
    ExposedPorts = {"8000/tcp" = {}; "50051/tcp" = {};};
    # The NVIDIA container runtime mounts the host's driver libraries into these directories,
    # which a Nix-built program does not search by itself.
    Env = [
      "LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu"
      "NVIDIA_VISIBLE_DEVICES=all"
      "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
    ];
  };
}
