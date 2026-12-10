{pkgs}: pkgs.mkShell {
  packages = [pkgs.cargo pkgs.rustc pkgs.gcc pkgs.pkg-config pkgs.uv pkgs.ffmpeg-headless];
  buildInputs = [pkgs.espeak-ng];
  LIBRARY_PATH = "${pkgs.espeak-ng}/lib";
  # The MP3 and Opus encoders are loaded by name when a response first needs them.
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [pkgs.lame pkgs.libopus];
}
