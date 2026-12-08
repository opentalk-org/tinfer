{pkgs}: pkgs.mkShell {
  packages = [pkgs.cargo pkgs.rustc pkgs.gcc pkgs.pkg-config pkgs.uv pkgs.ffmpeg-headless];
  buildInputs = [pkgs.espeak-ng];
  LIBRARY_PATH = "${pkgs.espeak-ng}/lib";
}
