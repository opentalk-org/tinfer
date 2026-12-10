# Shell for building and testing the CUDA runtime.
{pkgs}: let
  cuda = import ./cuda-toolkit.nix {inherit pkgs;};
in
  (import ./devshell.nix {inherit pkgs;}).overrideAttrs (old: {
    nativeBuildInputs = old.nativeBuildInputs ++ [cuda.toolkit];
    CUDA_HOME = "${cuda.toolkit}";
    CUDA_PATH = "${cuda.toolkit}";
    LD_LIBRARY_PATH = "${old.LD_LIBRARY_PATH}:${cuda.libraryPath}:${cuda.toolkit}/lib";
  })
