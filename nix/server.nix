{pkgs}: let
  cuda = import ./cuda-toolkit.nix {inherit pkgs;};
in
  pkgs.rustPlatform.buildRustPackage {
    pname = "tinfer";
    version = "0.1.0";
    src = pkgs.lib.cleanSourceWith {
      src = ../tinfer;
      filter = path: type:
        builtins.baseNameOf path != "target" && pkgs.lib.cleanSourceFilter path type;
    };
    cargoLock.lockFile = ../tinfer/Cargo.lock;
    buildFeatures = ["cuda"];
    nativeBuildInputs = [pkgs.pkg-config pkgs.makeWrapper cuda.toolkit];
    buildInputs = [pkgs.espeak-ng] ++ cuda.headers;
    CUDA_HOME = "${cuda.toolkit}";
    # The tests of the CUDA runtime need a GPU, which the build sandbox does not have.
    doCheck = false;
    postFixup = ''
      wrapProgram $out/bin/tinfer --prefix LD_LIBRARY_PATH : ${cuda.libraryPath}:${pkgs.lib.makeLibraryPath [pkgs.lame pkgs.libopus]}
    '';
  }
