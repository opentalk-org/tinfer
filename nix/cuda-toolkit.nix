# The CUDA pieces tinfer builds its kernels with and loads at run time.
{pkgs}: let
  cuda = pkgs.cudaPackages;
in {
  toolkit = pkgs.symlinkJoin {
    name = "cuda-toolkit";
    paths = [cuda.cuda_nvcc cuda.cuda_cudart cuda.cuda_cccl cuda.libcublas cuda.cuda_nvrtc];
  };
  # cudarc loads cuBLASLt at run time; it lives in the library output, not the toolkit join.
  # The driver library comes from the host: Nix programs find it in /run/opengl-driver/lib.
  libraryPath = "/run/opengl-driver/lib:${pkgs.lib.getLib cuda.libcublas}/lib";
}
