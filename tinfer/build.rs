use std::env;
use std::path::PathBuf;

fn main() {
    let protoc = protoc_bin_vendored::protoc_bin_path().expect("vendored protoc binary");
    let includes = protoc_bin_vendored::include_path().expect("vendored protobuf includes");
    // SAFETY: build scripts are single-threaded, so nothing reads the environment concurrently.
    unsafe { env::set_var("PROTOC", protoc) };
    tonic_build::configure()
        .compile_protos(&["proto/speech/v1/speech.proto"], &[PathBuf::from("proto"), includes])
        .expect("compile speech.v1 gRPC contract");
    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"));
        compile_kernels(&manifest);
    }
    println!("cargo:rerun-if-changed=proto/speech/v1/speech.proto");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
}

/// Compiles each `.cu` under `kernels/cuda` into a fatbin with machine code for the supported GPUs and PTX
/// for newer ones, and writes `kernels.rs` embedding them for the runtime to load.
fn compile_kernels(manifest: &std::path::Path) {
    let cuda_home = PathBuf::from(env::var_os("CUDA_HOME").expect("CUDA_HOME is required by cuda"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let directory = manifest.join("kernels/cuda");
    // A model with several kernel files keeps them in a folder of its own.
    let folders = std::fs::read_dir(&directory)
        .expect("read kernels directory")
        .map(|entry| entry.expect("kernels entry").path())
        .filter(|path| path.is_dir())
        .chain([directory.clone()]);
    let mut sources = folders
        .flat_map(|folder| std::fs::read_dir(folder).expect("read kernels folder"))
        .map(|entry| entry.expect("kernels entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "cu"))
        .collect::<Vec<_>>();
    sources.sort();
    let mut listing = String::from("pub const MODULES: &[(&str, &[u8])] = &[\n");
    for source in &sources {
        let name = source.file_stem().expect("kernel file name").to_string_lossy().into_owned();
        let fatbin = out.join(format!("{name}.fatbin"));
        let status = std::process::Command::new(cuda_home.join("bin/nvcc"))
            .args(["--fatbin", "-O3", "-std=c++17", "-I"])
            .arg(&directory)
            .args([
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_90,code=sm_90",
                "-gencode=arch=compute_120,code=[sm_120,compute_120]",
                "-o",
            ])
            .arg(&fatbin)
            .arg(source)
            .status()
            .expect("run nvcc");
        assert!(status.success(), "nvcc failed on {}", source.display());
        listing.push_str(&format!("    ({name:?}, include_bytes!({:?})),\n", fatbin.display().to_string()));
    }
    listing.push_str("];\n");
    std::fs::write(out.join("kernels.rs"), listing).expect("write kernels.rs");
    println!("cargo:rerun-if-changed={}", directory.display());
}
