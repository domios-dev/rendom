fn main() {
    let tools = std::env::var("ART_TOOLS").unwrap_or("C:/Developer/art-engine-refs/tools".into());
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-env-changed=ART_TOOLS");
    println!("cargo:rustc-env=ART_TOOLS={tools}");
    cc::Build::new()
        .cpp(true).std("c++17").warnings(false)
        .include(format!("{tools}/slang-2026.24.2/include"))
        .include(format!("{tools}/vulkan-1.4.370.0/Include"))
        .file("src/shim.cpp")
        .compile("shim");
}
