fn main() {
    println!("cargo:rerun-if-changed=src/atlas_bridge.cpp");
    println!("cargo:rerun-if-changed=vendor/xatlas");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .define("XA_MULTITHREADED", "0")
        .define("NDEBUG", None)
        .warnings(false)
        .include("vendor/xatlas")
        .file("vendor/xatlas/xatlas.cpp")
        .file("src/atlas_bridge.cpp")
        .compile("rendom_xatlas");
}
