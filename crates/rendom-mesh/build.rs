fn main() {
    let path = "../../Cargo.lock";
    println!("cargo:rerun-if-changed={path}");
    let lock = std::fs::read_to_string(path).expect("workspace Cargo.lock");
    let mut versions = lock.split("[[package]]").filter_map(|package| {
        let package = package.trim_start().strip_prefix("name = \"meshopt\"")?;
        package.lines().find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
    });
    let version = versions.next().expect("meshopt version in Cargo.lock");
    assert!(versions.next().is_none(), "select rendom-mesh's meshopt version from Cargo.lock");
    println!("cargo:rustc-env=RENDOM_MESHOPT_VERSION={version}");
}
