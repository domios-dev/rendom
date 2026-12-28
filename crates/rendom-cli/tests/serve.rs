//! Integration tests for `rendom serve`: warm persistent engine, GPU mesh/BLAS/shader/picture
//! residency, bit-for-bit SHA-256 parity with cold `rendom frame`, live edit pixel diffs,
//! asset invalidation, and graceful error recovery.

use rendom_core::Digest;
use rendom_mesh::Bytes;
use rendom_output::read_png;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, BufWriter, Lines, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const STONE_GLB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/mesh/stone.glb");

struct ServeProc {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    lines: Lines<BufReader<ChildStdout>>,
}

impl ServeProc {
    fn start(cwd: &Path, args: &[&str]) -> (Self, Value) {
        let program = env!("CARGO_BIN_EXE_rendom");
        let mut child = Command::new(program)
            .arg("serve")
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn rendom serve");
        let stdin = Some(BufWriter::new(child.stdin.take().unwrap()));
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let first_line = lines
            .next()
            .expect("serve exited before ready line")
            .expect("read ready line");
        let ready: Value = serde_json::from_str(&first_line)
            .unwrap_or_else(|e| panic!("invalid ready JSON: {e}\nline: {first_line}"));
        (Self { child, stdin, lines }, ready)
    }

    fn send(&mut self, line: &str) -> Value {
        let stdin = self.stdin.as_mut().expect("stdin already closed");
        writeln!(stdin, "{line}").expect("write request");
        stdin.flush().expect("flush request");
        let resp = self
            .lines
            .next()
            .expect("serve exited unexpectedly")
            .expect("read response line");
        serde_json::from_str(&resp)
            .unwrap_or_else(|e| panic!("invalid response JSON: {e}\nline: {resp}"))
    }

    fn close_stdin_and_wait(mut self) -> std::process::ExitStatus {
        drop(self.stdin.take());
        self.child.wait().expect("wait for serve exit")
    }
}

impl Drop for ServeProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    Digest::of(&bytes).to_string()
}

fn diff_pixels(a_path: &Path, b_path: &Path) -> usize {
    let a = read_png(a_path).expect("read png a");
    let b = read_png(b_path).expect("read png b");
    assert_eq!(a.size(), b.size());
    let pa = a.to_srgb_rgb8().unwrap();
    let pb = b.to_srgb_rgb8().unwrap();
    let ba = pa.pixels().as_u8().unwrap();
    let bb = pb.pixels().as_u8().unwrap();
    ba.chunks_exact(3)
        .zip(bb.chunks_exact(3))
        .filter(|(x, y)| x != y)
        .count()
}

fn make_scene(
    stone_a_digest: &str,
    stone_b_digest: &str,
    stone_a_at: [f64; 3],
    stone_a_yaw: f64,
    cam_pos: [f64; 3],
    tint_rgb: [f64; 3],
) -> String {
    serde_json::to_string_pretty(&json!({
        "schema": "rendom.scene/1",
        "name": "serve_test",
        "frame": [540, 960],
        "seed": 7,
        "objects": [
            {
                "name": "floor",
                "class": "stage",
                "size": [30.0, 30.0, 0.2],
                "at": [0.0, 0.0, -0.1],
                "look": "ground",
                "build": {"kind": "plane"}
            },
            {
                "name": "rock_a",
                "class": "free",
                "size_reason": "test mesh",
                "size": [1.4, 1.4, 1.4],
                "at": stone_a_at,
                "yaw": stone_a_yaw,
                "look": "painted",
                "build": {
                    "kind": "mesh",
                    "file": "stone_a.glb",
                    "digest": stone_a_digest
                }
            },
            {
                "name": "rock_b",
                "class": "free",
                "size_reason": "test mesh",
                "size": [1.0, 1.0, 1.0],
                "at": [1.2, 0.6, 0.5],
                "look": "film_mat",
                "build": {
                    "kind": "mesh",
                    "file": "stone_b.glb",
                    "digest": stone_b_digest
                }
            }
        ],
        "looks": {
            "ground": {
                "kind": "material.plain",
                "values": {"colour": [0.06, 0.07, 0.09], "roughness": 0.7}
            },
            "painted": {
                "kind": "material.plain",
                "values": {"colour": tint_rgb, "roughness": 0.65}
            },
            "film_mat": {
                "kind": "material.film",
                "surface": "tint.slang",
                "values": {"tint": [0.25, 0.55, 0.75]}
            },
            "sun": {
                "kind": "light.key",
                "values": {"direction": [-0.45, -0.65, 0.61], "colour": [2.8, 2.6, 2.3], "strength": 1.8}
            },
            "sky": {
                "kind": "light.sky",
                "values": {"low": [0.08, 0.11, 0.16], "high": [0.02, 0.03, 0.06]}
            }
        },
        "shots": [{
            "name": "main",
            "from": 0,
            "to": 2,
            "shutter": 0,
            "camera": [{
                "at": 0,
                "pos": cam_pos,
                "target": [0.0, 0.0, 0.6],
                "vfov": 36.0
            }]
        }]
    }))
    .unwrap()
}

/// Builds a minimal valid glTF 2.0 `.glb` containing a skewed 4-face pyramid whose apex sits at `peak_x`.
fn pyramid_glb(peak_x: f32) -> Vec<u8> {
    // 5 vertices, 6 triangles (4 sides + 2 base); apex shifts in X so the normalized shape visibly changes.
    let positions: [[f32; 3]; 5] = [
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
        [peak_x, 1.0, 0.0],
    ];
    let indices: [u32; 18] = [
        0, 1, 4,
        1, 2, 4,
        2, 3, 4,
        3, 0, 4,
        0, 3, 2,
        0, 2, 1,
    ];
    let mut bin = Vec::new();
    for p in &positions {
        for &f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for &i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let json_obj = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": idx_offset},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": indices.len() * 4}
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": [-0.5, 0.0, -0.5],
                "max": [0.5, 1.0, 0.5]
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR"
            }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&json_obj).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes()); // BIN
    glb.extend_from_slice(&bin);
    glb
}

fn setup_mesh_film(dir: &Path) -> (String, String) {
    let stone_a = dir.join("stone_a.glb");
    let stone_b = dir.join("stone_b.glb");
    std::fs::copy(STONE_GLB, &stone_a).unwrap();
    std::fs::write(&stone_b, pyramid_glb(-0.45)).unwrap();
    let d_a = rendom_mesh::digest(&Bytes::read(&stone_a).unwrap()).to_string();
    let d_b = rendom_mesh::digest(&Bytes::read(&stone_b).unwrap()).to_string();
    std::fs::write(
        dir.join("time.json"),
        r#"{"rate": [24, 1], "end": 96000, "strikes": {}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("tint.slang"),
        r#"import film;
import hit;
import names;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    return plainSurface(filmValue3(LOOK_TINT), 0.5, hit.normal);
}
"#,
    )
    .unwrap();
    let scene = make_scene(&d_a, &d_b, [-0.8, 0.0, 0.7], 0.0, [0.0, -5.5, 1.8], [0.85, 0.25, 0.15]);
    std::fs::write(dir.join("scene.json"), scene).unwrap();
    (d_a, d_b)
}

#[test]
fn serve_matches_cold_frame_bit_for_bit_reuses_vram_caches_and_recovers_from_errors() {
    let dir = tempfile::tempdir().unwrap();
    let (d_a, d_b) = setup_mesh_film(dir.path());
    let program = env!("CARGO_BIN_EXE_rendom");

    // 1. Render cold reference with `rendom frame`.
    let cold = Command::new(program)
        .args([
            "frame",
            "--scene",
            "scene.json",
            "--at",
            "0f",
            "--quality",
            "draft",
            "--samples",
            "4",
            "--out",
            "out/cold.png",
        ])
        .current_dir(dir.path())
        .output()
        .expect("run cold rendom frame");
    assert!(
        cold.status.success(),
        "cold frame failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cold.stdout),
        String::from_utf8_lossy(&cold.stderr)
    );
    let cold_sha = sha256_file(&dir.path().join("out/cold.png"));

    // 2. Start persistent `rendom serve` and verify ready envelope.
    let (mut serve, ready) = ServeProc::start(
        dir.path(),
        &["--scene", "scene.json", "--quality", "draft", "--samples", "4"],
    );
    assert_eq!(ready["ok"], true, "ready: {ready}");
    assert_eq!(ready["command"], "serve");
    assert_eq!(ready["data"]["ready"], true);

    // 3. First warm request: must be bit-for-bit identical (SHA-256) to cold `rendom frame`,
    // with 0 shaders compiled, 0 meshes reloaded, 0 static BLASes built!
    let r1 = serve.send(r#"{"at": "0f", "out": "out/serve_base.png"}"#);
    assert_eq!(r1["ok"], true, "r1: {r1}");
    assert_eq!(r1["data"]["warm"], true);
    assert_eq!(r1["data"]["check"]["verdict"], "pass");
    assert_eq!(r1["data"]["reloaded"]["shaders_compiled"], 0, "r1: {r1}");
    assert_eq!(r1["data"]["reloaded"]["meshes_loaded"], 0, "r1: {r1}");
    assert_eq!(r1["data"]["reloaded"]["blas_built"], 0, "r1: {r1}");
    assert_eq!(r1["data"]["reloaded"]["meshes_bundle_hit"], true, "r1: {r1}");
    assert!(r1["data"]["reloaded"]["shaders_cached"].as_u64().unwrap() > 0);
    assert_eq!(r1["data"]["reloaded"]["meshes_cached"], 2, "r1: {r1}");
    assert_eq!(r1["data"]["reloaded"]["blas_cached"], 2, "r1: {r1}");
    assert!(r1["data"]["timings"]["wall_ms"].as_f64().unwrap() > 0.0);
    let base_sha = sha256_file(&dir.path().join("out/serve_base.png"));
    assert_eq!(base_sha, cold_sha, "serve PNG must be bit-for-bit identical to cold rendom frame");

    // 4. Edit pose/transform (move + rotate rock_a): real pixel diff, 0 shaders compiled, 0 meshes reloaded, 0 BLAS rebuilt.
    std::fs::write(
        dir.path().join("scene.json"),
        make_scene(&d_a, &d_b, [-0.1, -0.4, 0.9], 45.0, [0.0, -5.5, 1.8], [0.85, 0.25, 0.15]),
    )
    .unwrap();
    let r_pose = serve.send(r#"{"at": "0f", "out": "out/serve_pose.png"}"#);
    assert_eq!(r_pose["ok"], true, "r_pose: {r_pose}");
    assert_eq!(r_pose["data"]["reloaded"]["scene"], true);
    assert_eq!(r_pose["data"]["reloaded"]["shaders_compiled"], 0, "r_pose: {r_pose}");
    assert_eq!(r_pose["data"]["reloaded"]["meshes_loaded"], 0, "r_pose: {r_pose}");
    assert_eq!(r_pose["data"]["reloaded"]["blas_built"], 0, "r_pose: {r_pose}");
    assert_eq!(r_pose["data"]["reloaded"]["meshes_bundle_hit"], true, "r_pose: {r_pose}");
    let pose_diff = diff_pixels(
        &dir.path().join("out/serve_base.png"),
        &dir.path().join("out/serve_pose.png"),
    );
    assert!(pose_diff > 100, "pose edit must produce real pixel diff, got {pose_diff}");

    // 5. Edit camera: real pixel diff, 0 shaders compiled, 0 meshes reloaded, 0 BLAS rebuilt.
    std::fs::write(
        dir.path().join("scene.json"),
        make_scene(&d_a, &d_b, [-0.1, -0.4, 0.9], 45.0, [1.6, -4.8, 2.4], [0.85, 0.25, 0.15]),
    )
    .unwrap();
    let r_cam = serve.send(r#"{"at": "0f", "out": "out/serve_cam.png"}"#);
    assert_eq!(r_cam["ok"], true, "r_cam: {r_cam}");
    assert_eq!(r_cam["data"]["reloaded"]["shaders_compiled"], 0, "r_cam: {r_cam}");
    assert_eq!(r_cam["data"]["reloaded"]["meshes_loaded"], 0, "r_cam: {r_cam}");
    assert_eq!(r_cam["data"]["reloaded"]["blas_built"], 0, "r_cam: {r_cam}");
    let cam_diff = diff_pixels(
        &dir.path().join("out/serve_pose.png"),
        &dir.path().join("out/serve_cam.png"),
    );
    assert!(cam_diff > 100, "camera edit must produce real pixel diff, got {cam_diff}");

    // 6. Edit looks.<name>.values colour: real pixel diff, 0 shaders compiled, 0 meshes reloaded, 0 BLAS rebuilt.
    std::fs::write(
        dir.path().join("scene.json"),
        make_scene(&d_a, &d_b, [-0.1, -0.4, 0.9], 45.0, [1.6, -4.8, 2.4], [0.10, 0.85, 0.35]),
    )
    .unwrap();
    let r_col = serve.send(r#"{"at": "0f", "out": "out/serve_col.png"}"#);
    assert_eq!(r_col["ok"], true, "r_col: {r_col}");
    assert_eq!(r_col["data"]["reloaded"]["shaders_compiled"], 0, "r_col: {r_col}");
    assert_eq!(r_col["data"]["reloaded"]["meshes_loaded"], 0, "r_col: {r_col}");
    assert_eq!(r_col["data"]["reloaded"]["blas_built"], 0, "r_col: {r_col}");
    let col_diff = diff_pixels(
        &dir.path().join("out/serve_cam.png"),
        &dir.path().join("out/serve_col.png"),
    );
    assert!(col_diff > 100, "colour edit must produce real pixel diff, got {col_diff}");

    // 7. Also verify cold parity AFTER edits!
    let cold_after = Command::new(program)
        .args([
            "frame",
            "--scene",
            "scene.json",
            "--at",
            "0f",
            "--quality",
            "draft",
            "--samples",
            "4",
            "--out",
            "out/cold_col.png",
        ])
        .current_dir(dir.path())
        .output()
        .expect("run cold rendom frame after edits");
    assert!(cold_after.status.success());
    assert_eq!(
        sha256_file(&dir.path().join("out/serve_col.png")),
        sha256_file(&dir.path().join("out/cold_col.png")),
        "warm edited PNG must match cold rendom frame bit-for-bit"
    );

    // 8. Edit film .slang shader on disk -> only affected shader recompiles; meshes/BLAS stay cached!
    std::fs::write(
        dir.path().join("tint.slang"),
        r#"import film;
import hit;
import names;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    return plainSurface(float3(0.95, 0.75, 0.05), 0.3, hit.normal);
}
"#,
    )
    .unwrap();
    let r_shader = serve.send(r#"{"at": "0f", "out": "out/serve_shader.png"}"#);
    assert_eq!(r_shader["ok"], true, "r_shader: {r_shader}");
    assert!(
        r_shader["data"]["reloaded"]["shaders_compiled"].as_u64().unwrap() >= 1,
        "modified .slang shader must recompile: {r_shader}"
    );
    assert_eq!(r_shader["data"]["reloaded"]["meshes_loaded"], 0, "r_shader: {r_shader}");
    assert_eq!(r_shader["data"]["reloaded"]["blas_built"], 0, "r_shader: {r_shader}");
    let shader_diff = diff_pixels(
        &dir.path().join("out/serve_col.png"),
        &dir.path().join("out/serve_shader.png"),
    );
    assert!(shader_diff > 50, "shader edit must change pixels, got {shader_diff}");

    // 8b. Edit ONLY stone_b.glb on disk -> stone_a stays cached in CPU+VRAM, only stone_b reloads & rebuilds BLAS!
    // Sleep briefly so Windows filesystem mtime ticks forward even on coarse timestamp granularity,
    // and change file content + size (extra vertices/height) so both stamp and digest differ.
    let stone_b_path = dir.path().join("stone_b.glb");
    let tall_glb = pyramid_glb(0.45);
    std::fs::write(&stone_b_path, &tall_glb).unwrap();
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&stone_b_path) {
        let _ = f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5));
    }
    let d_b2 = rendom_mesh::digest(&Bytes::read(&stone_b_path).unwrap()).to_string();
    assert_ne!(d_b2, d_b);
    std::fs::write(
        dir.path().join("scene.json"),
        make_scene(&d_a, &d_b2, [-0.1, -0.4, 0.9], 45.0, [1.6, -4.8, 2.4], [0.10, 0.85, 0.35]),
    )
    .unwrap();
    let r_glb = serve.send(r#"{"at": "0f", "out": "out/serve_glb.png"}"#);
    assert_eq!(r_glb["ok"], true, "r_glb: {r_glb}");
    assert_eq!(r_glb["data"]["reloaded"]["shaders_compiled"], 0, "r_glb: {r_glb}");
    assert_eq!(r_glb["data"]["reloaded"]["meshes_cached"], 1, "unchanged stone_a must stay cached: {r_glb}");
    assert_eq!(r_glb["data"]["reloaded"]["meshes_loaded"], 1, "modified stone_b must reload: {r_glb}");
    assert_eq!(r_glb["data"]["reloaded"]["blas_cached"], 1, "unchanged stone_a BLAS must stay cached: {r_glb}");
    assert_eq!(r_glb["data"]["reloaded"]["blas_built"], 1, "modified stone_b BLAS must rebuild: {r_glb}");
    let glb_diff = diff_pixels(
        &dir.path().join("out/serve_shader.png"),
        &dir.path().join("out/serve_glb.png"),
    );
    assert!(glb_diff > 50, "glb edit must change pixels, got {glb_diff}");

    // 9. Broken JSON edit in scene.json returns error envelope cleanly without crashing; next fixed edit succeeds.
    std::fs::write(dir.path().join("scene.json"), "{ not valid json !!!").unwrap();
    let r_broken_scene = serve.send(r#"{"at": "0f", "out": "out/broken.png"}"#);
    assert_eq!(r_broken_scene["ok"], false, "expected error for broken scene: {r_broken_scene}");
    assert!(r_broken_scene["error"]["code"].is_string());

    // Malformed request JSON on stdin also returns error envelope cleanly and stays alive.
    let r_broken_req = serve.send("{bad json line");
    assert_eq!(r_broken_req["ok"], false, "expected error for bad request: {r_broken_req}");
    assert_eq!(r_broken_req["error"]["code"], "cli.usage");

    // Restore valid scene.json -> next request succeeds cleanly (using simple flag syntax too!).
    std::fs::write(
        dir.path().join("scene.json"),
        make_scene(&d_a, &d_b2, [-0.1, -0.4, 0.9], 45.0, [1.6, -4.8, 2.4], [0.10, 0.85, 0.35]),
    )
    .unwrap();
    let r_recovered = serve.send("--at 0f --out out/serve_recovered.png");
    assert_eq!(r_recovered["ok"], true, "r_recovered: {r_recovered}");
    assert_eq!(r_recovered["data"]["reloaded"]["meshes_cached"], 2, "r_recovered: {r_recovered}");
    assert_eq!(r_recovered["data"]["reloaded"]["meshes_loaded"], 0, "r_recovered: {r_recovered}");
    assert_eq!(r_recovered["data"]["reloaded"]["blas_cached"], 2, "r_recovered: {r_recovered}");
    assert_eq!(r_recovered["data"]["reloaded"]["blas_built"], 0, "r_recovered: {r_recovered}");
    assert_eq!(
        sha256_file(&dir.path().join("out/serve_recovered.png")),
        sha256_file(&dir.path().join("out/serve_glb.png")),
    );

    // 10. Clean quit via JSON {"quit": true}.
    let q = serve.send(r#"{"quit": true}"#);
    assert_eq!(q["ok"], true, "quit: {q}");
    assert_eq!(q["data"]["quit"], true);
    let status = serve.close_stdin_and_wait();
    assert!(status.success(), "serve must exit 0 on quit");
}

#[test]
fn serve_exits_cleanly_on_eof() {
    let dir = tempfile::tempdir().unwrap();
    let _ = setup_mesh_film(dir.path());
    let (serve, ready) = ServeProc::start(
        dir.path(),
        &["--scene", "scene.json", "--quality", "clay"],
    );
    assert_eq!(ready["ok"], true, "ready: {ready}");
    assert_eq!(ready["data"]["ready"], true);
    let status = serve.close_stdin_and_wait();
    assert!(status.success(), "serve must exit 0 on EOF");
}

#[test]
fn serve_quiet_by_default_and_verbose_on_flag() {
    use std::io::Read;

    let dir = tempfile::tempdir().unwrap();
    let _ = setup_mesh_film(dir.path());
    let program = env!("CARGO_BIN_EXE_rendom");

    // 1. Default serve with an unread stderr pipe must not block across many frames,
    // and must emit only one startup line plus actual errors.
    let mut child = Command::new(program)
        .args(["serve", "--scene", "scene.json", "--quality", "clay"])
        .current_dir(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn quiet rendom serve");
    let mut stdin = BufWriter::new(child.stdin.take().unwrap());
    let mut stdout = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut stderr_pipe = child.stderr.take().unwrap();

    let ready: Value = serde_json::from_str(&stdout.next().unwrap().unwrap()).unwrap();
    assert_eq!(ready["ok"], true, "ready: {ready}");

    for i in 0..12u32 {
        let req = json!({"at": "0f", "out": format!("out/q_{i:02}.png"), "reload": false});
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let resp: Value = serde_json::from_str(&stdout.next().unwrap().unwrap()).unwrap();
        assert_eq!(resp["ok"], true, "frame {i}: {resp}");
    }

    // Trigger one error and verify it is logged on stderr.
    writeln!(stdin, "{{bad json").unwrap();
    stdin.flush().unwrap();
    let bad: Value = serde_json::from_str(&stdout.next().unwrap().unwrap()).unwrap();
    assert_eq!(bad["ok"], false, "expected error: {bad}");

    writeln!(stdin, r#"{{"quit": true}}"#).unwrap();
    stdin.flush().unwrap();
    let _ = stdout.next();
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    let mut stderr = String::new();
    stderr_pipe.read_to_string(&mut stderr).unwrap();
    let lines: Vec<&str> = stderr.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "quiet serve should emit 1 startup line + 1 error line, got {}:\n{stderr}",
        lines.len()
    );
    assert!(
        lines[0].starts_with("serve   ready:"),
        "expected startup line first, got: {}",
        lines[0]
    );
    assert!(
        lines[1].starts_with("error   cli.usage:"),
        "expected error line second, got: {}",
        lines[1]
    );

    // 2. With --verbose, per-frame progress lines return on stderr.
    let mut vchild = Command::new(program)
        .args(["serve", "--scene", "scene.json", "--quality", "clay", "--verbose"])
        .current_dir(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn verbose rendom serve");
    let mut vstdin = BufWriter::new(vchild.stdin.take().unwrap());
    let mut vstdout = BufReader::new(vchild.stdout.take().unwrap()).lines();
    let mut vstderr_pipe = vchild.stderr.take().unwrap();

    let vready: Value = serde_json::from_str(&vstdout.next().unwrap().unwrap()).unwrap();
    assert_eq!(vready["ok"], true, "vready: {vready}");

    writeln!(vstdin, r#"{{"at": "0f", "out": "out/v_00.png", "reload": false}}"#).unwrap();
    vstdin.flush().unwrap();
    let vresp: Value = serde_json::from_str(&vstdout.next().unwrap().unwrap()).unwrap();
    assert_eq!(vresp["ok"], true, "vresp: {vresp}");

    writeln!(vstdin, r#"{{"quit": true}}"#).unwrap();
    vstdin.flush().unwrap();
    let _ = vstdout.next();
    drop(vstdin);
    let vstatus = vchild.wait().unwrap();
    assert!(vstatus.success());

    let mut vstderr = String::new();
    vstderr_pipe.read_to_string(&mut vstderr).unwrap();
    assert!(vstderr.contains("gpu     "), "verbose stderr missing gpu:\n{vstderr}");
    assert!(vstderr.contains("graph   "), "verbose stderr missing graph:\n{vstderr}");
    assert!(vstderr.contains("output  "), "verbose stderr missing output:\n{vstderr}");
    assert!(vstderr.contains("cli     "), "verbose stderr missing cli:\n{vstderr}");
}
