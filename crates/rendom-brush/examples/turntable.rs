use rendom_brush::write_model_turntable_png;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: turntable BEFORE.glb AFTER.glb OUT.png [PANEL_PX]");
        std::process::exit(2);
    }
    let before = rendom_model::read(Path::new(&args[1])).expect("read before glb");
    let after = rendom_model::read(Path::new(&args[2])).expect("read after glb");
    let panel: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
    let sz = write_model_turntable_png(Path::new(&args[3]), &before, &after, panel).expect("write turntable");
    println!("wrote {} ({}x{})", args[3], sz[0], sz[1]);
}
