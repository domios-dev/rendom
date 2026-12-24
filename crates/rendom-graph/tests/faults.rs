//! What happens when the card fails. In its own process, because the device does not survive it. One test, because
//! there is one device per process and the steps build on each other.
use rendom_gpu::*;
use rendom_graph::*;
use rendom_shader::{Compiler, ShaderSource};

const FILL: &str = "RWStructuredBuffer<uint> o; [shader(\"compute\")] [numthreads(64, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = i.x + 5; }";

fn open() -> (Device, Kernel, Runner) {
    let gpu = Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap();
    let k = gpu
        .kernel(
            &Compiler::new()
                .compile(&ShaderSource::text("fill.slang", FILL))
                .unwrap(),
        )
        .unwrap();
    let r = Runner::new(&gpu);
    (gpu, k, r)
}

fn frame(k: &Kernel, size: u64) -> (Graph, Readback) {
    let mut g = Graph::new("frame 7");
    let o = g.temp_buffer("stones", size);
    g.pass("fill", k)
        .write("o", o)
        .threads([(size / 4) as u32, 1, 1]);
    let back = g.read_back(o);
    (g, back)
}

fn good(r: &mut Runner, k: &Kernel) {
    let (g, back) = frame(k, 4096);
    assert_eq!(r.run(g).unwrap().values::<u32>(back).unwrap()[1000], 1005);
}

fn check(e: Error, code: &str, words: &[&str]) {
    assert_eq!(e.code, code, "{e}");
    assert!(!e.next_step.is_empty());
    for w in words {
        assert!(e.message.contains(w), "'{w}' is missing in: {e}");
    }
    assert!(serde_json::to_string(&e).unwrap().contains(code));
}

#[test]
fn failures_are_errors_and_never_pictures() {
    let (gpu, k, mut r) = open();
    good(&mut r, &k);
    check(
        Device::new(DeviceOptions::default()).err().unwrap(),
        "gpu.device_exists",
        &[],
    );

    // the driver says no; then the frame can be tried again
    gpu.inject(Fault::RefuseAllocation);
    let (g, _) = frame(&k, 8192);
    let e = r.start(g).err().unwrap();
    assert!(e.place.as_ref().unwrap().file.ends_with("faults.rs"));
    check(e, "gpu.out_of_memory", &["frame 7", "stones", "MB"]);
    let (g, _) = frame(&k, 8192);
    r.run(g).unwrap();
    // more than the card has: refused before the driver is asked, so that Windows does not start to swap
    check(
        gpu.buffer("mountain", 1 << 40, Memory::Device)
            .err()
            .unwrap(),
        "gpu.out_of_memory",
        &["mountain", "1048576 MB"],
    );
    let (used, budget) = gpu.memory_use();
    check(
        gpu.buffer("hill", budget - used + (1 << 30), Memory::Device)
            .err()
            .unwrap(),
        "gpu.out_of_memory",
        &["hill"],
    );
    good(&mut r, &k);

    // lost while a frame is waited for, with another one behind it
    // large enough that the card is still busy when `finish` asks: a frame that is done is not waited for
    let (a, b) = (frame(&k, 1 << 23).0, frame(&k, 4096).0);
    let (a, b) = (r.start(a).unwrap(), r.start(b).unwrap());
    gpu.inject(Fault::LoseDeviceAtWait);
    check(
        r.finish(a).err().unwrap(),
        "gpu.device_lost",
        &["frame 7", "("], // in brackets the pass, or the copy behind it
    );
    check(r.finish(b).err().unwrap(), "gpu.device_lost", &[]);
    check(
        r.start(frame(&k, 4096).0).err().unwrap(),
        "gpu.device_lost",
        &[],
    );
    check(
        gpu.buffer("b", 16, Memory::Device).err().unwrap(),
        "gpu.device_lost",
        &[],
    );
    check(gpu.wait_idle().unwrap_err(), "gpu.device_lost", &[]);

    // the next step in the message works: drop everything, open again
    drop((gpu, k, r));
    let (gpu, k, mut r) = open();
    good(&mut r, &k);
    gpu.inject(Fault::LoseDeviceAtSubmit);
    check(
        r.start(frame(&k, 4096).0).err().unwrap(),
        "gpu.device_lost",
        &["frame 7"],
    );
    drop((gpu, k, r));

    // a broken rule, on purpose: the validation layer is really listening, and its word stops the frame
    let (gpu, k, mut r) = open();
    good(&mut r, &k);
    let b = gpu.buffer("b", 64, Memory::Device).unwrap();
    let mut c = gpu.commands().unwrap();
    c.mark(&b, 2, 1); // offsets are multiples of 4
    gpu.submit(c).unwrap();
    check(
        r.run(frame(&k, 4096).0).err().unwrap(),
        "gpu.validation",
        &["vkCmdUpdateBuffer"],
    );
}
