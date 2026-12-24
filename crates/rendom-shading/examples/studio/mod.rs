//! The photo studio shared by the example and the tests: a few objects, two lights, one picture.
#![allow(dead_code)]
use bytemuck::NoUninit;
use rendom_gpu::{Buffer, Device, DeviceOptions, Error, Format, ImageDesc, Kernel, Result, Speed};
use rendom_graph::{Graph, ImageId, Report, Runner};
use rendom_shader::{Compiler, ShaderSource};
use rendom_shading::{Look, params, slang_files};
use rendom_shading::{param_block, param_set};
use std::path::PathBuf;

param_block! {
    /// One light, far away.
    StudioLight {
        //                  unit                    range              key     rim
        azimuth:   number "degrees", -360.0 to 360.0, [-54.0, 150.0], "from where: 0 is behind the camera, 90 is right";
        elevation: number "degrees", -90.0 to 90.0, [43.0, 21.0], "how high it stands";
        size:      number "degrees", 0.1 to 90.0, [3.2, 7.0], "how wide it looks; wide lights give soft shadows";
        colour:     colour "linear", 0.0 to 1.0, [[1.0, 0.88, 0.73], [0.50, 0.70, 1.0]], "colour of the light";
        strength:  number "1", 0.0 to 1000.0, [1.08, 0.76], "what a white matte face turned to it shows";
        pool:      number "m", 0.05 to 100000.0, [2.1, 4.0], "radius of the pool of light on the stage";
    }
}
param_block! {
    /// What is behind everything.
    StudioSky {
        low:  colour "linear", 0.0 to 10.0, [[0.0200, 0.0300, 0.0470]], "at the horizon";
        high: colour "linear", 0.0 to 10.0, [[0.0020, 0.0031, 0.0050]], "above";
    }
}
param_set! {
    /// The light of the studio.
    StudioSet { key: StudioLight[0], rim: StudioLight[1], sky: StudioSky[0] }
}

pub const SLATE: u32 = 0;
pub const HONEY: u32 = 1;
pub const ROCK: u32 = 2;
pub const WATER: u32 = 3;
pub const PANE: u32 = 4;
pub const METAL: u32 = 5;
pub const NAMES: [&str; 6] = ["slate", "honey", "rock", "water", "pane", "metal"];

type V3 = [f32; 3];
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    a.map(|v| v / l)
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Three axes: a turn in space.
pub type Turn = [V3; 3];
pub const STRAIGHT: Turn = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// First about z, then about x, then about y; degrees.
pub fn turned(z: f32, x: f32, y: f32) -> Turn {
    let about = |axis: usize, d: f32, v: V3| {
        let (s, c) = d.to_radians().sin_cos();
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut o = v;
        o[a] = c * v[a] - s * v[b];
        o[b] = s * v[a] + c * v[b];
        o
    };
    STRAIGHT.map(|v| about(1, y, about(0, x, about(2, z, v))))
}
pub fn apply(t: &Turn, v: V3) -> V3 {
    [0, 1, 2].map(|i| t[0][i] * v[0] + t[1][i] * v[1] + t[2][i] * v[2])
}

#[repr(C)]
#[derive(Clone, Copy, Debug, NoUninit)]
pub struct Object {
    pub centre: V3,
    pub shape: u32,
    pub half: V3,
    pub material: u32,
    /// Where the pattern is held, from the centre, in the space of the piece.
    pub anchor: V3,
    pub seed: u32,
    pub turn: Turn,
}

impl Object {
    pub fn block(material: u32, seed: u32, size: V3, centre: V3) -> Self {
        Object {
            centre,
            shape: 0,
            half: size.map(|s| 0.5 * s),
            material,
            anchor: [0.0; 3],
            seed,
            turn: STRAIGHT,
        }
    }
    pub fn ball(material: u32, seed: u32, radius: f32, centre: V3) -> Self {
        Object {
            shape: 1,
            half: [radius; 3],
            ..Self::block(material, seed, [0.0; 3], centre)
        }
    }
    pub fn lake(seed: u32) -> Self {
        Object {
            shape: 2,
            ..Self::block(WATER, seed, [0.0; 3], [0.0; 3])
        }
    }
    pub fn turn(self, turn: Turn) -> Self {
        Object { turn, ..self }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: V3,
    pub forward: V3,
    pub up: V3,
    /// Height of the view at one metre.
    pub view: f32,
}

impl Camera {
    pub fn look(eye: V3, at: V3, degrees: f32) -> Self {
        let forward = unit([at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]]);
        let up = if forward[2].abs() > 0.99 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        Camera {
            eye,
            forward,
            up: unit(cross(cross(forward, up), forward)),
            view: 2.0 * (0.5 * degrees.to_radians()).tan(),
        }
    }
    /// The same view after the world was turned and moved.
    pub fn moved(self, t: &Turn, by: V3) -> Self {
        Camera {
            eye: add(apply(t, self.eye), by),
            forward: apply(t, self.forward),
            up: apply(t, self.up),
            view: self.view,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Shot {
    pub objects: Vec<Object>,
    pub camera: Camera,
    pub size: (u32, u32),
    pub samples: u32,
    pub bounces: u32,
    pub time: f32,
    pub film_frame: u32,
    pub white: bool,
    /// 0 is right; 1 takes the pattern from the world, 2 divides it by the size of the piece.
    pub pattern: u32,
    pub fade: bool,
    pub plain: bool,
    /// The pools of light are larger by this factor.
    pub stage: f32,
}

impl Shot {
    pub fn new(objects: Vec<Object>, camera: Camera) -> Self {
        Shot {
            objects,
            camera,
            size: (540, 960),
            samples: 16,
            bounces: 2,
            time: 0.0,
            film_frame: 0,
            white: false,
            pattern: 0,
            fade: true,
            plain: false,
            stage: 1.0,
        }
    }

    /// The camera further away from what it looks at, by a factor.
    pub fn away(mut self, factor: f32) -> Self {
        self.camera.eye = self.camera.eye.map(|v| v * factor);
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct FrameData {
    eye: V3,
    spread: f32,
    right: V3,
    time: f32,
    up: V3,
    first_sample: u32,
    forward: V3,
    samples: u32,
    size: [u32; 2],
    objects: u32,
    bounces: u32,
    white: u32,
    pattern: u32,
    fade: u32,
    stage: f32,
    plain: u32,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Finish {
    size: [u32; 2],
    small: [u32; 2],
    frame: u32,
    scale: f32,
    way: u32,
}

pub struct Picture {
    pub size: (u32, u32),
    /// Red, green, blue, 255 for each pixel, as in the PNG.
    pub pixels: Vec<[u8; 4]>,
    /// Light of the scene, before the finish. Only when asked for.
    pub light: Vec<[f32; 4]>,
    pub report: Report,
}

impl Picture {
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let bad = |e: String| {
            Error::new(
                "FILE",
                format!("Cannot write {}: {e}", path.display()),
                "Give a path that can be written.",
            )
        };
        let file = std::fs::File::create(path).map_err(|e| bad(e.to_string()))?;
        let mut e = png::Encoder::new(std::io::BufWriter::new(file), self.size.0, self.size.1);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        e.set_compression(png::Compression::Fast);
        let rgb: Vec<u8> = self
            .pixels
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        e.write_header()
            .and_then(|mut w| w.write_image_data(&rgb))
            .map_err(|e| bad(e.to_string()))
    }
}

pub struct Studio {
    pub gpu: Device,
    runner: Runner,
    compiler: Compiler,
    trace: Kernel,
    small: Kernel,
    blur: Kernel,
    last: Kernel,
    /// How many shaders had to be compiled, by Slang or by the driver, since the studio was opened.
    pub compiled: u32,
}

impl Studio {
    /// `cache`: a folder for compiled shaders; None is the usual one.
    pub fn open(speed: Speed, cache: Option<PathBuf>) -> Result<Studio> {
        let mut options = DeviceOptions {
            speed,
            ..Default::default()
        };
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/slang");
        let mut compiler = Compiler::new().include_dir(root);
        if let Some(c) = cache {
            options.cache = Some(c.join("pipelines"));
            compiler = compiler.cache_dir(Some(c.join("shaders")));
        }
        for (name, text) in slang_files() {
            compiler = compiler.library(name, &text);
        }
        compiler = compiler.library(
            "studio_params.slang",
            &params::slang_file::<StudioSet>("STUDIO"),
        );
        let gpu = Device::new(options)?;
        let mut compiled = 0;
        let mut kernel = |file: &str, part: &str| {
            Self::make(
                &gpu,
                &compiler,
                &mut compiled,
                &Self::source(file).define(part, 1),
            )
        };
        let (trace, small, blur, last) = (
            kernel("studio.slang", "TRACE")?,
            kernel("finish.slang", "SMALL")?,
            kernel("finish.slang", "BLUR")?,
            kernel("finish.slang", "LAST")?,
        );
        Ok(Studio {
            runner: Runner::new(&gpu),
            gpu,
            compiler,
            trace,
            small,
            blur,
            last,
            compiled,
        })
    }

    fn source(file: &str) -> ShaderSource {
        ShaderSource::file(format!(
            "{}/examples/studio/shaders/{file}",
            env!("CARGO_MANIFEST_DIR")
        ))
    }

    fn make(gpu: &Device, c: &Compiler, compiled: &mut u32, s: &ShaderSource) -> Result<Kernel> {
        let shader = c.compile(s)?;
        let k = gpu.kernel(&shader)?;
        *compiled += (!shader.from_cache || !k.from_cache()) as u32;
        if !shader.from_cache || !k.from_cache() {
            eprintln!(
                "{}: Slang {:.0} ms, driver {:.0} ms",
                shader.name,
                shader.time.as_secs_f64() * 1e3,
                k.time().as_secs_f64() * 1e3
            );
        }
        Ok(k)
    }

    /// Another shader with the library, for tests.
    pub fn kernel(&mut self, name: &str, text: &str) -> Result<Kernel> {
        Self::make(
            &self.gpu,
            &self.compiler,
            &mut self.compiled,
            &ShaderSource::text(name, text),
        )
    }

    /// Runs one kernel over `n` threads with a buffer `result` of `n` rows and whatever else it reads.
    pub fn compute<T: bytemuck::AnyBitPattern>(
        &mut self,
        k: &Kernel,
        n: u32,
        reads: &[(&str, &Buffer)],
    ) -> Result<Vec<T>> {
        let mut g = Graph::new(k.name());
        let result = g.temp_buffer("result", n as u64 * size_of::<T>() as u64);
        let ids: Vec<_> = reads.iter().map(|(name, b)| (*name, g.buffer(b))).collect();
        let mut p = g.pass("compute", k);
        for (name, id) in ids {
            p = p.read(name, id);
        }
        p.write("result", result).threads([n, 1, 1]);
        let back = g.read_back(result);
        self.runner.run(g)?.values(back)
    }

    pub fn draw(
        &mut self,
        shot: &Shot,
        look: &Look,
        studio: &StudioSet,
        keep_light: bool,
    ) -> Result<Picture> {
        let (w, h) = shot.size;
        let mut g = Graph::new("still");
        let c = &shot.camera;
        let look_id = g.temp_buffer("look", size_of::<Look>() as u64);
        let studio_id = g.temp_buffer("studio", size_of::<StudioSet>() as u64);
        let objects = g.temp_buffer("objects", size_of_val(&shot.objects[..]) as u64);
        g.upload(look_id, std::slice::from_ref(look));
        g.upload(studio_id, std::slice::from_ref(studio));
        g.upload(objects, &shot.objects);
        let sum = g.temp_image("sum", ImageDesc::new(w, h, Format::Rgba32Float));
        let mut first = 0;
        while first < shot.samples {
            let samples = 4.min(shot.samples - first);
            let frame = FrameData {
                eye: c.eye,
                spread: c.view / h as f32,
                right: cross(c.forward, c.up),
                time: shot.time,
                up: c.up,
                first_sample: first,
                forward: c.forward,
                samples,
                size: [w, h],
                objects: shot.objects.len() as u32,
                bounces: shot.bounces,
                white: shot.white as u32,
                pattern: shot.pattern,
                fade: shot.fade as u32,
                stage: shot.stage,
                plain: shot.plain as u32,
            };
            let p = g
                .pass("trace", &self.trace)
                .constants("frame", &frame)
                .read("look", look_id)
                .read("studio", studio_id)
                .read("objects", objects);
            if first == 0 {
                p.write("sum", sum)
            } else {
                p.update("sum", sum)
            }
            .threads([w, h, 1]);
            first += samples;
        }
        let picture = self.finish(
            &mut g,
            sum,
            look_id,
            shot.size,
            1.0 / shot.samples as f32,
            shot.film_frame,
        );
        let pixels = g.read_back(picture);
        let light = keep_light.then(|| g.read_back(sum));
        let done = self.runner.run(g)?;
        Ok(Picture {
            size: shot.size,
            pixels: done.values(pixels)?,
            light: match light {
                Some(l) => done
                    .values::<[f32; 4]>(l)?
                    .iter()
                    .map(|p| p.map(|v| v / p[3]))
                    .collect(),
                None => vec![],
            },
            report: done.report,
        })
    }

    /// Only the finish, on a picture given from here.
    pub fn finish_only(
        &mut self,
        light: &[[f32; 4]],
        size: (u32, u32),
        look: &Look,
        frame: u32,
    ) -> Result<Picture> {
        let mut g = Graph::new("finish");
        let look_id = g.temp_buffer("look", size_of::<Look>() as u64);
        g.upload(look_id, std::slice::from_ref(look));
        let bytes = g.temp_buffer("light", size_of_val(light) as u64);
        g.upload(bytes, light);
        let picture = g.temp_image(
            "picture",
            ImageDesc::new(size.0, size.1, Format::Rgba32Float),
        );
        g.copy(bytes, picture);
        let out = self.finish(&mut g, picture, look_id, size, 1.0, frame);
        let pixels = g.read_back(out);
        let done = self.runner.run(g)?;
        Ok(Picture {
            size,
            pixels: done.values(pixels)?,
            light: vec![],
            report: done.report,
        })
    }

    fn finish(
        &self,
        g: &mut Graph,
        picture: ImageId,
        look: rendom_graph::BufferId,
        size: (u32, u32),
        scale: f32,
        frame: u32,
    ) -> ImageId {
        let rows = 480.min(size.1);
        let small = (
            ((size.0 * rows) as f32 / size.1 as f32).round().max(1.0) as u32,
            rows,
        );
        let f = Finish {
            size: size.into(),
            small: small.into(),
            frame,
            scale,
            way: 0,
        };
        let desc = ImageDesc::new(small.0, small.1, Format::Rgba32Float);
        let start = g.temp_image("small", desc);
        g.pass("small", &self.small)
            .constants("finish", &f)
            .read("picture", picture)
            .write("result", start)
            .threads([small.0, small.1, 1]);
        let mut glows = vec![];
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", desc), g.temp_image("glow", desc));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                g.pass("blur", &self.blur)
                    .constants(
                        "finish",
                        &Finish {
                            way: ring * 2 + way,
                            ..f
                        },
                    )
                    .read("look", look)
                    .read("picture", from)
                    .write("result", to)
                    .threads([small.0, small.1, 1]);
            }
            glows.push(full);
        }
        let out = g.temp_image("result", ImageDesc::new(size.0, size.1, Format::Rgba8));
        g.pass("finish", &self.last)
            .constants("finish", &f)
            .read("look", look)
            .read("picture", picture)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", out)
            .threads([size.0, size.1, 1]);
        out
    }
}

/// The stage under the stones: level dark rock.
fn stage() -> Object {
    Object {
        shape: 3,
        ..Object::block(ROCK, 5, [0.0; 3], [0.0; 3])
    }
}

/// The scenes of the example, by name.
pub fn scene(name: &str) -> Option<Shot> {
    let shot = |objects, eye, at, degrees| Some(Shot::new(objects, Camera::look(eye, at, degrees)));
    let one = |material, seed| {
        shot(
            vec![
                stage(),
                Object::block(material, seed, [0.62, 0.42, 0.42], [0.0, 0.0, 0.208])
                    .turn(turned(27.0, 0.0, 0.0)),
            ],
            [0.15, -3.3, 0.92],
            [0.0, 0.0, 0.27],
            27.0,
        )
    };
    match name {
        "slate" => one(SLATE, 11),
        "honey" => one(HONEY, 23),
        "stack" => {
            let mut o = vec![stage()];
            // uneven courses as in the look: width jitter, face offset, a small tilt
            let mut place = |m: u32, seed: u32, size: V3, x: f32, y: f32, z: f32, t: f32| {
                o.push(
                    Object::block(m, seed, size, [x, y, z + 0.5 * size[2]]).turn(turned(
                        t,
                        0.35 * t.signum(),
                        0.0,
                    )),
                )
            };
            place(HONEY, 31, [0.56, 0.36, 0.268], -0.60, 0.00, 0.002, 0.6);
            place(HONEY, 32, [0.47, 0.36, 0.272], -0.075, 0.012, 0.002, -0.8);
            place(HONEY, 33, [0.60, 0.36, 0.266], 0.475, -0.010, 0.002, 0.5);
            place(SLATE, 34, [0.44, 0.35, 0.262], -0.40, 0.006, 0.283, -0.7);
            place(HONEY, 35, [0.55, 0.36, 0.268], 0.112, -0.008, 0.283, 0.9);
            place(SLATE, 36, [0.36, 0.35, 0.264], 0.585, 0.004, 0.283, -0.5);
            place(SLATE, 37, [0.50, 0.35, 0.262], -0.17, 0.010, 0.562, 1.1);
            place(HONEY, 38, [0.38, 0.38, 0.40], 0.38, 0.0, 0.562, -3.5);
            place(SLATE, 39, [0.40, 0.33, 0.255], -0.42, -0.62, 0.002, 24.0);
            shot(o, [0.45, -4.9, 1.30], [-0.05, 0.0, 0.46], 40.0)
        }
        // a wall, for the clip in which the camera moves away; `Shot::away` moves it
        "away" | "away-honey" => {
            let m = if name == "away" { SLATE } else { HONEY };
            shot(
                vec![Object::block(m, 6, [40.0, 0.4, 40.0], [0.0, 0.2, 0.0])],
                [0.0, -1.0, 0.0],
                [0.0; 3],
                32.0,
            )
        }
        // 20 by 20 stones as large in the picture as those of the tower: one is 1.2 percent of the width high
        "wall" => {
            let mut o = vec![stage()];
            for i in 0..400u32 {
                let (column, row) = (i % 20, i / 20);
                let chance = |k: u32| {
                    let h = (i * 7 + k).wrapping_mul(0x9E37_79B1) ^ (i + 31 * k);
                    ((h ^ (h >> 15)).wrapping_mul(0x85EB_CA6B) >> 8) as f32 / 16_777_216.0 - 0.5
                };
                let shift = if row % 2 == 0 { 0.0 } else { 0.4 };
                let long = 0.785 + 0.30 * (chance(1) - chance(8)) * 0.5;
                o.push(
                    Object::block(
                        SLATE,
                        1000 + i,
                        [long, 0.45, 0.385 + 0.012 * chance(2)],
                        [
                            (column as f32 - 9.75) * 0.8 + shift + 0.04 * chance(3),
                            0.06 * chance(4),
                            0.2 + 0.4 * row as f32,
                        ],
                    )
                    .turn(turned(
                        3.0 * chance(5),
                        2.0 * chance(6),
                        1.6 * chance(7),
                    )),
                );
            }
            let mut s = Shot::new(o, Camera::look([6.0, -62.0, 9.0], [0.0, 0.0, 4.4], 50.6));
            s.stage = 6.0;
            Some(s)
        }
        // the ground from straight above
        "ground" => shot(vec![stage()], [0.0, 0.0, 4.0], [0.0; 3], 32.0),
        // three windows in a wall
        "window" => {
            let mut o = vec![stage()];
            for i in 0..3u32 {
                let x = i as f32 * 0.72 - 0.72;
                o.push(Object::block(
                    PANE,
                    [2, 6, 9][i as usize],
                    [0.34, 0.04, 1.0],
                    [x, 0.10, 0.92],
                ));
            }
            for i in 0..4u32 {
                for row in 0..3u32 {
                    let z = 0.42 + 0.335 * row as f32;
                    let half = [0.0, 0.004, -0.004][((i + row) % 3) as usize];
                    let at = [i as f32 * 0.72 - 1.08, 0.0 + half, z + 0.165];
                    o.push(Object::block(
                        SLATE,
                        300 + 4 * row + i,
                        [0.37, 0.36, 0.322],
                        at,
                    ));
                }
            }
            for i in 0..4u32 {
                for z in [0.0, 1.43] {
                    let at = [i as f32 * 0.66 - 0.99, 0.0, z + 0.205];
                    o.push(Object::block(
                        SLATE,
                        340 + i + (z * 9.0) as u32,
                        [0.645, 0.37, 0.40],
                        at,
                    ));
                }
            }
            shot(o, [0.5, -5.2, 1.25], [0.0, 0.0, 0.92], 32.0)
        }
        "balls" => {
            let mut o = vec![Object::lake(3)];
            for m in 0..6 {
                let (x, z) = ((m % 2) as f32 * 0.62 - 0.31, 1.62 - (m / 2) as f32 * 0.62);
                o.push(Object::ball(m, 71 + m, 0.255, [x, 0.0, z]));
            }
            shot(o, [0.0, -5.6, 1.35], [0.0, 0.0, 0.83], 26.0)
        }
        _ => {
            let m = NAMES
                .iter()
                .position(|n| name.strip_prefix("ball-") == Some(*n))? as u32;
            shot(
                vec![
                    Object::lake(3),
                    Object::ball(m, 71 + m, 0.40, [0.0, 0.0, 0.52]),
                ],
                [0.0, -4.0, 1.0],
                [0.0, 0.0, 0.46],
                25.0,
            )
        }
    }
}

pub const SCENES: &str = "slate, honey, stack, balls, wall, window, ground, away, away-honey, ball-slate, ball-honey, ball-rock, ball-water, ball-pane, ball-metal";
