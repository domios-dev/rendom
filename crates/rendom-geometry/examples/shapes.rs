//! Pieces that are other bodies than boxes: a still of many panes checked against stored corners, a heap of broken
//! stones, and what shapes cost.
//!
//! `cargo run --release -p rendom-geometry --example shapes -- broken --out out/shapes`
use rendom_core::math::{Turn, Vec3, add, dot, normalize, scale, turn_around};
use rendom_core::random::{of_element, unit};
use rendom_core::{Camera, Column, Hit, ObjectId, PieceRest, Ray, Shape, Table, Tick};
use rendom_geometry::*;
use rendom_gpu::{Buffer, Device, DeviceOptions};
use rendom_graph::{Finished, Graph, Kernels, Runner};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_output::{PngWriteOptions, write_png};
use rendom_parts::STONES;
use rendom_shader::{Compiler, ShaderSource};
use rendom_shading::params::ParamSet;
use rendom_shading::{Look, Stone};
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::path::{Path, PathBuf};

const HELP: &str = "shapes WHAT [options]
  WHAT
    panes FOLDER   the panes of FOLDER/shapes.tsv, panes.tsv and pane_corners.tsv: compares their outlines, draws a still
    broken         200 broken stones on a floor
    cost           time and memory of boxes, one, 100 and 3,000 shapes, with 3,000 and 100,000 pieces
    mason          the same for 30,000 stones of a mason
  --repeats N    frames for each number of `cost` and `mason` (30)
  --only TEXT    of `cost` and `mason` only the lines that hold this text
  --out DIR      write PNG files here (out/shapes)";
const SIZE: [u32; 2] = [1080, 1920];
type Any<T> = Result<T, Box<dyn Error>>;

/// Pieces of one object, as `World` wants them.
struct Heap {
    rest: Vec<PieceRest>,
    of: Vec<u32>,
    list: Vec<Shape>,
}

impl Heap {
    /// Place, turn, full size and number of the shape of each piece.
    fn new(
        rows: &[(Vec3, Turn, Vec3, u32)],
        colour: Option<Vec<Vec3>>,
        list: Vec<Shape>,
    ) -> Any<Self> {
        let mut table = Table::default()
            .with("id", Column::U32((1..=rows.len() as u32).collect()))
            .with(
                "rest_place",
                Column::Vec3(rows.iter().map(|r| r.0).collect()),
            )
            .with(
                "rest_turn",
                Column::Turn(rows.iter().map(|r| r.1).collect()),
            )
            .with(
                "full_size",
                Column::Vec3(rows.iter().map(|r| r.2).collect()),
            );
        if let Some(colour) = colour {
            table = table.with("colour", Column::Vec3(colour));
        }
        Ok(Self {
            rest: table.pieces(ObjectId(1))?,
            of: rows.iter().map(|r| r.3).collect(),
            list,
        })
    }

    fn world(&self, stone: Option<Stone>, floor: bool) -> World<'_> {
        let floor = floor.then(|| {
            Plane::new(
                ObjectId(5),
                [0.0, 0.0, -0.1],
                [0.0, 0.0, 0.0, 1.0],
                [400.0, 400.0, 0.2],
            )
        });
        World {
            pieces: vec![Pieces {
                copies: None,
                rest: &self.rest,
                stone,
                seen: Seen::Both,
                casts: true,
                shapes: Shapes {
                    of: &self.of,
                    list: &self.list,
                    letters: None,
                    form: None,
                    mesh: None,
                    mesh_key: None,
                    mesh_colour_key: 0,
                },
            }],
            planes: floor.into_iter().collect(),
            ..World::default()
        }
    }
}

struct Card {
    gpu: Device,
    kernels: Kernels,
    runner: Runner,
}

/// What one trace of a picture has given.
struct Asked {
    done: Finished,
    counts: Counts,
    hits: Vec<Hit>,
    free: Vec<u32>,
}

impl Card {
    fn new() -> Any<Self> {
        let gpu = Device::new(DeviceOptions::default())?;
        Ok(Self {
            kernels: Kernels::new(&gpu, Compiler::new()),
            runner: Runner::new(&gpu),
            gpu,
        })
    }

    fn geometry(&mut self, world: &World) -> Any<Geometry> {
        Ok(Geometry::new(&self.gpu, &mut self.kernels, world)?)
    }

    /// One frame: hits of these rays and answers to those questions. With `places` nothing counts as landed, so everything
    /// is built anew.
    fn ask(
        &mut self,
        geometry: &mut Geometry,
        pixel: f32,
        rays: &Buffer,
        questions: Option<&Buffer>,
        places: Option<&Buffer>,
        keep: bool,
    ) -> Any<Asked> {
        let mut g = Graph::new("shapes");
        let landed = if places.is_some() {
            0
        } else {
            geometry.rows() as usize
        };
        let mut now = geometry.frame(&mut g, &[landed])?;
        let places = places.map(|places| g.buffer(places));
        now.sample(&mut g, places, moment(pixel))?;
        let pixels = u64::from(SIZE[0] * SIZE[1]);
        let hits = g.temp_buffer("hits", HIT_BYTES * pixels);
        let rays = g.buffer(rays);
        now.trace(&mut g, rays, hits, SIZE, false);
        let free = questions.map(|questions| {
            let free = g.temp_buffer("free", 4 * pixels);
            let questions = g.buffer(questions);
            now.shadow(&mut g, questions, free, SIZE, 1);
            free
        });
        let read = keep.then(|| (g.read_back(hits), free.map(|free| g.read_back(free))));
        now.end(&mut g);
        let done = self.runner.run(g)?;
        let counts = geometry.finish(&done, now)?;
        let (hits, free) = match read {
            Some((hits, free)) => (
                done.values(hits)?,
                free.map_or(Ok(vec![]), |free| done.values(free))?,
            ),
            None => (vec![], vec![]),
        };
        Ok(Asked {
            done,
            counts,
            hits,
            free,
        })
    }
}

fn moment(pixel: f32) -> Moment {
    Moment {
        tick: Tick(0),
        frame: 0,
        field: [[0.0; 3]; 2],
        pixel,
        values: None,
        lean: None,
    }
}

fn camera(pos: Vec3, target: Vec3, vfov: f32) -> Camera {
    Camera {
        pos,
        target,
        vfov,
        focus: 1.0,
        aperture: 0.0,
        shift: [0.0; 2],
    }
}

/// A ray through each pixel, `at` its middle or beside it.
fn rays(camera: &Camera, at: [f32; 2]) -> Vec<Ray> {
    let [w, h] = SIZE.map(|x| x as f32);
    let pixel = |i: u32| {
        [
            ((i % SIZE[0]) as f32 + at[0]) / w,
            ((i / SIZE[0]) as f32 + at[1]) / h,
        ]
    };
    let ray = |i| Ray {
        from: camera.pos,
        farthest: 1e4,
        way: camera.direction(pixel(i), w / h),
        travelled: 0.0,
    };
    (0..SIZE[0] * SIZE[1]).map(ray).collect()
}

fn to_light(rays: &[Ray], hits: &[Hit], sun: Vec3) -> Vec<Ray> {
    let ask = |(ray, hit): (&Ray, &Hit)| {
        let far = hit.place.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        // as leaveHit in start.slang
        let from = add(hit.place, scale(hit.normal, 5e-4 + 2e-6 * far));
        let lit = hit.distance >= 0.0 && dot(hit.normal, sun) > 0.0;
        Ray {
            from: if lit { from } else { [0.0; 3] },
            farthest: if lit { 1e4 } else { 0.0 },
            way: sun,
            travelled: ray.travelled + hit.distance.max(0.0),
        }
    };
    rays.iter().zip(hits).map(ask).collect()
}

fn write(folder: &Path, name: &str, pixels: &[Vec3]) -> Any<()> {
    std::fs::create_dir_all(folder)?;
    let bytes = pixels
        .iter()
        .flatten()
        .map(|x| (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8);
    let image = Image::from_u8(
        Extent2D::new(SIZE[0], SIZE[1])?,
        PixelFormat::Rgb8,
        ColorSpace::Srgb,
        bytes.collect(),
    )?;
    let path = folder.join(format!("{name}.png"));
    write_png(&path, &image, PngWriteOptions::default())?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

/// Numbers from low to high in a fixed order.
struct Dice(u32);
impl Dice {
    fn between(&mut self, low: f32, high: f32) -> f32 {
        self.0 += 1;
        low + (high - low) * unit(of_element(99, self.0))
    }
    fn way(&mut self) -> Vec3 {
        loop {
            let v = [0; 3].map(|_| self.between(-1.0, 1.0));
            if (0.01..1.0).contains(&dot(v, v)) {
                return normalize(v);
            }
        }
    }
}

/// A block that has lost some of its sides and corners.
fn broken_stone(dice: &mut Dice) -> Shape {
    loop {
        let mut faces: Vec<[f32; 4]> = Vec::new();
        for i in 0..6 {
            let mut n = [0; 3].map(|_| dice.between(-0.12, 0.12));
            n[i / 2] = if i % 2 == 0 { -1.0 } else { 1.0 };
            faces.push([n[0], n[1], n[2], 0.5]);
        }
        for _ in 0..2 + dice.between(0.0, 4.0) as usize {
            let n = dice.way();
            faces.push([n[0], n[1], n[2], dice.between(0.42, 0.66)]);
        }
        let shape = Shape::from_faces(faces);
        if shape.body().is_ok() {
            return shape;
        }
    }
}

/// A picture with one light and its shadows, `samples` places in each pixel.
fn picture(
    card: &mut Card,
    world: &World,
    view: &Camera,
    sun: Vec3,
    samples: u32,
) -> Any<Vec<Vec3>> {
    let mut geometry = card.geometry(world)?;
    let pixel = view.pixel_size(1.0, SIZE[1]);
    let mut sum = vec![[0.0f32; 3]; (SIZE[0] * SIZE[1]) as usize];
    for sample in 0..samples {
        let at = [0, 1].map(|n| {
            if samples == 1 {
                0.5
            } else {
                unit(of_element(sample, n))
            }
        });
        let rays = rays(view, at);
        let list = card.gpu.upload("rays", &rays)?;
        let hits = card
            .ask(&mut geometry, pixel, &list, None, None, true)?
            .hits;
        let questions = card.gpu.upload("questions", &to_light(&rays, &hits, sun))?;
        let free = card
            .ask(&mut geometry, pixel, &list, Some(&questions), None, true)?
            .free;
        for ((sum, hit), free) in sum.iter_mut().zip(&hits).zip(free) {
            let own = 0.75 + 0.5 * unit(of_element(hit.seed, 70));
            let colour = if hit.distance < 0.0 {
                [0.03, 0.04, 0.06]
            } else {
                let lit = dot(hit.normal, sun).max(0.0) * free as f32;
                let sky = 0.6 + 0.4 * hit.normal[2];
                [0, 1, 2].map(|i| {
                    [0.42, 0.38, 0.33][i]
                        * own
                        * (lit * [2.4, 2.1, 1.7][i] + sky * [0.10, 0.13, 0.19][i])
                })
            };
            *sum = add(*sum, scale(colour, 1.0 / samples as f32));
        }
    }
    Ok(sum)
}

fn broken(out: &Path) -> Any<()> {
    let mut dice = Dice(0);
    let list: Vec<Shape> = (0..200).map(|_| broken_stone(&mut dice)).collect();
    let mut rows = Vec::new();
    for i in 0..200u32 {
        let (layer, on) = (i / 90, i % 90);
        let size = [0; 3].map(|_| dice.between(0.35, 0.8));
        let place = [
            (on % 9) as f32 * 0.72 - 2.9 + dice.between(-0.1, 0.1),
            (on / 9) as f32 * 0.8 - 1.0,
            0.3 + 0.62 * layer as f32,
        ];
        rows.push((
            place,
            turn_around(dice.way(), dice.between(-0.6, 0.6)),
            size,
            i + 1,
        ));
    }
    let heap = Heap::new(&rows, None, list)?;
    let view = camera([-1.6, -7.5, 4.6], [0.0, 1.6, 0.4], 38.0);
    let mut card = Card::new()?;
    for (name, stone) in [
        ("broken_sharp", None),
        (
            "broken_slate",
            Some(Stone {
                bevel: 0.012,
                ..Look::defaults().slate
            }),
        ),
    ] {
        let pixels = picture(
            &mut card,
            &heap.world(stone, true),
            &view,
            normalize([-0.8, 0.25, 0.55]),
            16,
        )?;
        write(out, name, &pixels)?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------ panes

type Row = HashMap<String, f64>;

fn table(path: &Path) -> Any<Vec<Row>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    let names: Vec<&str> = lines.next().ok_or("an empty table")?.split('\t').collect();
    lines
        .map(|line| {
            let values = line
                .split('\t')
                .map(|v| v.parse::<f64>().map_err(|e| format!("{v}: {e}")));
            names
                .iter()
                .zip(values)
                .map(|(n, v)| Ok(((*n).to_owned(), v?)))
                .collect()
        })
        .collect()
}

/// The turn whose matrix has these rows.
fn turn_of(m: [[f64; 3]; 3]) -> Turn {
    // of the four ways the one with the largest number under the root
    let t = [
        m[0][0] - m[1][1] - m[2][2],
        m[1][1] - m[0][0] - m[2][2],
        m[2][2] - m[0][0] - m[1][1],
        m[0][0] + m[1][1] + m[2][2],
    ];
    let k = (0..4).max_by(|a, b| t[*a].total_cmp(&t[*b])).unwrap_or(3);
    let off = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let q = match k {
        0 => [1.0 + t[0], m[0][1] + m[1][0], m[0][2] + m[2][0], off[0]],
        1 => [m[0][1] + m[1][0], 1.0 + t[1], m[1][2] + m[2][1], off[1]],
        2 => [m[0][2] + m[2][0], m[1][2] + m[2][1], 1.0 + t[2], off[2]],
        _ => [off[0], off[1], off[2], 1.0 + t[3]],
    };
    let long = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| (x / long) as f32)
}

/// Their Y is up and they look along -Z; ours is Z, and we look along Y.
fn ours([x, y, z]: [f64; 3]) -> [f64; 3] {
    [x, -z, y]
}

/// Rays through all panes: the picture, and for each pixel the borders it has met.
fn through(
    card: &mut Card,
    heap: &Heap,
    view: &Camera,
    at: [f32; 2],
    legs: u32,
) -> Any<(Vec<Vec3>, Vec<u32>)> {
    let mut geometry = card.geometry(&heap.world(None, false))?;
    let source = ShaderSource::file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders/glass.slang"
    ));
    let glass = card
        .kernels
        .add(source.include_dir(rendom_core::SLANG_FOLDER))?;
    let glass = card.kernels.get(glass).clone();
    let rays = rays(view, at);
    let count = rays.len() as u32;
    let mut g = Graph::new("panes");
    let mut now = geometry.frame(&mut g, &[heap.rest.len()])?;
    now.sample(&mut g, None, moment(view.pixel_size(1.0, SIZE[1])))?;
    let list = g.temp_buffer("rays", RAY_BYTES * rays.len() as u64);
    g.upload(list, &rays);
    let [left, light] = ["through", "light"].map(|name| g.temp_buffer(name, 12 * u64::from(count)));
    let borders = g.temp_buffer("borders", 4 * u64::from(count * legs));
    let mut before = None;
    for leg in 0..legs {
        let hits = g.temp_buffer("hits", HIT_BYTES * u64::from(count));
        match before {
            None => now.trace(&mut g, list, hits, SIZE, false),
            Some(before) => now.trace_on(&mut g, before, list, hits, SIZE, false),
        };
        let pass = g
            .pass("glass", &glass)
            .constants("params", &[count, leg, legs])
            .read("hits", hits)
            .update("rays", list);
        let pass = if leg == 0 {
            pass.write("through", left)
                .write("light", light)
                .write("borders", borders)
        } else {
            pass.update("through", left)
                .update("light", light)
                .update("borders", borders)
        };
        pass.threads([65535 * 64, count.div_ceil(65535 * 64), 1]);
        before = Some(hits);
    }
    let (light, borders) = (g.read_back(light), g.read_back(borders));
    now.end(&mut g);
    let done = card.runner.run(g)?;
    geometry.finish(&done, now)?;
    Ok((done.values(light)?, done.values(borders)?))
}

/// The outline of some places in the picture, counterclockwise with y down.
fn hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let side = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut out: Vec<[f64; 2]> = Vec::new();
        for p in points {
            while let [.., a, b] = out[..] {
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0 {
                    break;
                }
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut out = side(&mut p.iter().copied());
    out.extend(side(&mut p.iter().rev().copied()));
    out
}

fn panes(folder: &Path, out: &Path) -> Any<()> {
    let [shapes, panes, corners] =
        ["shapes", "panes", "pane_corners"].map(|n| table(&folder.join(format!("{n}.tsv"))));
    let (shapes, panes, corners) = (shapes?, panes?, corners?);
    let (mut rows, mut list, mut glass) = (Vec::new(), Vec::new(), Vec::new());
    for pane in &panes {
        let own = &shapes[pane["shape_id"] as usize];
        let mut faces: Vec<[f32; 4]> = (0..4)
            .map(|k| ["nx", "ny", "nz", "d"].map(|n| own[&format!("p{k}_{n}")] as f32))
            .collect();
        let slab = ["slab_nx", "slab_ny", "slab_nz"].map(|n| pane[n]);
        for side in [1.0, -1.0] {
            faces.push([0, 1, 2, 3].map(|i| if i == 3 { pane["half_thick"] } else { side * slab[i] } as f32));
        }
        let size = pane["scale"];
        let shape = Shape::from_faces(faces).with_edges((pane["bevel"] * size) as f32, 0.0, 0.0);
        shape.body()?;
        // a place q of the shape lies at o + M^T (scale (q + c)) in their world
        let m: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| pane[&format!("m{i}{j}")]));
        let middle = shape.middle().map(f64::from);
        let local: [f64; 3] =
            std::array::from_fn(|i| size * (middle[i] + pane[["cx", "cy", "cz"][i]]));
        let place: [f64; 3] = std::array::from_fn(|j| {
            pane[["ox", "oy", "oz"][j]] + (0..3).map(|i| m[i][j] * local[i]).sum::<f64>()
        });
        // the columns of the turn are where the axes of the shape go
        let axes = m.map(ours);
        let turn = turn_of(std::array::from_fn(|i| std::array::from_fn(|j| axes[j][i])));
        rows.push((
            ours(place).map(|x| x as f32),
            turn,
            shape.size().map(|x| x * size as f32),
            rows.len() as u32 + 1,
        ));
        list.push(shape);
        glass.push(["sigma_r", "sigma_g", "sigma_b"].map(|n| pane[n] as f32));
    }
    let view = Camera {
        shift: [0.0, -0.09],
        ..camera([0.0, -5.0, 0.0], [0.0; 3], 47.503_212)
    };
    let mut card = Card::new()?;

    // First sharp panes, whose outline is that of the stored corners.
    let legs = 24;
    let sharp: Vec<Shape> = list
        .iter()
        .map(|s| Shape::from_faces(s.faces.clone()))
        .collect();
    let mut heap = Heap::new(&rows, Some(glass), sharp)?;
    let (_, borders) = through(&mut card, &heap, &view, [0.5; 2], legs)?;
    let outlines: Vec<Vec<[f64; 2]>> = corners
        .iter()
        .map(|c| {
            let place = |i: usize| {
                [0, 1, 2]
                    .map(|a| c[&format!("{}{}_{}", ["f", "b"][i / 4], i % 4, ["x", "y", "z"][a])])
            };
            let screen = |i| {
                let [x, y, z] = place(i);
                // README.md of the panes: the half angles, and the axis at 0.41 of the height
                let away = 5.0 - z;
                [
                    (x / away / 0.247_524_752_475 + 1.0) * 540.0,
                    1920.0 - (y / away / 0.440_044_004_4 + 0.18 + 1.0) * 960.0,
                ]
            };
            hull((0..8).map(screen).collect())
        })
        .collect();
    let (mut outside, mut inside, mut odd, mut most) = (0.0f64, 0.0f64, 0, 0);
    let mut met = vec![0usize; panes.len()];
    let mut wanted = 0;
    for (i, borders) in borders.chunks(legs as usize).enumerate() {
        let at = [(i % 1080) as f64 + 0.5, (i / 1080) as f64 + 0.5];
        let borders: Vec<u32> = borders.iter().copied().take_while(|b| *b != 0).collect();
        most = most.max(borders.len());
        let mut open: BTreeMap<u32, u32> = BTreeMap::new();
        for b in &borders {
            *open.entry(b & 0x7fff_ffff).or_default() += if b >> 31 == 1 { 100 } else { 1 };
        }
        odd += open.values().filter(|n| **n != 101).count();
        for (pane, outline) in outlines.iter().enumerate() {
            // metres do not matter here: how many pixels the middle of this one lies outside, below 0 inside
            let out = (0..outline.len())
                .map(|k| {
                    let (a, b) = (outline[k], outline[(k + 1) % outline.len()]);
                    let (x, y) = (b[0] - a[0], b[1] - a[1]);
                    ((at[0] - a[0]) * y - (at[1] - a[1]) * x) / x.hypot(y)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            let shown = open.contains_key(&(pane as u32 + 1));
            met[pane] += usize::from(shown);
            wanted += usize::from(out < 0.0);
            if shown {
                outside = outside.max(out);
            } else {
                inside = inside.max(-out);
            }
        }
    }
    let seen = met.iter().filter(|n| **n > 0).count();
    println!(
        "{} panes, {seen} of them in the picture, {} pixels ({wanted} wanted); farthest pixel outside its outline {outside:.4}, farthest missing inside {inside:.4}; {odd} times not exactly one way in and one out; most borders behind a pixel {most} of {legs}",
        panes.len(),
        met.iter().sum::<usize>(),
    );
    if outside > 1.0 || inside > 1.0 || odd > 0 || most == legs as usize {
        return Err("the panes do not agree with their corners".into());
    }

    // Then with their bevels, as a picture.
    heap.list = list;
    let samples = 16;
    let mut sum = vec![[0.0; 3]; (SIZE[0] * SIZE[1]) as usize];
    for sample in 0..samples {
        let at = [0, 1].map(|n| unit(of_element(sample, n)));
        let (light, _) = through(&mut card, &heap, &view, at, legs)?;
        for (sum, light) in sum.iter_mut().zip(light) {
            *sum = add(*sum, scale(light, 1.0 / samples as f32));
        }
    }
    write(out, "panes", &sum)
}

// ------------------------------------------------------------------------------ cost

/// Round towers of 3,000 stones each, in rows of 60, on a square.
fn towers(count: usize, shape: impl Fn(usize) -> u32) -> Vec<(Vec3, Turn, Vec3, u32)> {
    let side = (count.div_ceil(3000) as f32).sqrt().ceil() as usize;
    (0..count)
        .map(|i| {
            let (tower, row, on) = (i / 3000, i % 3000 / 60, i % 60);
            let angle = (on as f32 + 0.5 * (row % 2) as f32) * std::f32::consts::TAU / 60.0;
            let middle = [
                (tower % side) as f32 * 9.0 - 4.5 * (side - 1) as f32,
                (tower / side) as f32 * 9.0,
                0.0,
            ];
            let place = add(
                middle,
                [
                    3.0 * angle.sin(),
                    -3.0 * angle.cos(),
                    0.15 + 0.3 * row as f32,
                ],
            );
            (
                place,
                turn_around([0.0, 0.0, 1.0], angle),
                [0.31, 0.4, 0.295],
                shape(i),
            )
        })
        .collect()
}

fn spread(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_by(f64::total_cmp);
    [0.5, 0.95].map(|p| values[((values.len() - 1) as f64 * p).round() as usize])
}

/// One line of the table: what these pieces take when all move and when all lie, without relief and with that of slate.
fn measure(
    card: &mut Card,
    what: &str,
    heap: &Heap,
    view: &Camera,
    (repeats, only): (u32, &str),
    picture: Option<&Path>,
) -> Any<()> {
    let sun = normalize([-0.62, -0.55, 0.55]);
    let pixel = view.pixel_size(1.0, SIZE[1]);
    let rays = rays(view, [0.5; 2]);
    let list = card.gpu.upload("rays", &rays)?;
    let now: Vec<_> = (0u32..)
        .zip(&heap.rest)
        .map(|(row, r)| r.resting(row))
        .collect();
    let now = card.gpu.upload("places", &now)?;
    let slate = Look::defaults().slate;
    let edges = Stone {
        bevel: slate.bevel,
        ..bytemuck::Zeroable::zeroed()
    };
    for (stone_name, stone) in [
        ("plain", None),
        ("edges", Some(edges)),
        ("slate", Some(slate)),
    ] {
        // a box has no edges without a walk along its relief
        if !format!("{what} {stone_name}").contains(only)
            || (stone_name == "edges" && heap.of[0] == 0)
        {
            continue;
        }
        let mut geometry = card.geometry(&heap.world(stone, true))?;
        let hits = card
            .ask(&mut geometry, pixel, &list, None, None, true)?
            .hits;
        let questions = card.gpu.upload("questions", &to_light(&rays, &hits, sun))?;
        if let (Some(folder), Some(_)) = (picture.filter(|_| stone_name == "slate"), stone) {
            let free = card
                .ask(&mut geometry, pixel, &list, Some(&questions), None, true)?
                .free;
            let shade = |(hit, free): (&Hit, u32)| {
                let lit = if hit.distance < 0.0 {
                    0.0
                } else {
                    dot(hit.normal, sun).max(0.0) * free as f32 + 0.1
                };
                [lit * (0.6 + 0.5 * unit(of_element(hit.seed, 70))); 3]
            };
            write(
                folder,
                &format!("cost_{what}"),
                &hits.iter().zip(free).map(shade).collect::<Vec<_>>(),
            )?;
        }
        let mut times: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut counts = Counts::default();
        // the card needs some seconds of steady work to reach its full clock
        let start = std::time::Instant::now();
        let mut kept = 0;
        while kept < repeats {
            let warm = start.elapsed().as_secs_f32() > 6.0;
            kept += u32::from(warm);
            let asked = card.ask(
                &mut geometry,
                pixel,
                &list,
                Some(&questions),
                Some(&now),
                false,
            )?;
            counts = asked.counts;
            for name in ["place", "build", "trace", "shadow"] {
                let ms = asked
                    .done
                    .report
                    .passes
                    .iter()
                    .filter(|p| p.name == name)
                    .map(|p| p.ms)
                    .sum();
                if warm {
                    times.entry(name).or_default().push(ms);
                }
            }
        }
        let ms: Vec<String> = ["place", "build", "trace", "shadow"]
            .iter()
            .map(|n| {
                let [median, high] = spread(times[n].clone());
                format!("{median:.3} / {high:.3}")
            })
            .collect();
        println!(
            "| {} | {what} | {} | {stone_name} | {} | {:.2} | {:.2} |",
            heap.rest.len(),
            geometry.shape_count(),
            ms.join(" | "),
            geometry.structure_bytes() as f64 / 1e6,
            geometry.shape_bytes() as f64 / 1e6,
        );
        if stone_name == "slate" {
            let share = |n: u64| 100.0 * n as f64 / counts.rays as f64;
            eprintln!(
                "{what}: {} rays, {:.1} % along a relief, {:.4} % of them out of steps",
                counts.rays,
                share(counts.carved),
                100.0 * counts.carved_ran_out as f64 / counts.carved.max(1) as f64
            );
        }
    }
    Ok(())
}

const HEAD: &str = "| Pieces | What | Shapes on the card | Relief | Place, ms | Build, ms | Trace, ms | Shadow, ms | Structures, MB | Shapes, MB |
|---|---|---|---|---|---|---|---|---|---|";

fn cost(out: &Path, repeats: (u32, &str)) -> Any<()> {
    let mut card = Card::new()?;
    let mut dice = Dice(0);
    let list: Vec<Shape> = (0..3000).map(|_| broken_stone(&mut dice)).collect();
    println!("{HEAD}");
    for (count, view) in [
        (3_000, camera([4.0, -27.0, 7.0], [0.0, 0.0, 7.2], 34.0)),
        (100_000, camera([10.0, -52.0, 26.0], [0.0, 18.0, 5.0], 40.0)),
    ] {
        for (what, number) in [
            ("boxes", 0),
            ("1 shape", 1),
            ("100 shapes", 100),
            ("3,000 shapes", 3000),
        ] {
            let rows = towers(count, |i| {
                if number == 0 {
                    0
                } else {
                    (i * 7919 % number) as u32 + 1
                }
            });
            let heap = Heap::new(&rows, None, list[..number].to_vec())?;
            let name = format!("{count} {what}").replace([' ', ','], "_");
            let folder = (number == 0 || number == 3000).then_some(out);
            measure(&mut card, &name, &heap, &view, repeats, folder)?;
        }
    }
    Ok(())
}

fn mason(out: &Path, repeats: (u32, &str)) -> Any<()> {
    let mut card = Card::new()?;
    let mut list: Vec<Shape> = STONES
        .iter()
        .map(|s| s.shape(&BTreeMap::new()))
        .collect::<Result<_, _>>()?;
    // the stones of a window as well, each another one
    list.extend(rendom_parts::pointed_frame(1.5, 2.7, 0.5, &[])?.1);
    let view = camera([6.0, -34.0, 15.0], [0.0, 4.0, 6.0], 40.0);
    println!("{HEAD}");
    for (what, number) in [("boxes", 0), ("mason", list.len())] {
        let rows = towers(30_000, |i| {
            if number == 0 {
                0
            } else {
                (i * 7919 % number) as u32 + 1
            }
        });
        let heap = Heap::new(&rows, None, list[..number].to_vec())?;
        measure(&mut card, what, &heap, &view, repeats, Some(out))?;
    }
    Ok(())
}

fn run() -> Any<()> {
    let mut words = std::env::args().skip(1);
    let what = words.next().unwrap_or("--help".into());
    let (mut out, mut repeats, mut names) = (PathBuf::from("out/shapes"), 30, Vec::new());
    let mut only = String::new();
    while let Some(word) = words.next() {
        let mut next = || words.next().ok_or(format!("{word} needs a value"));
        match word.as_str() {
            "--out" => out = next()?.into(),
            "--repeats" => repeats = next()?.parse()?,
            "--only" => only = next()?,
            name if !name.starts_with('-') => names.push(name.to_owned()),
            other => return Err(format!("unknown word {other}\n{HELP}").into()),
        }
    }
    match (what.as_str(), &names[..]) {
        ("panes", [folder]) => panes(Path::new(folder), &out),
        ("broken", []) => broken(&out),
        ("cost", []) => cost(&out, (repeats, &only)),
        ("mason", []) => mason(&out, (repeats, &only)),
        ("--help" | "-h", _) => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(format!("what is to be done?\n{HELP}").into()),
    }
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => 0.into(),
        Err(error) => {
            eprintln!("{error}");
            1.into()
        }
    }
}
