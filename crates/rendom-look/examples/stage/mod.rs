//! A small film player for the example and the tests: scene in, picture out. It joins motion, geometry and look the
//! way `rendom-render` does.
#![allow(dead_code)]
mod tables;

use rendom_core::math::Vec3;
use rendom_core::time::sample_tick;
use rendom_core::{FilmTime, ObjectId, PieceRest, Table, Tick};
use rendom_geometry::{Field, Geometry, HIT_BYTES, Now, Pieces, Plane, World, stone_of};
use rendom_gpu::{Buffer, Device, DeviceOptions, Kernel};
use rendom_graph::{BufferId, Graph, Kernels, Report, Runner};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_look::{Film, Look, Moment, Rays};
use rendom_motion::Motion;
use rendom_motion::card::{Joined, Mover};
use rendom_scene::{Build, Scene, state_at};
use rendom_shader::{Compiler, ShaderSource};
use std::error::Error;
use std::path::{Path, PathBuf};

pub type Any<T> = Result<T, Box<dyn Error>>;

/// A scene of `examples/scenes` with its times.
pub struct Play {
    pub scene: Scene,
    pub time: FilmTime,
    pub folder: PathBuf,
}

pub fn scenes() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/scenes")
}

/// Reads a scene by name. Tables called `made/...` are calculated by `tables.rs`. `set` holds `look.value=number`.
pub fn load(name: &str, set: &[String]) -> Any<Play> {
    let mut folder = scenes();
    let mut file = folder.join(format!("{name}.json"));
    let text = std::fs::read_to_string(&file)
        .map_err(|e| format!("no scene {name}: {} ({e})", file.display()))?;
    let mut value: serde_json::Value = serde_json::from_str(&text)?;
    if name.contains(['/', '\\']) {
        // a scene of a film by its path, without .json
        value = serde_json::json!({"base": file});
    }
    let mut time = value["time"].take();
    value.as_object_mut().ok_or("no scene")?.remove("time");
    if let Some(base) = value["base"].as_str() {
        // a film with files of its own
        file = folder.join(base);
        folder = file.parent().ok_or("no folder")?.into();
        let own = std::mem::take(&mut value);
        value = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
        change(&mut value, own)?;
        if time.is_null() {
            time = serde_json::from_str(&std::fs::read_to_string(folder.join("time.json"))?)?;
        }
    }
    for change in set {
        let (path, number) = change
            .split_once('=')
            .ok_or("--set wants look.value=number")?;
        let (look, v) = path
            .rsplit_once('.')
            .ok_or("--set wants look.value=number")?;
        if v == "kind" {
            value["looks"][look]["kind"] = number.into();
            continue;
        }
        let numbers: Vec<f32> = number
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        value["looks"][look]["values"][v] = serde_json::json!(numbers);
    }
    play(value, time, folder, &file)
}

/// Lays the words beside `base` over that scene: looks one by one, objects by their name (`null` takes one away),
/// everything else as a whole.
fn change(scene: &mut serde_json::Value, own: serde_json::Value) -> Any<()> {
    for (word, new) in own.as_object().ok_or("no scene")? {
        match word.as_str() {
            "base" => {}
            "looks" => {
                let looks = scene[word].as_object_mut().ok_or("no looks")?;
                looks.extend(new.as_object().ok_or("no looks")?.clone());
            }
            "objects" => {
                let objects = scene[word].as_array_mut().ok_or("no objects")?;
                for (name, new) in new.as_object().ok_or("objects by their name")? {
                    let Some(new) = new.as_object() else {
                        objects.retain(|o| o["name"] != name.as_str());
                        continue;
                    };
                    let there = objects.iter_mut().find(|o| o["name"] == name.as_str());
                    let there = there.and_then(|o| o.as_object_mut());
                    let there = there.ok_or(format!("no object {name}"))?;
                    there.extend(new.clone());
                }
            }
            _ => scene[word] = new.clone(),
        }
    }
    Ok(())
}

/// A scene from its parsed text.
pub fn play(
    value: serde_json::Value,
    time: serde_json::Value,
    folder: PathBuf,
    file: &Path,
) -> Any<Play> {
    let text = serde_json::to_string_pretty(&value)?;
    let scene = Scene::load(&file.to_string_lossy(), &text, |table| {
        if table.starts_with("made/") {
            return tables::table(table).map_err(|e| e.to_string());
        }
        std::fs::read_to_string(folder.join(table)).map_err(|e| e.to_string())
    })?;
    Ok(Play {
        scene,
        time: serde_json::from_value(time)?,
        folder,
    })
}

struct Object<'a> {
    shapes: (&'a [u32], &'a [rendom_core::Shape]),
    id: ObjectId,
    table: Table,
    graph: rendom_motion::Graph,
    rest: Vec<PieceRest>,
    stone: Option<rendom_shading::Stone>,
}

/// Everything on the card for one scene.
pub struct Player<'a> {
    pub play: &'a Play,
    pub gpu: Device,
    pub kernels: Kernels,
    runner: Runner,
    geometry: Geometry,
    movers: Vec<(Mover, Kernel)>,
    objects: Vec<Object<'a>>,
    look: Look<'a>,
    now: Buffer,
    field_box: [Vec3; 2],
}

/// The geometry at one moment, as the look sees it.
struct Met<'a>(&'a Now, [u32; 2]);

impl Rays for Met<'_> {
    fn trace(&self, g: &mut Graph, rays: BufferId, size: [u32; 2], mirror: bool) -> BufferId {
        let hits = g.temp_buffer("hits", HIT_BYTES * u64::from(size[0] * size[1]));
        self.0.trace(g, rays, hits, size, mirror);
        hits
    }
    fn shadow(&self, g: &mut Graph, rays: BufferId, count: u32) -> BufferId {
        let free = g.temp_buffer("free", 4 * u64::from(count));
        let each = count / (self.1[0] * self.1[1]);
        self.0.shadow(g, rays, free, self.1, each);
        free
    }
    fn unlit(&self, g: &mut Graph, rays: BufferId, count: u32) -> BufferId {
        let free = g.temp_buffer("bare", 4 * u64::from(count));
        self.0.unlit(g, rays, free, self.1, 1);
        free
    }
}

pub struct Picture {
    pub size: [u32; 2],
    /// Light before the finish.
    pub linear: Vec<[f32; 3]>,
    /// 0 to 1, as in the PNG.
    pub picture: Vec<[f32; 3]>,
    /// Share of light at what is seen, 0 to 1.
    pub share: Vec<f32>,
    pub report: Report,
    pub rays: rendom_geometry::Counts,
}

impl Picture {
    pub fn image(&self) -> Any<Image> {
        let bytes = self
            .picture
            .iter()
            .flatten()
            .map(|v| (v * 255.0 + 0.5) as u8);
        let size = Extent2D::new(self.size[0], self.size[1])?;
        Ok(Image::from_u8(
            size,
            PixelFormat::Rgb8,
            ColorSpace::Srgb,
            bytes.collect(),
        )?)
    }
}

fn film(play: &Play) -> Film<'_> {
    Film {
        scene: &play.scene,
        strikes: &play.time.strikes,
        folder: &play.folder,
        names: rendom_render::names::names,
        resolved: None,
    }
}

fn compile(kernels: &mut Kernels, sources: &[ShaderSource]) -> Result<Vec<Kernel>, rendom_core::Error> {
    let one = |source: &ShaderSource| {
        let made = kernels.add(source.clone()).map_err(rendom_motion::card::translate)?;
        Ok(kernels.get(made).clone())
    };
    sources.iter().map(one).collect()
}

pub fn card() -> Any<Device> {
    let validation = std::env::var_os("RENDOM_VALIDATE").is_some();
    Ok(Device::new(DeviceOptions {
        validation,
        ..Default::default()
    })?)
}

impl<'a> Player<'a> {
    pub fn new(gpu: &Device, play: &'a Play) -> Any<Self> {
        let mut objects = vec![];
        let mut planes = vec![];
        let mut field_box = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
        for o in &play.scene.objects {
            match o.build {
                Build::Plane => planes.push(Plane::new(o.id(), o.at, o.turn(), o.size)),
                Build::Field { .. } => {
                    for i in 0..3 {
                        field_box[0][i] = field_box[0][i].min(o.at[i] - 0.5 * o.size[i]);
                        field_box[1][i] = field_box[1][i].max(o.at[i] + 0.5 * o.size[i]);
                    }
                }
                _ => {}
            }
            if let Some((table, graph)) = o.pieces() {
                objects.push(Object {
                    shapes: o.shapes(),
                    id: o.id(),
                    rest: table.pieces(o.id())?,
                    table,
                    graph: graph.clone(),
                    stone: {
                        let look = &play.scene.looks[&o.look];
                        stone_of(look.kind.as_str(), &look.values)?
                    },
                });
            }
        }
        if field_box[0][0] > field_box[1][0] {
            field_box = [[0.0; 3]; 2];
        }
        let field = match &play.scene.film.distance {
            None => None,
            Some(file) => {
                // the field of the examples uses no values, so it gets the names only
                let path = play.folder.join(file);
                let names = rendom_render::names::names(&play.scene, None, &path, &play.folder)?;
                let names = names
                    .text
                    .split("public StructuredBuffer")
                    .next()
                    .unwrap_or_default();
                let mut field = Field::new(play.folder.join(file));
                field.files.push(("names.slang".into(), names.into()));
                Some(field)
            }
        };
        let world = World {
            skins: false,
            forms: Vec::new(),
            models: Vec::new(),
            pieces: objects
                .iter()
                .map(|o| Pieces {
                    copies: None,
                    rest: &o.rest,
                    stone: o.stone,
                    seen: Default::default(),
                    casts: true,
                    shapes: rendom_geometry::Shapes {
                        of: o.shapes.0,
                        list: o.shapes.1,
                        letters: None,
                        form: None,
                        mesh: None,
                        mesh_key: None,
                        mesh_colour_key: 0,
                    },
                })
                .collect(),
            planes,
            field,
            joined: None,
            meshlets: false,
            meshlet_cache: None,
        };
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let geometry = Geometry::new(gpu, &mut kernels, &world)?;
        let mut movers = vec![];
        for o in &objects {
            let mover = Mover::new(gpu, &o.table, &o.graph, &Default::default())?;
            let id = kernels.add(mover.source().clone())?;
            movers.push((mover, kernels.get(id).clone()));
        }
        let look = Look::new(film(play), &mut |s| compile(&mut kernels, s))?;
        let empty = vec![0u32; 12 * geometry.rows().max(1) as usize];
        Ok(Self {
            play,
            now: gpu.upload("pieces now", &empty)?,
            runner: Runner::new(gpu),
            gpu: gpu.clone(),
            kernels,
            geometry,
            movers,
            objects,
            look,
            field_box,
        })
    }

    /// Other values for the same things: nothing is compiled, no table is made again.
    pub fn with_values(&mut self, play: &'a Play) -> Any<()> {
        self.look
            .update(film(play), &mut |s| compile(&mut self.kernels, s))?;
        self.play = play;
        Ok(())
    }

    pub fn draw(&mut self, frame: u32, size: [u32; 2], samples: u32) -> Any<Picture> {
        let time = &self.play.time;
        let open = time.rate.frame_to_tick(frame.into());
        let first = state_at(&self.play.scene, &time.strikes, open)?;
        let length = time.rate.shutter(frame.into(), first.shutter);
        let length = length.min(first.shot_end - open).max(Tick(0));
        let close = Tick(open.0 + length.0);
        let landed: Vec<usize> = self
            .objects
            .iter()
            .map(|o| Ok(Motion::new(&o.table, &o.graph, &time.strikes)?.landed(open, close)))
            .collect::<Any<_>>()?;
        let mut g = Graph::new(format!("frame {frame}"));
        let mut met = self.geometry.frame(&mut g, &landed)?;
        let sums = self.look.sums(&mut g, size, samples, &first)?;
        let samples = sums.rounds();
        let rest = g.buffer(self.geometry.rest());
        for sample in 0..samples {
            let tick = sample_tick(open, length, sample);
            let state = state_at(&self.play.scene, &time.strikes, tick)?;
            let now = g.buffer(&self.now);
            for (i, (mover, kernel)) in self.movers.iter().enumerate() {
                let joined = Joined {
                    rest,
                    now,
                    rows: self.geometry.rows(),
                    first: self.geometry.first_row(i).unwrap_or(0),
                    values: &[],
                };
                let rows = landed[i] as u32..mover.rows();
                mover.pass(&mut g, kernel, &joined, &time.strikes, tick, rows)?;
            }
            let moment = rendom_geometry::Moment {
                tick,
                frame,
                field: self.field_box,
                pixel: state
                    .camera
                    .pixel_size(1.0, size[1].max(rendom_look::DETAIL_ROWS)),
                values: None,
                lean: None,
            };
            met.sample(&mut g, Some(now), moment)?;
            let moment = Moment {
                state: &state,
                hanging_lights: None,
                tick: tick.0 as i32,
                frame,
                sample,
                size,
                pieces: &[],
                pictures: Default::default(),
            };
            let seen = self
                .look
                .sample(&mut g, &moment, rest, sums, &Met(&met, size))?;
            self.look.add(&mut g, &seen, sums, &moment)?;
        }
        let done = self
            .look
            .finish(&mut g, sums, &first, size, samples, frame)?;
        let (linear, picture) = (g.read_back(done.linear), g.read_back(done.picture));
        let share = g.read_back(done.share);
        met.end(&mut g);
        let done = self.runner.run(g)?;
        let counts = self.geometry.finish(&done, met)?;
        if counts.refused > 0 {
            return Err(format!("{} rays with numbers no ray can have", counts.refused).into());
        }
        let pixels = (size[0] * size[1]) as usize;
        let read = |id| -> Any<Vec<[f32; 3]>> {
            let words = done.values::<f32>(id)?;
            Ok(words[..3 * pixels]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| [c[0], c[1], c[2]])
                .collect())
        };
        let light = read(linear)?;
        if let Some(i) = light
            .iter()
            .position(|p| p.iter().any(|v| !v.is_finite() || *v < 0.0))
        {
            let [w, _] = size;
            return Err(format!(
                "no light at {},{}: {:?}",
                i as u32 % w,
                i as u32 / w,
                light[i]
            )
            .into());
        }
        Ok(Picture {
            size,
            linear: light,
            picture: read(picture)?,
            share: done.values::<f32>(share)?[..pixels].to_vec(),
            report: done.report,
            rays: counts,
        })
    }
}
