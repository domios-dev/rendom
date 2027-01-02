//! Fast material, light and finish setup and recording.

use super::{
    BRIEF, Bind, Cluster, Compile, Family, FastOurKernels, Film, Finish, LAMP, Look, LookFrame,
    Moment, NONE, SLANG_FOLDER, asks_for_skins, has_shafts, include, kinds,
    list, list_lamps, screens, uses_cold_fog, uses_fog_grid, with_library,
};
use rendom_core::math::dot;
use rendom_core::{Error, Failure, Name, Tick};
use rendom_gpu::{Format, ImageDesc};
use rendom_graph::{BufferId, Graph, ImageId};
use rendom_motion::card_air::{FogAir, FogGrid};
use rendom_shader::ShaderSource;
use std::{collections::BTreeMap, fmt::Write};
use std::sync::Arc;

impl<'a> Look<'a> {
    /// Shader sources needed by [`Look::new_fast`], so callers can pre-compile them in one parallel wave.
    pub fn fast_required_sources(film: Film<'a>) -> Result<Vec<ShaderSource>, Error> {
        if let Some(error) = Error::all(kinds::check(film.scene)) {
            return Err(error);
        }
        let template = Self::base_template();
        let source = |file: &str| template.clone().with_path(format!("{SLANG_FOLDER}/{file}.slang"));
        let screens = screens(film.scene, film.strikes, film.resolved)?;
        let shines = u32::from(screens.iter().any(|screen| !screen.cells.is_empty()));
        let mut sources = Vec::with_capacity(7);
        let _ = FastOurKernels::list(&source, shines, &mut |s| {
            sources.push(s);
        });
        if uses_fog_grid(film.scene, film.resolved) {
            sources.push(FogAir::source());
        }
        Ok(sources)
    }

    /// Checks the looks and compiles only the small subset of shaders needed by `Way::Fast`
    /// (`lamps`, `clusters`, 4 combined-bloom/finish passes, and optional `fog_wind`), skipping
    /// ~45 `Way::Full` path-tracing kernels (`surface`, `air`, `light`, `add`, `soften`, `calm`, `plan`, ...).
    pub fn new_fast(film: Film<'a>, compile: Compile) -> Result<Self, Error> {
        Self::build(film, true, compile)
    }

    /// Packed copy rows are available only when geometry uploaded a copy table.
    pub fn fast_copy_bits(&self) -> u32 {
        self.copies.as_ref().map_or(0, |_| self.film.scene.copy_bits())
    }

    /// Shader sources for the fast rasterizer's tile-masked primary (`EDGE_PASS=0`) and compact edge (`EDGE_PASS=1`)
    /// surface passes, one entry per active material family in this scene.
    pub fn fast_surface_sources(&self, template: ShaderSource) -> Result<Vec<FastSurfaceSpec>, Error> {
        let copy_bits = self.fast_copy_bits();
        let shapes = u32::from(!self.faces.all.is_empty());
        let skins = asks_for_skins(self.film.scene);
        let mut base = with_library(template);
        if copy_bits != 0 {
            base = base.define("COPY_BITS", copy_bits);
        }
        let mut out = Vec::with_capacity(self.surfaces.len());
        for &(f, _) in &self.surfaces {
            let mut s = base
                .clone()
                .define("FAMILY", f.part())
                .define("SHAPES", shapes);
            if !matches!(f, Family::Film(_)) {
                s = s.define("FAMILY_NUMBER", format!("{}u", f.number()));
            }
            if skins {
                s = s.define("MESHES", 1);
            }
            if f == Family::Mesh && self.meshes.has_overpaint {
                s = s.define("HAS_OVERPAINT", 1);
                if self.film.scene.film.picture.is_some() {
                    s = s.define("STYLE_OVERPAINT", 1);
                }
            }
            let film_index = if let Family::Film(i) = f {
                let look = &self.film.scene.looks[&self.film_looks[i as usize]];
                let file = look.surface.as_deref().unwrap_or_default();
                let path = self.film.folder.join(file);
                if !path.is_file() {
                    return Err(Error::new(
                        Failure::NotFound,
                        "look.no_shader",
                        format!("the scene names \"{file}\", but {} is not there", path.display()),
                        "write the file, or correct its name; it is relative to the scene file",
                    ));
                }
                let names = (self.film.names)(self.film.scene, Some(look), &path, self.film.folder)?;
                s = s
                    .with_file("film_surface.slang", include(&path))
                    .with_file("names.slang", names.text)
                    .include_dir(path.parent().unwrap_or(self.film.folder));
                Some(i)
            } else {
                None
            };
            out.push(FastSurfaceSpec {
                family: f.number(),
                pass: f.pass(),
                is_plain: f == Family::Plain,
                is_mesh: f == Family::Mesh,
                film_index,
                primary: s.clone().define("EDGE_PASS", 0),
                edge: s.define("EDGE_PASS", 1),
            });
        }
        Ok(out)
    }

    /// Adds the same authored surfaces used by the direct passes to reflected hit evaluation.
    pub fn fast_reflected_surfaces(&self, mut source: ShaderSource) -> Result<ShaderSource, Error> {
        let scene = self.film.scene;
        source = source
            .define("HAS_OVERPAINT", u32::from(self.meshes.has_overpaint))
            .define("STYLE_OVERPAINT", u32::from(scene.film.picture.is_some()))
            .define("REFLECTED_FILM_SURFACES", self.film_looks.len());
        if self.film_looks.is_empty() {
            return Ok(source);
        }
        let mut includes = String::new();
        let mut cases = String::new();
        for (index, name) in self.film_looks.iter().enumerate() {
            let look = &scene.looks[name];
            let path = self.film.folder.join(look.surface.as_deref().unwrap_or_default());
            let module = format!("mirror_surface_names_{index}");
            let names = (self.film.names)(scene, Some(look), &path, self.film.folder)?;
            let numbers = names
                .text
                .replace("module names;", &format!("module {module};"))
                .replace("film_values", &format!("mirror_surface_{index}_film_values"))
                .replace("piece_values_", &format!("mirror_surface_{index}_piece_values_"));
            source = source
                .with_file(&format!("{module}.slang"), numbers)
                .include_dir(path.parent().unwrap_or(self.film.folder));
            let include = include(&path);
            writeln!(
                includes,
                "namespace mirror_surface_{index} {{\n#define names {module}\n{include}#undef names\n}}"
            )
            .unwrap();
            let family = Family::Film(index as u32).number();
            writeln!(
                cases,
                "case {family}u: return mirror_surface_{index}::film_surface(hit, pixel, moment_here());"
            )
            .unwrap();
        }
        let dispatch = format!(
            "{includes}\nSurface reflectedFilmSurface(uint family, Hit hit, float pixel)\n\
             {{\n    switch (family) {{\n{cases}    }}\n    return plainSurface(hit.colour, 0.6, hit.normal);\n}}\n"
        );
        Ok(source.with_file("mirror_film_surfaces.slang", dispatch))
    }

    /// Adds the look shader library and optional `FOG_WIND` define (without unrelated `shade.slang` defines).
    pub fn fast_air_source(&self, template: ShaderSource) -> ShaderSource {
        let mut s = with_library(template);
        if self.fog_wind.is_some() {
            s = s.define("FOG_WIND", 1);
        }
        s
    }

    /// Shader source for `fast/shafts.slang` march pass (`SHAFT_FILTER=0`): attaches only defines read by `shafts.slang`.
    pub fn fast_shaft_source(&self, template: ShaderSource) -> Result<ShaderSource, Error> {
        let scene = self.film.scene;
        let copy_bits = self.fast_copy_bits();
        let mut s = self
            .fast_air_source(template)
            .define("FILM_AIR", u32::from(scene.film.air.is_some()));
        if copy_bits != 0 {
            s = s.define("COPY_BITS", copy_bits);
        }
        if let Some(file) = &scene.film.air {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            s = s
                .with_file("film_air.slang", include(&path))
                .with_file("names.slang", names.text)
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        Ok(s)
    }

    /// Shader sources for the fast rasterizer's fused shade+RT shadow+fog passes (`[primary, edge]`).
    pub fn fast_shade_sources(&self, template: ShaderSource) -> Result<[ShaderSource; 2], Error> {
        let scene = self.film.scene;
        let copy_bits = self.fast_copy_bits();
        let shapes = u32::from(!self.faces.all.is_empty());
        let reflected_layer_fog = scene.looks.iter().any(|(name, look)| {
            if look.kind.as_str() != "air.fog" {
                return false;
            }
            let dense = look.values.iter().find(|(key, _)| key.as_str() == "dense");
            let track = format!("{name}.dense");
            dense.is_none_or(|(_, value)| value[0] > 0.0)
                || self.film.has_track(&track)
        });
        let mut s = with_library(template)
            .define("SHAFTS", u32::from(has_shafts(scene, self.film.resolved)))
            .define("SHAPES", shapes)
            .define("REFLECTED_LAYER_FOG", u32::from(reflected_layer_fog))
            .define("FILM_LIGHT", u32::from(scene.film.light.is_some()))
            .define("FILM_AIR", u32::from(scene.film.air.is_some()));
        if self.fog_wind.is_some() {
            s = s.define("FOG_WIND", 1);
        }
        if copy_bits != 0 {
            s = s.define("COPY_BITS", copy_bits);
        }
        let mut names_text: Option<Arc<str>> = None;
        if let Some(file) = &scene.film.light {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            names_text = Some(names.text);
            s = s
                .with_file("film_light.slang", include(&path))
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        if let Some(file) = &scene.film.air {
            let path = self.film.folder.join(file);
            if !path.is_file() {
                return Err(Error::new(
                    Failure::NotFound,
                    "look.no_shader",
                    format!("the scene names \"{file}\", but {} is not there", path.display()),
                    "write the file, or correct its name; it is relative to the scene file",
                ));
            }
            let names = (self.film.names)(scene, None, &path, self.film.folder)?;
            if names_text.is_none() {
                names_text = Some(names.text);
            }
            s = s
                .with_file("film_air.slang", include(&path))
                .include_dir(path.parent().unwrap_or(self.film.folder));
        }
        if let Some(text) = names_text {
            s = s.with_file("names.slang", text);
        }
        Ok([s.clone().define("EDGE_PASS", 0), s.define("EDGE_PASS", 1)])
    }

    /// Does the active fog look use the terrain layer?
    pub fn fast_cold_fog(&self) -> bool {
        uses_cold_fog(self.film.scene)
    }

    /// Can an active light (or baked light zone) contribute a diffuse bounce in Fast?
    pub fn fast_surface_bounce(&self) -> bool {
        let scene = self.film.scene;
        (!scene.light_zones.is_empty()
            || scene.looks.values().any(|look| {
                matches!(
                    look.kind.as_str(),
                    "light.key" | "light.small" | "light.spot"
                )
            }))
            && scene
                .looks
                .iter()
                .find(|(_, look)| look.kind.as_str() == "picture.finish")
                .is_none_or(|(name, look)| {
                    let bounces = look.values.iter().find(|(key, _)| key.as_str() == "bounces");
                    let track = format!("{name}.bounces");
                    bounces.is_none_or(|(_, value)| value[0] > 0.0)
                        || self.film.has_track(&track)
                })
    }

    /// Can this scene use the Fast key shaft columns at any moment?
    pub fn fast_key_shafts(&self) -> bool {
        let scene = self.film.scene;
        has_shafts(scene, self.film.resolved)
            && scene.looks.values().any(|look| look.kind.as_str() == "light.key")
            && scene
                .objects
                .iter()
                .any(|object| object.casts && object.seen != rendom_scene::Seen::Mirror)
    }

    /// Whether any `material.screen` look in the scene uses clear glass (`clear > 0` or tracked).
    pub fn fast_clear_screen(&self) -> bool {
        let scene = self.film.scene;
        scene.looks.iter().any(|(name, look)| {
            look.kind.as_str() == kinds::SCREEN
                && (look
                    .values
                    .iter()
                    .any(|(k, v)| k.as_str() == "clear" && v.iter().any(|x| *x > 0.0))
                    || {
                        let track = format!("{name}.clear");
                        self.film.has_track(&track)
                    })
        })
    }

    /// Whether this scene can use the fast area visibility pass.
    pub fn fast_soft_shadows(&self) -> bool {
        let scene = self.film.scene;
        scene.looks.iter().any(|(name, look)| match look.kind.as_str() {
            "light.small" => true,
            "light.key" => {
                crate::kinds::block(name, look, &BTreeMap::new())
                    .is_ok_and(|b| b.own.key.size > 1.0)
                    || {
                        let track = format!("{name}.size");
                        self.film.has_track(&track)
                    }
            }
            _ => false,
        })
    }

    /// Uploads all look/lamp/post buffers and builds the lamp & cluster tables for one fast-rasterized frame.
    pub fn fast_stage(&self, g: &mut Graph, m: &Moment, rest: BufferId) -> Result<FastStage, Error> {
        let fog_wind = self.fog_grid(g, m.state, Tick(i64::from(m.tick)))?;
        let v = self.values(g, m, fog_wind)?;
        let frame = self.frame_of(&v, m, false);
        let count = v.places.len().max(1) as u64;
        let lamps = g.temp_buffer("lamps", LAMP * count);
        let briefs = g.temp_buffer("briefs of lamps", BRIEF * count);
        let clusters = g.temp_buffer(
            "clusters of lamps",
            size_of::<Cluster>() as u64 * v.clusters.len().max(1) as u64,
        );
        if v.places.is_empty() {
            g.fill(lamps, 0);
            g.fill(briefs, 0);
            g.fill(clusters, 0);
        } else {
            let at = list_lamps(g, &v.places);
            let balls = list(g, "cluster places", &v.clusters);
            Bind::new(g, "lamps", self.ours.lamps())
                .constants("frame", &frame)
                .read("places", at)
                .read("panes", v.slots[&3])
                .read("screens", v.screens)
                .read("texels", v.texels)
                .write("lamps", lamps)
                .write("briefs", briefs)
                .threads([frame.lamps, 1]);
            Bind::new(g, "lamps", self.ours.clusters())
                .constants("frame", &frame)
                .read("cluster_places", balls)
                .read("briefs", briefs)
                .write("clusters", clusters)
                .threads([frame.clusters, 1]);
        }
        let post = list(g, "post", &[self.finish_values(m.state)?.0]);
        let copies = self.copies.as_ref().map_or(rest, |c| g.buffer(c));
        let mesh_skin_buffers = self
            .meshes
            .buffers
            .iter()
            .map(|(name, buffer)| (*name, g.buffer(buffer)))
            .collect();
        let foggy = v.foggy() || self.film.scene.film.air.is_some();
        let lit_body = v.set.fog.dense > 0.0
            || v.set.fog.bands > 0.0
            || self.film.scene.film.air.is_some();
        let key_shafts = lit_body
            && v.set.fog.shafts > 0.0
            && v.set.key.strength * v.set.fog.key > 0.0
            && v.set.key.colour.iter().any(|&value| value > 0.0);
        let sky = &v.set.sky;
        let moon = &v.set.moon;
        let key = v.set.key.strength > 0.0 && v.set.key.colour.iter().any(|&value| value > 0.0);
        let has_bounce_light = key || frame.lamps > 0 || frame.spots > 0;
        let has_zones = !self.film.scene.light_zones.is_empty();
        let indirect = (frame.bounces > 0 || sky.fill.into_iter().chain(sky.low).any(|v| v > 1e-5))
            && (has_bounce_light
                || has_zones
                || sky.fill.into_iter().chain(sky.low).chain(sky.high).chain(sky.glow).any(|v| v > 0.0)
                || (moon.bright > 0.0 && moon.halo > 0.0 && moon.colour.iter().any(|&v| v > 0.0)));
        // Rank emitters independently of the camera and receiver so a moving
        // light does not switch between soft and hard shadows across a surface.
        let mut soft_shadows = [NONE; 2];
        let mut strength = [0.0; 2];
        let luma = [0.2126, 0.7152, 0.0722];
        if key && v.set.key.size > 1.0 {
            soft_shadows[0] = NONE - 1;
            strength[0] = f32::INFINITY;
        }
        // Dense lamp arrays already choose a single caster per receiver.
        // Keep that policy for those arrays, where global ranking would also
        // change which lights cast a shadow.
        if frame.lamps <= 8 {
            // Compare fill lamps at one metre with the full strength of an
            // unpooled key. A weak accent need not consume a visibility slot.
            let minimum = if v.set.key.pool >= 1_000_000.0 {
                0.1 * v.set.key.strength * dot(v.set.key.colour, luma)
            } else {
                0.0
            };
            for (i, lamp) in v.places.iter().enumerate() {
                if lamp.pane != NONE || lamp.radius <= 0.001 {
                    continue;
                }
                let power = dot(lamp.colour, luma);
                if power <= minimum {
                    continue;
                }
                let brighter = |slot: usize| {
                    power > strength[slot]
                        || (power == strength[slot]
                            && v.places.get(soft_shadows[slot] as usize).is_some_and(|other| lamp.index < other.index))
                };
                if brighter(0) {
                    soft_shadows[1] = soft_shadows[0];
                    strength[1] = strength[0];
                    soft_shadows[0] = i as u32;
                    strength[0] = power;
                } else if brighter(1) {
                    soft_shadows[1] = i as u32;
                    strength[1] = power;
                }
            }
        }
        Ok(FastStage {
            frame,
            fog_wind,
            stage: v.stage,
            named: v.named,
            part_named: v.part_named,
            mesh_looks: v.mesh_looks,
            slots: [v.slots[&0], v.slots[&1], v.slots[&2], v.slots[&3], v.slots[&4]],
            casts: v.casts,
            screens: v.screens,
            texels: v.texels,
            spots: v.spots,
            film: v.film,
            film_air: v.film_air,
            film_light: v.film_light,
            shape_rows: v.shape_rows,
            shape_faces: v.shape_faces,
            lamps,
            briefs,
            clusters,
            post,
            copies,
            mesh_skin_buffers,
            foggy,
            key_shafts,
            cold_fog: v.set.fog.cold > 0.0 && v.set.fog.dense > 0.0,
            indirect,
            soft_shadows,
            shadow_carriers: soft_shadows.map(|i| v.places.get(i as usize).map_or(0, |l| l.carrier)),
            bounce_objects: if frame.bounces > 0 && (has_bounce_light || has_zones) {
                frame.objects
            } else {
                0
            },
            lamp_looks: v.lamp_looks,
        })
    }

    /// Runs the 3-ring bloom pyramid on `mean` (`Rgba32Float`), returning the three glow images and their resolution.
    pub fn fast_bloom(
        &self,
        g: &mut Graph,
        mean: ImageId,
        post: BufferId,
        size: [u32; 2],
        frame: u32,
    ) -> ([ImageId; 3], [u32; 2]) {
        let rows = 480.min(size[1]);
        let small = [
            ((size[0] * rows) as f32 / size[1] as f32).round().max(1.0) as u32,
            rows,
        ];
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let tiny = ImageDesc::new(small[0], small[1], Format::Rgba32Float);
        let start = g.temp_image("small", tiny);
        Bind::new(g, "bloom", self.ours.small())
            .constants("finish", &f)
            .read("picture", mean)
            .write("result", start)
            .threads(small);
        let mut glows = Vec::with_capacity(3);
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", tiny), g.temp_image("glow", tiny));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                let f = Finish {
                    way: ring * 2 + way,
                    ..f
                };
                Bind::new(g, "bloom", self.ours.blur())
                    .constants("finish", &f)
                    .read("post", post)
                    .read("picture", from)
                    .write("result", to)
                    .threads(small);
            }
            glows.push(full);
        }
        ([glows[0], glows[1], glows[2]], small)
    }

    /// Runs the 3-ring bloom pyramid in `Rgba16Float` and merges all 3 weighted rings into one
    /// `Rgba16Float` image at `small` resolution so full-resolution finish does a single hardware bilinear sample.
    pub fn fast_bloom_combined(
        &self,
        g: &mut Graph,
        mean: ImageId,
        post: BufferId,
        size: [u32; 2],
        frame: u32,
    ) -> (ImageId, [u32; 2]) {
        let rows = 480.min(size[1]);
        let small = [
            ((size[0] * rows) as f32 / size[1] as f32).round().max(1.0) as u32,
            rows,
        ];
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let tiny = ImageDesc::new(small[0], small[1], Format::Rgba16Float);
        let start = g.temp_image("small", tiny);
        Bind::new(g, "bloom", self.ours.small())
            .constants("finish", &f)
            .read("picture", mean)
            .write("result", start)
            .threads(small);
        let mut glows = Vec::with_capacity(3);
        for ring in 0..3 {
            let (half, full) = (g.temp_image("blur", tiny), g.temp_image("glow", tiny));
            for (way, from, to) in [(0, start, half), (1, half, full)] {
                let f = Finish {
                    way: ring * 2 + way,
                    ..f
                };
                Bind::new(g, "bloom", self.ours.blur())
                    .constants("finish", &f)
                    .read("post", post)
                    .read("picture", from)
                    .write("result", to)
                    .threads(small);
            }
            glows.push(full);
        }
        let combined = g.temp_image("glow combined", tiny);
        Bind::new(g, "bloom", self.ours.combine_glow())
            .constants("finish", &f)
            .read("post", post)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", combined)
            .threads(small);
        (combined, small)
    }

    /// Runs the engine's float3 sRGB finish pass using a pre-combined bloom image + hardware linear sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_finish_rgb32f_combined(
        &self,
        g: &mut Graph,
        mean: ImageId,
        glow: ImageId,
        post: BufferId,
        size: [u32; 2],
        small: [u32; 2],
        frame: u32,
    ) -> BufferId {
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let out = g.temp_buffer("picture", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "finish", self.ours.last_combined())
            .constants("finish", &f)
            .read("post", post)
            .read("picture", mean)
            .read("glow", glow)
            .sampler("linear_sampler", rendom_gpu::Filter::Linear)
            .write("result", out)
            .threads(size);
        out
    }

    /// Runs the engine's float3 sRGB finish pass (`bloom + tone_curve + grain`) for 16-bit PNG / EXR output.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_finish_rgb32f(
        &self,
        g: &mut Graph,
        mean: ImageId,
        glows: [ImageId; 3],
        post: BufferId,
        size: [u32; 2],
        small: [u32; 2],
        frame: u32,
    ) -> BufferId {
        let f = Finish {
            size,
            small,
            frame,
            share: 1.0,
            way: 0,
        };
        let out = g.temp_buffer("picture", 12 * u64::from(size[0] * size[1]));
        Bind::new(g, "finish", &self.ours.full().last)
            .constants("finish", &f)
            .read("post", post)
            .read("picture", mean)
            .read("glow0", glows[0])
            .read("glow1", glows[1])
            .read("glow2", glows[2])
            .write("result", out)
            .threads(size);
        out
    }
}

/// One active material family for the fast rasterizer's surface evaluation passes.
pub struct FastSurfaceSpec {
    /// Family number (`Family::number()`).
    pub family: u32,
    /// Pass name for GPU profiling.
    pub pass: &'static str,
    /// True for `Family::Plain`, which is the first surface pass (writes `shown`).
    pub is_plain: bool,
    /// True for `Family::Mesh` (`FAMILY == 7`).
    pub is_mesh: bool,
    /// Index into `FastStage::film` when this family is a `material.film` look.
    pub film_index: Option<u32>,
    /// Tile-masked primary surface shader (`EDGE_PASS=0`).
    pub primary: ShaderSource,
    /// Compact edge surface shader (`EDGE_PASS=1`).
    pub edge: ShaderSource,
}

/// All per-frame look buffers needed by the fast rasterizer + RT shadow/bounce path.
pub struct FastStage {
    pub frame: LookFrame,
    pub fog_wind: Option<FogGrid>,
    pub stage: BufferId,
    pub named: BufferId,
    pub part_named: BufferId,
    pub mesh_looks: BufferId,
    pub slots: [BufferId; 5],
    pub casts: BufferId,
    pub screens: BufferId,
    pub texels: BufferId,
    pub spots: BufferId,
    pub film: BTreeMap<u32, BufferId>,
    pub film_air: BufferId,
    pub film_light: BufferId,
    pub shape_rows: BufferId,
    pub shape_faces: BufferId,
    pub lamps: BufferId,
    pub briefs: BufferId,
    pub clusters: BufferId,
    pub post: BufferId,
    pub copies: BufferId,
    pub mesh_skin_buffers: Vec<(&'static str, BufferId)>,
    pub foggy: bool,
    pub key_shafts: bool,
    pub cold_fog: bool,
    pub indirect: bool,
    /// Two emitters for the fast visibility grid. MAX is empty, MAX-1 is the key.
    pub soft_shadows: [u32; 2],
    pub shadow_carriers: [u32; 2],
    pub bounce_objects: u32,
    /// Look name corresponding to each entry in `lamps` (`0..frame.lamps`), for `LightMode` filtering.
    pub lamp_looks: Vec<Name>,
}
