//! Diagnostic pictures, bloom and style, output packing and readback.

use super::kernels::{NamedKernels, ShaderBatch};
use super::light::Lighting;
use super::surfaces::SurfaceFrame;
use super::{Bind, Fast, FrameData, Started};
use crate::View;
use crate::error::{of_card, of_image};
use crate::frame::{Drawn, Layers, pack};
use crate::memory::Remembered;
use crate::pack_out::{PackOutput, PackedTarget, PictureOut, take_gpu_image};
use crate::parts::Geometry as _;
use crate::quality::FileFormat;
use crate::shaders::Shaders;
use crate::simple::geometry::Geometry;
use crate::views::Views;
use rendom_core::Error;
use rendom_gpu::{Device, Kernel};
use rendom_graph::ImageId;
use rendom_graph::{BufferId, Graph as Passes, Readback};
use rendom_image::{ColorSpace, Extent2D, Frame, Image, PixelFormat};
use rendom_look::{Look, with_library};
use rendom_shader::ShaderSource;

pub(super) struct Finish<'a> {
    last: Option<rendom_look::styles::Last<'a>>,
    finish_u8: Kernel,
    picture_only: bool,
    pack_out: PackOutput,
    albedo_view: bool,
    views: Option<Views>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct FinishU8Params {
    size: [u32; 2],
    small_size: [u32; 2],
    frame: u32,
    share: f32,
    way: u32,
}

pub(super) enum FastOutput {
    Rgba8(Readback),
    Packed(PackedTarget),
    FullLayers(Layers),
}

pub(super) struct RenderView {
    pub(super) out_mode: PictureOut,
    pub(super) use_u8: bool,
    pub(super) diagnostic: bool,
    pub(super) has_style: bool,
    pub(super) write_layers: bool,
    pub(super) wire: bool,
    pub(super) normals: bool,
    pub(super) kind: View,
}

impl RenderView {
    pub(super) fn can_skip_foliage_covered(&self) -> bool {
        self.kind == View::Film && !self.write_layers
    }
}

pub(super) enum Picture {
    View {
        picture: BufferId,
        colour: BufferId,
    },
    Film {
        lighting: Lighting,
        bloom: Option<(ImageId, [u32; 2])>,
    },
}

struct FilmInputs<'a> {
    data: &'a FrameData<'a>,
    surfaces: &'a SurfaceFrame,
    view: &'a RenderView,
    lighting: &'a Lighting,
    bloom: Option<(ImageId, [u32; 2])>,
    look: &'a Look<'a>,
}

impl<'a> Finish<'a> {
    pub(super) fn sources(shaders: &Shaders, batch: &mut ShaderBatch) {
        let finish_u8_src = with_library(shaders.engine("fast/composite.slang"))
            .define("COMPOSITE", 0)
            .define("FINISH_U8", 1);

        batch.push("finish u8", finish_u8_src);
    }

    pub(super) fn style_sources(
        film: rendom_look::Film<'_>,
        has_overpaint: bool,
    ) -> Result<Vec<ShaderSource>, Error> {
        rendom_look::styles::Last::fast_required_sources_with(film, has_overpaint)
    }

    pub(super) fn compile_style(
        look_film: rendom_look::Film<'a>,
        geometry: &Geometry,
        has_overpaint: bool,
        shaders: &mut Shaders,
        gpu: &Device,
    ) -> Result<Option<rendom_look::styles::Last<'a>>, Error> {
        Ok(
            match rendom_look::styles::Last::new_fast_with(
                look_film,
                has_overpaint,
                &mut |sources| shaders.kernels_of(sources),
            )? {
                Some(last) => Some(last.with_copies(geometry.copies()).with_gpu(gpu)?),
                None => None,
            },
        )
    }

    pub(super) fn take(
        compiled: &mut NamedKernels,
        gpu: &Device,
        last: Option<rendom_look::styles::Last<'a>>,
    ) -> Self {
        Self {
            last,
            finish_u8: compiled.take("finish u8"),
            picture_only: false,
            pack_out: PackOutput::new(gpu),
            albedo_view: false,
            views: None,
        }
    }

    pub(super) fn gpu(&self) -> &Device {
        self.pack_out.gpu()
    }

    pub(super) fn select_view(
        &mut self,
        film: crate::parts::Film<'_>,
        world: &crate::parts::World,
    ) -> Result<(), Error> {
        if self.views.is_none() {
            self.views = Some(Views::new(self.gpu(), film, world, true)?);
        }
        Ok(())
    }

    pub(super) fn set_albedo_view(
        &mut self,
        on: bool,
        film: crate::parts::Film<'_>,
        world: &crate::parts::World,
    ) -> Result<(), Error> {
        if on {
            self.select_view(film, world)?;
        }
        self.albedo_view = on;
        Ok(())
    }

    pub(super) fn set_picture_only(&mut self, on: bool) {
        self.picture_only = on;
    }

    pub(super) fn set_picture_out(
        &mut self,
        mode: PictureOut,
        size: [u32; 2],
    ) -> Result<(), Error> {
        self.pack_out.set_mode(mode, size)
    }

    pub(super) fn render_view(&self, kind: View, file: FileFormat) -> RenderView {
        let out_mode = self.pack_out.mode();
        let use_u8 = match out_mode {
            PictureOut::GpuImage => false,
            PictureOut::Rgba8 => true,
            PictureOut::Default => self.picture_only || file == FileFormat::Png8Fast,
        };
        let diagnostic = self.albedo_view
            || matches!(kind, View::Clay | View::Wire | View::Depth | View::Normals);
        let has_style = self.last.is_some();
        let write_layers =
            (out_mode == PictureOut::Default && (diagnostic || !use_u8)) || has_style;

        RenderView {
            out_mode,
            use_u8,
            diagnostic,
            has_style,
            write_layers,
            wire: !self.albedo_view && kind == View::Wire,
            normals: kind == View::Normals || self.albedo_view,
            kind,
        }
    }

    pub(super) fn record_view(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        view: &RenderView,
    ) -> Picture {
        let camera = data.moment.camera();
        let size = data.moment.size;
        let SurfaceFrame {
            hits,
            edge_hits,
            shown,
            edge_shown,
            msaa_meta,
            wire,
            ..
        } = *surfaces;
        let write_layers = view.write_layers;
        let views = self.views.as_ref().expect("view kernel initialized");
        let view_code = if self.albedo_view {
            crate::views::VIEW_ALBEDO_CODE
        } else if view.kind == View::Hidden {
            View::Depth as u32
        } else {
            view.kind as u32
        };
        let (picture, colour) = views.record(
            passes,
            view_code,
            size,
            camera,
            crate::views::Samples {
                hits,
                edges: Some(crate::views::Edges {
                    hits: edge_hits,
                    msaa: msaa_meta,
                }),
                normals: view.normals.then_some([shown, edge_shown]),
                wire,
            },
            write_layers,
        );
        Picture::View { picture, colour }
    }

    pub(super) fn record_bloom(
        &self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        lighting: &Lighting,
        look: &Look<'_>,
    ) -> Option<(ImageId, [u32; 2])> {
        let FrameData { moment, stage, .. } = *data;
        let mean_image = lighting.mean_image;
        let size = moment.size;
        let frame = moment.frame;
        // 5. 3-Ring Rgba16Float Combined Bloom -> Hardware-Sampled Fast Finish (skipped when style doesn't read finished_colour).
        let need_base_finish = self.last.as_ref().map_or(true, |last| last.wants_colour());
        need_base_finish
            .then(|| look.fast_bloom_combined(passes, mean_image, stage.post, size, frame))
    }

    pub(super) fn record_finish(
        &mut self,
        passes: &mut Passes,
        data: &FrameData<'_>,
        surfaces: &SurfaceFrame,
        view: &RenderView,
        picture: Picture,
        look: &Look<'_>,
    ) -> Result<FastOutput, Error> {
        let size = data.moment.size;
        let SurfaceFrame { ids, depth, .. } = *surfaces;
        match picture {
            Picture::View { picture, colour } => {
                let target = self.pack_out.emit(passes, picture, size)?;
                Ok(match target {
                    PackedTarget::Default(picture) => FastOutput::FullLayers(Layers {
                        colour: Some(passes.read_back(colour)),
                        picture: PackedTarget::Default(picture),
                        ids: Some(passes.read_back(ids)),
                        depth: Some(passes.read_back(depth)),
                    }),
                    PackedTarget::Rgba8(readback) => FastOutput::Rgba8(readback),
                    target @ PackedTarget::GpuImage(_) => FastOutput::Packed(target),
                })
            }
            Picture::Film { lighting, bloom } => self.finish_film(
                passes,
                FilmInputs {
                    data,
                    surfaces,
                    view,
                    lighting: &lighting,
                    bloom,
                    look,
                },
            ),
        }
    }

    fn finish_film(
        &mut self,
        passes: &mut Passes,
        inputs: FilmInputs<'_>,
    ) -> Result<FastOutput, Error> {
        let FilmInputs {
            data,
            surfaces,
            view,
            lighting,
            bloom,
            look,
        } = inputs;
        let FrameData {
            moment,
            raster,
            stage,
            rest,
        } = *data;
        let SurfaceFrame {
            hits,
            shown,
            ids,
            depth,
            overpaint_px,
            ..
        } = *surfaces;
        let Lighting {
            mean_image,
            linear,
            share,
            air,
            ..
        } = *lighting;
        let RenderView {
            out_mode, use_u8, ..
        } = *view;
        let time = moment.film.time;
        let size = moment.size;
        let frame = moment.frame;
        let pixels = u64::from(moment.pixels());
        let state = moment.state;
        Ok(if let Some(last) = &self.last {
            let share_buf = share;
            let air_buf = air;
            let finished_colour = bloom.map(|(glow, small)| {
                look.fast_finish_rgb32f_combined(
                    passes, mean_image, glow, stage.post, size, small, frame,
                )
            });
            let even = time.rate.frame_to_tick(i64::from(frame & !1));
            let held = match moment.film.state_at(even) {
                Ok(s) if s.shot == state.shot => s,
                Ok(_) => state.clone(),
                Err(error) if error.code == "clock.outside" => state.clone(),
                Err(error) => return Err(error),
            };
            if use_u8 && out_mode != PictureOut::GpuImage {
                let rgba8 = last.finish_fast_u8(
                    passes,
                    hits,
                    shown,
                    raster.now,
                    stage.named,
                    stage.frame.objects,
                    finished_colour,
                    linear,
                    share_buf,
                    air_buf,
                    overpaint_px,
                    rest,
                    state,
                    &held,
                    size,
                    frame,
                )?;
                FastOutput::Rgba8(passes.read_back(rgba8))
            } else {
                let styled = last.finish_fast(
                    passes,
                    hits,
                    shown,
                    raster.now,
                    stage.named,
                    stage.frame.objects,
                    finished_colour,
                    linear,
                    share_buf,
                    air_buf,
                    overpaint_px,
                    rest,
                    state,
                    &held,
                    size,
                    frame,
                )?;
                match self.pack_out.emit(passes, styled.picture, size)? {
                    PackedTarget::Default(picture) => FastOutput::FullLayers(Layers {
                        colour: Some(passes.read_back(styled.linear)),
                        picture: PackedTarget::Default(picture),
                        ids: Some(passes.read_back(ids)),
                        depth: Some(passes.read_back(depth)),
                    }),
                    PackedTarget::Rgba8(rb) => FastOutput::Rgba8(rb),
                    target @ PackedTarget::GpuImage(_) => FastOutput::Packed(target),
                }
            }
        } else {
            let (glow, small) = bloom.expect("bloom computed when no style is active");
            if out_mode == PictureOut::GpuImage {
                let picture = look.fast_finish_rgb32f_combined(
                    passes, mean_image, glow, stage.post, size, small, frame,
                );
                FastOutput::Packed(self.pack_out.emit(passes, picture, size)?)
            } else if use_u8 {
                let rgba8 = passes.temp_buffer("picture rgba8", 4 * pixels);
                let f = FinishU8Params {
                    size,
                    small_size: small,
                    frame,
                    share: 1.0,
                    way: 0,
                };
                Bind::new(passes, "finish u8", &self.finish_u8)
                    .constants("finish", &f)
                    .read("post", stage.post)
                    .read("picture", mean_image)
                    .read("glow", glow)
                    .sampler("linear_sampler", rendom_gpu::Filter::Linear)
                    .write("result_rgba8", rgba8)
                    .threads(size);
                FastOutput::Rgba8(passes.read_back(rgba8))
            } else {
                let picture = look.fast_finish_rgb32f_combined(
                    passes, mean_image, glow, stage.post, size, small, frame,
                );
                FastOutput::FullLayers(Layers {
                    colour: Some(passes.read_back(linear)),
                    picture: PackedTarget::Default(passes.read_back(picture)),
                    ids: Some(passes.read_back(ids)),
                    depth: Some(passes.read_back(depth)),
                })
            }
        })
    }
}

impl Fast<'_> {
    pub(crate) fn finish(&mut self, started: Started) -> Result<Drawn, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        let rays = match started.asked {
            Some(asked) => self.geometry.finish(&done, asked)?,
            None => rendom_geometry::Counts::default(),
        };
        let (frame, picture) = match started.output {
            FastOutput::Rgba8(rb) => {
                let bytes = done.bytes(rb).map_err(of_card)?;
                let [width, height] = self.quality.size;
                let pixels = width as usize * height as usize;
                let mut rgb = Vec::with_capacity(pixels * 3);
                for chunk in bytes[..pixels * 4].chunks_exact(4) {
                    rgb.push(chunk[0]);
                    rgb.push(chunk[1]);
                    rgb.push(chunk[2]);
                }
                let extent =
                    Extent2D::new(self.quality.size[0], self.quality.size[1]).map_err(of_image)?;
                let picture = Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb)
                    .map_err(of_image)?;
                let frame =
                    Frame::from_color(started.metadata, picture.clone()).map_err(of_image)?;
                (frame, picture)
            }
            FastOutput::Packed(_) => {
                return Err(Error::new(
                    rendom_core::Failure::Usage,
                    "render.picture_out",
                    "finish() cannot be called when PictureOut::GpuImage is active",
                    "call finish_gpu_image() instead",
                ));
            }
            FastOutput::FullLayers(layers) => {
                pack(&done, layers, started.metadata, self.quality.size)?
            }
        };
        self.last_hidden_counts = super::HiddenCounts::read(&done, started.hidden_counts)?;
        Ok(Drawn {
            frame,
            picture,
            report: done.report,
            rays,
            remembered: Remembered::default(),
            focus_off: None,
        })
    }

    pub(crate) fn finish_gpu_image(
        &mut self,
        started: Started,
    ) -> Result<(rendom_gpu::Image, rendom_graph::Report), Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        let FastOutput::Packed(target) = started.output else {
            return Err(Error::new(
                rendom_core::Failure::Usage,
                "render.picture_out",
                "finish_gpu_image requires set_picture_out(PictureOut::GpuImage) before start()",
                "call renderer.set_picture_out(PictureOut::GpuImage) before starting frames",
            ));
        };
        let img = take_gpu_image(target)?;
        self.last_hidden_counts = super::HiddenCounts::read(&done, started.hidden_counts)?;
        Ok((img, done.report))
    }

    pub(crate) fn finish_rgba8(
        &mut self,
        started: Started,
        out: &mut Vec<u8>,
    ) -> Result<rendom_graph::Report, Error> {
        let done = self.runner.finish(started.frame).map_err(of_card)?;
        if let Some(asked) = started.asked {
            let _ = self.geometry.finish(&done, asked)?;
        }
        let FastOutput::Rgba8(rb) = started.output else {
            return Err(Error::new(
                rendom_core::Failure::Usage,
                "render.picture_out",
                "finish_rgba8 requires set_picture_out(PictureOut::Rgba8) before start()",
                "call renderer.set_picture_out(PictureOut::Rgba8) before starting frames",
            ));
        };
        let bytes = done.bytes(rb).map_err(of_card)?;
        let used = self.quality.size[0] as usize * self.quality.size[1] as usize * 4;
        out.clear();
        out.extend_from_slice(&bytes[..used]);
        self.last_hidden_counts = super::HiddenCounts::read(&done, started.hidden_counts)?;
        Ok(done.report)
    }
}
