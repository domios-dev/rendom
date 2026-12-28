use rendom_core::Digest;
use rendom_gpu::Format;
use std::io;
use std::sync::Arc;

/// Whether a kept frame is the exact full-resolution picture or the 8-bit display-sized
/// showing form used for playing and scrubbing.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Form {
    Full,
    Showing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pixels {
    Rgba8,
    Rgba16,
    Rgb8,
}

/// Fitted 8-bit showing size for `full` inside a window picture area `viewport`,
/// matching the swapchain's Fit aspect ratio and never upscaling past `full`.
pub(crate) fn showing_size(full: [u32; 2], viewport: [u32; 2]) -> [u32; 2] {
    let [fw, fh] = [full[0].max(1), full[1].max(1)];
    let [vw, vh] = if viewport[0] == 0 || viewport[1] == 0 {
        [fw.min(1920), fh.min(1080)]
    } else {
        viewport
    };
    let bw = vw.min(fw).max(1);
    let bh = vh.min(fh).max(1);
    if u64::from(fw) * u64::from(bh) >= u64::from(bw) * u64::from(fh) {
        let h = ((u64::from(bw) * u64::from(fh) + u64::from(fw) / 2) / u64::from(fw))
            .clamp(1, u64::from(bh)) as u32;
        [bw, h]
    } else {
        let w = ((u64::from(bh) * u64::from(fw) + u64::from(fh) / 2) / u64::from(fh))
            .clamp(1, u64::from(bw)) as u32;
        [w, bh]
    }
}

/// Returns true when the window grew enough that existing Showing frames should be
/// regenerated from Full (at least 20% larger on either axis).
pub(crate) fn showing_needs_rebuild(current: [u32; 2], desired: [u32; 2]) -> bool {
    (desired[0] > current[0] && u64::from(desired[0]) * 100 >= u64::from(current[0]) * 120)
        || (desired[1] > current[1] && u64::from(desired[1]) * 100 >= u64::from(current[1]) * 120)
}

impl Pixels {
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Rgba8),
            2 => Some(Self::Rgba16),
            3 => Some(Self::Rgb8),
            _ => None,
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::Rgba8 => 1,
            Self::Rgba16 => 2,
            Self::Rgb8 => 3,
        }
    }

    pub fn stride(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16 => 8,
            Self::Rgb8 => 3,
        }
    }

    pub fn image_format(self) -> Option<Format> {
        match self {
            Self::Rgba8 => Some(Format::Rgba8),
            Self::Rgba16 => Some(Format::Rgba16Unorm),
            Self::Rgb8 => None,
        }
    }

    pub fn length(self, [w, h]: [u32; 2]) -> Option<usize> {
        let bytes = u64::from(w)
            .checked_mul(u64::from(h))?
            .checked_mul(self.stride() as u64)?;
        (bytes > 0 && bytes <= 512 * 1024 * 1024).then_some(bytes as usize)
    }
}

/// Native window pixels. Readback and reconstruction retain the alpha and every bit of colour.
/// The preview is independently stored as small RGB8 pixels.
#[derive(Clone)]
pub(crate) struct Raster {
    pub size: [u32; 2],
    pub pixels: Pixels,
    pub data: Arc<Vec<u8>>,
}

impl Raster {
    pub fn new(size: [u32; 2], pixels: Pixels, data: Vec<u8>) -> io::Result<Self> {
        if pixels.length(size) != Some(data.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid cache raster",
            ));
        }
        Ok(Self {
            size,
            pixels,
            data: Arc::new(data),
        })
    }

    pub fn preview(&self, edge: u32) -> Self {
        let [w, h] = self.size;
        let size = self.size.map(|side| {
            ((u64::from(side) * u64::from(edge) + u64::from(w.max(h)) / 2) / u64::from(w.max(h)))
                .max(1) as u32
        });
        let stride = self.pixels.stride();
        let mut data = Vec::with_capacity(size[0] as usize * size[1] as usize * 3);
        for y in 0..size[1] {
            for x in 0..size[0] {
                let px = u64::from(x) * u64::from(w) / u64::from(size[0]);
                let py = u64::from(y) * u64::from(h) / u64::from(size[1]);
                let index = (py * u64::from(w) + px) as usize * stride;
                if self.pixels == Pixels::Rgba16 {
                    for channel in self.data[index..index + 6].chunks_exact(2) {
                        let value = u16::from_le_bytes([channel[0], channel[1]]);
                        data.push(((u32::from(value) + 128) / 257) as u8);
                    }
                } else {
                    data.extend_from_slice(&self.data[index..index + 3]);
                }
            }
        }
        Self::new(size, Pixels::Rgb8, data).expect("bounded preview")
    }
}

/// The film view shares the resume key. Other views keep their own namespace.
pub(crate) fn for_view(key: Digest, view: rendom_render::View) -> Digest {
    if view == rendom_render::View::Film {
        key
    } else {
        Digest::of_parts([
            ("resume", key.0.as_slice()),
            ("view", view.name().as_bytes()),
        ])
    }
}
