use rendom_core::Digest;
use rendom_gpu::Format;
use std::io;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pixels {
    Rgba8,
    Rgba16,
    Rgb8,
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
