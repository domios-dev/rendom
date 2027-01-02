use crate::{Way, error::refused};
use rendom_core::Error;
use rendom_gpu::{
    Device, DeviceOptions,
    backend::{Abilities, Backend},
};

/// Plans the required drawing features before creating the device.
pub fn open_device(options: DeviceOptions) -> Result<Device, Error> {
    Device::new_with_plan(options, Abilities::require_inline_rays).map_err(open_error)
}

fn open_error(error: rendom_gpu::Error) -> Error {
    if error.code == "gpu.cannot" {
        return refused(error.code, error.message, &error.next_step);
    }
    crate::error::of_card(error)
}

pub(crate) fn select(gpu: &impl Backend, way: Way) -> Result<Way, Error> {
    select_for(gpu.abilities(), way)
}

fn select_for(abilities: Abilities, way: Way) -> Result<Way, Error> {
    abilities.require_inline_rays().map_err(open_error)?;
    Ok(way)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_gpu::backend::Rays;

    #[test]
    fn every_drawing_way_requires_rays() {
        for way in [Way::Fast, Way::Full, Way::Clay, Way::Raw] {
            let error = select_for(Abilities { rays: Rays::None }, way).unwrap_err();
            assert_eq!(error.code, "gpu.cannot");
            assert!(error.next.contains("inline ray queries"));
            for rays in [Rays::Hardware, Rays::Software] {
                assert_eq!(select_for(Abilities { rays }, way).unwrap(), way);
            }
        }
    }
}
