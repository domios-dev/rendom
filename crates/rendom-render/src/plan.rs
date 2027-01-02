use crate::{Way, error::refused};
use rendom_core::Error;
use rendom_gpu::backend::{Abilities, Backend, Rays};

pub(crate) fn select(gpu: &impl Backend, way: Way) -> Result<Way, Error> {
    select_for(gpu.abilities(), way)
}

fn select_for(abilities: Abilities, way: Way) -> Result<Way, Error> {
    if abilities.rays == Rays::None {
        return Err(refused(
            "gpu.cannot",
            "This renderer requires inline ray queries for every drawing way",
            "Use a graphics device and backend that support inline ray queries, then draw again.",
        ));
    }
    Ok(way)
}

#[cfg(test)]
mod tests {
    use super::*;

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
