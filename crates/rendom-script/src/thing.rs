use crate::vm::refused;
use mlua::{LightUserData, Table};

/// VM-local ordinals. Luau hashes the pointer bits, so these must never be addresses.
pub(crate) fn handle(things: &Table, name: &str) -> mlua::Result<LightUserData> {
    let number = match things.raw_get::<Option<usize>>(name)? {
        Some(number) => number,
        None => {
            let number = things.raw_len() + 1;
            things.raw_set(number, name)?;
            things.raw_set(name, number)?;
            number
        }
    };
    Ok(LightUserData(std::ptr::without_provenance_mut(number)))
}

pub(crate) fn name(things: &Table, thing: LightUserData) -> mlua::Result<mlua::String> {
    things
        .raw_get::<Option<mlua::String>>(thing.0.addr())?
        .ok_or_else(|| mlua::Error::external(refused("script.run", "give a thing from this scene")))
}
