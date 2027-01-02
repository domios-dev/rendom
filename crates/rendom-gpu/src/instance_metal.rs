//! Host layout for Metal's packed user-ID instance descriptor.

use std::mem::{align_of, offset_of, size_of};

#[repr(C)]
pub struct MetalInstance {
    /// Three basis vectors and the translation, in column order.
    pub transform: [[f32; 3]; 4],
    pub options: u32,
    pub mask: u32,
    pub intersection_table_offset: u32,
    pub acceleration_structure_index: u32,
    pub user_id: u32,
}

const _: () = {
    assert!(size_of::<MetalInstance>() == 68);
    assert!(align_of::<MetalInstance>() == 4);
    assert!(offset_of!(MetalInstance, transform) == 0);
    assert!(offset_of!(MetalInstance, options) == 48);
    assert!(offset_of!(MetalInstance, mask) == 52);
    assert!(offset_of!(MetalInstance, intersection_table_offset) == 56);
    assert!(offset_of!(MetalInstance, acceleration_structure_index) == 60);
    assert!(offset_of!(MetalInstance, user_id) == 64);
};
