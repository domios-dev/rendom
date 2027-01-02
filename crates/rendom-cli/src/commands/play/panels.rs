use super::timeline::Panel;
use super::window::Hwnd;
use rendom_core::Error;

#[cfg(windows)]
pub(super) use native::Panels;

#[cfg(not(windows))]
#[derive(Default)]
pub(super) struct Panels;

#[cfg(not(windows))]
impl Panels {
    pub fn show(&mut self, _: Hwnd, _: &[Panel]) -> Result<(), Error> {
        Ok(())
    }
}

#[cfg(windows)]
mod native {
    use super::*;
    use rendom_core::Failure;
    use std::{ffi::c_void, ptr, sync::Arc};

    type Handle = *mut c_void;
    type HResult = i32;

    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D_DRIVER_TYPE_WARP: u32 = 5;
    const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
    const D3D11_SDK_VERSION: u32 = 7;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const DXGI_ALPHA_MODE_PREMULTIPLIED: u32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIDEVICE: Guid = Guid {
        data1: 0x54ec_77fa,
        data2: 0x1377,
        data3: 0x44e6,
        data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
    };
    const IID_IDCOMPOSITIONDEVICE: Guid = Guid {
        data1: 0xc37e_a93a,
        data2: 0xe7aa,
        data3: 0x450d,
        data4: [0xb1, 0x6f, 0x97, 0x46, 0xcb, 0x04, 0x07, 0xf3],
    };
    const IID_ID3D11TEXTURE2D: Guid = Guid {
        data1: 0x6f15_aaf2,
        data2: 0xd208,
        data3: 0x4e89,
        data4: [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
    };

    #[repr(C)]
    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3D11Box {
        left: u32,
        top: u32,
        front: u32,
        right: u32,
        bottom: u32,
        back: u32,
    }

    #[link(name = "d3d11")]
    unsafe extern "system" {
        fn D3D11CreateDevice(
            adapter: Handle,
            driver_type: u32,
            software: Handle,
            flags: u32,
            feature_levels: *const u32,
            feature_levels_count: u32,
            sdk_version: u32,
            device: *mut Handle,
            feature_level: *mut u32,
            context: *mut Handle,
        ) -> HResult;
    }

    #[link(name = "dcomp")]
    unsafe extern "system" {
        fn DCompositionCreateDevice(
            dxgi_device: Handle,
            iid: *const Guid,
            dcomp_device: *mut Handle,
        ) -> HResult;
    }

    fn hr_err(action: &str, hr: HResult) -> Error {
        Error::new(
            Failure::Engine,
            "play.overlay",
            format!("Could not {action}: HRESULT 0x{:08x}", hr as u32),
            "Open the window in a Windows desktop session with DirectComposition.",
        )
    }

    fn check(action: &str, hr: HResult) -> Result<(), Error> {
        if hr >= 0 {
            Ok(())
        } else {
            Err(hr_err(action, hr))
        }
    }

    struct ComPtr(Handle);

    impl ComPtr {
        unsafe fn from_raw(ptr: Handle) -> Self {
            debug_assert!(!ptr.is_null());
            Self(ptr)
        }

        fn raw(&self) -> Handle {
            self.0
        }

        unsafe fn vtbl(&self) -> *const *const c_void {
            unsafe { *(self.0 as *const *const *const c_void) }
        }

        unsafe fn query_interface(&self, iid: &Guid) -> Result<ComPtr, HResult> {
            let mut out = ptr::null_mut();
            let f: unsafe extern "system" fn(Handle, *const Guid, *mut Handle) -> HResult =
                unsafe { std::mem::transmute(*self.vtbl().add(0)) };
            let hr = unsafe { f(self.0, iid, &mut out) };
            if hr >= 0 {
                Ok(unsafe { ComPtr::from_raw(out) })
            } else {
                Err(hr)
            }
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let f: unsafe extern "system" fn(Handle) -> u32 =
                        std::mem::transmute(*self.vtbl().add(2));
                    f(self.0);
                }
            }
        }
    }

    // Verified vtable indices against Windows SDK 10.0.26100.0 (dcomp.h / d3d11.h).
    unsafe fn dcomp_commit(dev: &ComPtr) -> HResult {
        let f: unsafe extern "system" fn(Handle) -> HResult =
            unsafe { std::mem::transmute(*dev.vtbl().add(3)) };
        unsafe { f(dev.raw()) }
    }

    unsafe fn dcomp_create_target_for_hwnd(
        dev: &ComPtr,
        hwnd: Handle,
        topmost: i32,
    ) -> Result<ComPtr, HResult> {
        let mut out = ptr::null_mut();
        let f: unsafe extern "system" fn(Handle, Handle, i32, *mut Handle) -> HResult =
            unsafe { std::mem::transmute(*dev.vtbl().add(6)) };
        let hr = unsafe { f(dev.raw(), hwnd, topmost, &mut out) };
        if hr >= 0 {
            Ok(unsafe { ComPtr::from_raw(out) })
        } else {
            Err(hr)
        }
    }

    unsafe fn dcomp_create_visual(dev: &ComPtr) -> Result<ComPtr, HResult> {
        let mut out = ptr::null_mut();
        let f: unsafe extern "system" fn(Handle, *mut Handle) -> HResult =
            unsafe { std::mem::transmute(*dev.vtbl().add(7)) };
        let hr = unsafe { f(dev.raw(), &mut out) };
        if hr >= 0 {
            Ok(unsafe { ComPtr::from_raw(out) })
        } else {
            Err(hr)
        }
    }

    unsafe fn dcomp_create_surface(
        dev: &ComPtr,
        width: u32,
        height: u32,
    ) -> Result<ComPtr, HResult> {
        let mut out = ptr::null_mut();
        let f: unsafe extern "system" fn(Handle, u32, u32, u32, u32, *mut Handle) -> HResult =
            unsafe { std::mem::transmute(*dev.vtbl().add(8)) };
        let hr = unsafe {
            f(
                dev.raw(),
                width,
                height,
                DXGI_FORMAT_B8G8R8A8_UNORM,
                DXGI_ALPHA_MODE_PREMULTIPLIED,
                &mut out,
            )
        };
        if hr >= 0 {
            Ok(unsafe { ComPtr::from_raw(out) })
        } else {
            Err(hr)
        }
    }

    unsafe fn dcomp_create_effect_group(dev: &ComPtr) -> Result<ComPtr, HResult> {
        let mut out = ptr::null_mut();
        let f: unsafe extern "system" fn(Handle, *mut Handle) -> HResult =
            unsafe { std::mem::transmute(*dev.vtbl().add(23)) };
        let hr = unsafe { f(dev.raw(), &mut out) };
        if hr >= 0 {
            Ok(unsafe { ComPtr::from_raw(out) })
        } else {
            Err(hr)
        }
    }

    unsafe fn target_set_root(target: &ComPtr, visual: &ComPtr) -> HResult {
        let f: unsafe extern "system" fn(Handle, Handle) -> HResult =
            unsafe { std::mem::transmute(*target.vtbl().add(3)) };
        unsafe { f(target.raw(), visual.raw()) }
    }

    // MSVC places the float overload after the IDCompositionAnimation* overload in the vtable.
    unsafe fn visual_set_offset_x(visual: &ComPtr, x: f32) -> HResult {
        let f: unsafe extern "system" fn(Handle, f32) -> HResult =
            unsafe { std::mem::transmute(*visual.vtbl().add(4)) };
        unsafe { f(visual.raw(), x) }
    }

    unsafe fn visual_set_offset_y(visual: &ComPtr, y: f32) -> HResult {
        let f: unsafe extern "system" fn(Handle, f32) -> HResult =
            unsafe { std::mem::transmute(*visual.vtbl().add(6)) };
        unsafe { f(visual.raw(), y) }
    }

    unsafe fn visual_set_effect(visual: &ComPtr, effect: &ComPtr) -> HResult {
        let f: unsafe extern "system" fn(Handle, Handle) -> HResult =
            unsafe { std::mem::transmute(*visual.vtbl().add(10)) };
        unsafe { f(visual.raw(), effect.raw()) }
    }

    unsafe fn visual_set_content(visual: &ComPtr, content: Option<&ComPtr>) -> HResult {
        let f: unsafe extern "system" fn(Handle, Handle) -> HResult =
            unsafe { std::mem::transmute(*visual.vtbl().add(15)) };
        unsafe { f(visual.raw(), content.map_or(ptr::null_mut(), ComPtr::raw)) }
    }

    unsafe fn visual_add_visual(root: &ComPtr, child: &ComPtr) -> HResult {
        // With referenceVisual == NULL, insertAbove == FALSE (0) appends to the front/top of z-order.
        let f: unsafe extern "system" fn(Handle, Handle, i32, Handle) -> HResult =
            unsafe { std::mem::transmute(*root.vtbl().add(16)) };
        unsafe { f(root.raw(), child.raw(), 0, ptr::null_mut()) }
    }

    unsafe fn visual_remove_all(root: &ComPtr) -> HResult {
        let f: unsafe extern "system" fn(Handle) -> HResult =
            unsafe { std::mem::transmute(*root.vtbl().add(18)) };
        unsafe { f(root.raw()) }
    }

    unsafe fn effect_set_opacity(effect: &ComPtr, opacity: f32) -> HResult {
        let f: unsafe extern "system" fn(Handle, f32) -> HResult =
            unsafe { std::mem::transmute(*effect.vtbl().add(4)) };
        unsafe { f(effect.raw(), opacity) }
    }

    unsafe fn surface_begin_draw(surface: &ComPtr) -> Result<(ComPtr, Point), HResult> {
        let mut tex = ptr::null_mut();
        let mut offset = Point::default();
        let f: unsafe extern "system" fn(
            Handle,
            *const c_void,
            *const Guid,
            *mut Handle,
            *mut Point,
        ) -> HResult = unsafe { std::mem::transmute(*surface.vtbl().add(3)) };
        let hr = unsafe {
            f(
                surface.raw(),
                ptr::null(),
                &IID_ID3D11TEXTURE2D,
                &mut tex,
                &mut offset,
            )
        };
        if hr >= 0 {
            Ok((unsafe { ComPtr::from_raw(tex) }, offset))
        } else {
            Err(hr)
        }
    }

    unsafe fn surface_end_draw(surface: &ComPtr) -> HResult {
        let f: unsafe extern "system" fn(Handle) -> HResult =
            unsafe { std::mem::transmute(*surface.vtbl().add(4)) };
        unsafe { f(surface.raw()) }
    }

    unsafe fn ctx_update_subresource(
        ctx: &ComPtr,
        dst: &ComPtr,
        region: &D3D11Box,
        src: *const u8,
        row_pitch: u32,
    ) {
        let f: unsafe extern "system" fn(
            Handle,
            Handle,
            u32,
            *const D3D11Box,
            *const c_void,
            u32,
            u32,
        ) = unsafe { std::mem::transmute(*ctx.vtbl().add(48)) };
        unsafe { f(ctx.raw(), dst.raw(), 0, region, src.cast(), row_pitch, 0) };
    }

    fn create_d3d_and_dcomp() -> Result<(ComPtr, ComPtr, ComPtr), Error> {
        let mut dev = ptr::null_mut();
        let mut ctx = ptr::null_mut();
        let mut hr = unsafe {
            D3D11CreateDevice(
                ptr::null_mut(),
                D3D_DRIVER_TYPE_HARDWARE,
                ptr::null_mut(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                ptr::null(),
                0,
                D3D11_SDK_VERSION,
                &mut dev,
                ptr::null_mut(),
                &mut ctx,
            )
        };
        if hr < 0 {
            hr = unsafe {
                D3D11CreateDevice(
                    ptr::null_mut(),
                    D3D_DRIVER_TYPE_WARP,
                    ptr::null_mut(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    ptr::null(),
                    0,
                    D3D11_SDK_VERSION,
                    &mut dev,
                    ptr::null_mut(),
                    &mut ctx,
                )
            };
        }
        check("create Direct3D11 overlay device", hr)?;
        let d3d_dev = unsafe { ComPtr::from_raw(dev) };
        let d3d_ctx = unsafe { ComPtr::from_raw(ctx) };
        let dxgi = unsafe { d3d_dev.query_interface(&IID_IDXGIDEVICE) }
            .map_err(|hr| hr_err("query DXGI device", hr))?;
        let mut dcomp = ptr::null_mut();
        check(
            "create DirectComposition device",
            unsafe { DCompositionCreateDevice(dxgi.raw(), &IID_IDCOMPOSITIONDEVICE, &mut dcomp) },
        )?;
        let dcomp = unsafe { ComPtr::from_raw(dcomp) };
        Ok((d3d_dev, d3d_ctx, dcomp))
    }

    struct VisualSlot {
        visual: ComPtr,
        effect: ComPtr,
        surface: Option<ComPtr>,
        size: (u32, u32),
        at: Option<(u32, u32)>,
        opacity: Option<u8>,
        pixels: Arc<[u8]>,
    }

    impl VisualSlot {
        fn new(dcomp: &ComPtr) -> Result<Self, Error> {
            let visual = unsafe { dcomp_create_visual(dcomp) }
                .map_err(|hr| hr_err("create panel visual", hr))?;
            let effect = unsafe { dcomp_create_effect_group(dcomp) }
                .map_err(|hr| hr_err("create panel opacity effect", hr))?;
            check("attach panel opacity effect", unsafe {
                visual_set_effect(&visual, &effect)
            })?;
            Ok(Self {
                visual,
                effect,
                surface: None,
                size: (0, 0),
                at: None,
                opacity: None,
                pixels: Arc::default(),
            })
        }

        fn update(
            &mut self,
            dcomp: &ComPtr,
            ctx: &ComPtr,
            panel: &Panel,
        ) -> Result<bool, Error> {
            let mut dirty = false;
            let size = (panel.width, panel.height);
            let resized = self.surface.is_none() || self.size != size;
            let pixels_changed = resized || !Arc::ptr_eq(&self.pixels, &panel.pixels);
            if resized {
                let surface = unsafe { dcomp_create_surface(dcomp, panel.width, panel.height) }
                    .map_err(|hr| hr_err("create panel surface", hr))?;
                check("bind panel surface", unsafe {
                    visual_set_content(&self.visual, Some(&surface))
                })?;
                self.surface = Some(surface);
                self.size = size;
                dirty = true;
            }
            if pixels_changed {
                let surface = self.surface.as_ref().expect("panel surface");
                let (tex, offset) = unsafe { surface_begin_draw(surface) }
                    .map_err(|hr| hr_err("begin panel surface draw", hr))?;
                let region = D3D11Box {
                    left: offset.x as u32,
                    top: offset.y as u32,
                    front: 0,
                    right: offset.x as u32 + panel.width,
                    bottom: offset.y as u32 + panel.height,
                    back: 1,
                };
                unsafe {
                    ctx_update_subresource(
                        ctx,
                        &tex,
                        &region,
                        panel.pixels.as_ptr(),
                        panel.width * 4,
                    );
                }
                drop(tex);
                check("end panel surface draw", unsafe { surface_end_draw(surface) })?;
                self.pixels = panel.pixels.clone();
                dirty = true;
            }
            if self.at != Some(panel.at) {
                check("position panel X", unsafe {
                    visual_set_offset_x(&self.visual, panel.at.0 as f32)
                })?;
                check("position panel Y", unsafe {
                    visual_set_offset_y(&self.visual, panel.at.1 as f32)
                })?;
                self.at = Some(panel.at);
                dirty = true;
            }
            if self.opacity != Some(panel.opacity) {
                check("set panel opacity", unsafe {
                    effect_set_opacity(&self.effect, f32::from(panel.opacity) / 255.0)
                })?;
                self.opacity = Some(panel.opacity);
                dirty = true;
            }
            Ok(dirty)
        }
    }

    struct Composition {
        hwnd: Handle,
        // Drop children/target/root before dcomp and d3d devices.
        slots: Vec<Option<VisualSlot>>,
        attached: Vec<usize>,
        root: ComPtr,
        _target: ComPtr,
        dcomp: ComPtr,
        d3d_ctx: ComPtr,
        _d3d_dev: ComPtr,
    }

    impl Composition {
        fn new(hwnd: Handle) -> Result<Self, Error> {
            let (d3d_dev, d3d_ctx, dcomp) = create_d3d_and_dcomp()?;
            let target = unsafe { dcomp_create_target_for_hwnd(&dcomp, hwnd, 1) }
                .map_err(|hr| hr_err("attach DirectComposition target to play window", hr))?;
            let root = unsafe { dcomp_create_visual(&dcomp) }
                .map_err(|hr| hr_err("create DirectComposition root visual", hr))?;
            check("bind DirectComposition root visual", unsafe {
                target_set_root(&target, &root)
            })?;
            check("commit initial DirectComposition tree", unsafe {
                dcomp_commit(&dcomp)
            })?;
            Ok(Self {
                hwnd,
                slots: Vec::new(),
                attached: Vec::new(),
                root,
                _target: target,
                dcomp,
                d3d_ctx,
                _d3d_dev: d3d_dev,
            })
        }

        fn show(&mut self, panels: &[Panel]) -> Result<(), Error> {
            let mut dirty = false;
            let mut order = Vec::with_capacity(panels.len());
            for panel in panels {
                if panel.width == 0 || panel.height == 0 || panel.opacity == 0 {
                    continue;
                }
                if self.slots.len() <= panel.id {
                    self.slots.resize_with(panel.id + 1, || None);
                }
                let slot = &mut self.slots[panel.id];
                if slot.is_none() {
                    *slot = Some(VisualSlot::new(&self.dcomp)?);
                }
                dirty |= slot
                    .as_mut()
                    .expect("panel visual")
                    .update(&self.dcomp, &self.d3d_ctx, panel)?;
                order.push(panel.id);
            }
            if order != self.attached {
                check("clear panel visual list", unsafe {
                    visual_remove_all(&self.root)
                })?;
                for &id in &order {
                    let visual = &self.slots[id].as_ref().expect("attached visual").visual;
                    check("attach panel visual", unsafe {
                        visual_add_visual(&self.root, visual)
                    })?;
                }
                self.attached = order;
                dirty = true;
            }
            if dirty {
                check("commit DirectComposition panels", unsafe {
                    dcomp_commit(&self.dcomp)
                })?;
            }
            Ok(())
        }
    }

    #[derive(Default)]
    pub(in crate::commands::play) struct Panels {
        comp: Option<Composition>,
    }

    impl Panels {
        pub fn show(&mut self, hwnd: Hwnd, panels: &[Panel]) -> Result<(), Error> {
            let handle = hwnd.raw();
            if handle.is_null() {
                return Ok(());
            }
            if self.comp.as_ref().is_none_or(|c| c.hwnd != handle) {
                self.comp = Some(Composition::new(handle)?);
            }
            if let Err(error) = self.comp.as_mut().expect("dcomp").show(panels) {
                // Recover cleanly if D3D11/DComp lost its device (e.g. display reset).
                drop(self.comp.take());
                self.comp = Some(Composition::new(handle)?);
                self.comp.as_mut().expect("dcomp").show(panels).map_err(|_| error)?;
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn directcomposition_visual_and_surface_vtables_work() {
            let (_d3d_dev, d3d_ctx, dcomp) = create_d3d_and_dcomp().expect("d3d + dcomp");
            let root = unsafe { dcomp_create_visual(&dcomp) }.expect("root visual");
            let mut slot = VisualSlot::new(&dcomp).expect("slot");
            let panel = Panel {
                id: 0,
                at: (12, 24),
                width: 16,
                height: 8,
                opacity: 200,
                pixels: Arc::from(vec![0x80u8; 16 * 8 * 4]),
            };
            assert!(slot.update(&dcomp, &d3d_ctx, &panel).expect("upload"));
            assert!(!slot.update(&dcomp, &d3d_ctx, &panel).expect("unchanged"));
            unsafe {
                assert!(visual_add_visual(&root, &slot.visual) >= 0);
                assert!(dcomp_commit(&dcomp) >= 0);
                assert!(visual_remove_all(&root) >= 0);
                assert!(visual_set_content(&slot.visual, None) >= 0);
                assert!(dcomp_commit(&dcomp) >= 0);
            }
        }
    }
}
