use super::timeline::Panel;
use minifb::Window;
use rendom_core::Error;

#[cfg(windows)]
pub(super) use native::Panels;

#[cfg(not(windows))]
#[derive(Default)]
pub(super) struct Panels;

#[cfg(not(windows))]
impl Panels {
    pub fn show(&mut self, _: &Window, _: &[Panel]) -> Result<(), Error> {
        Ok(())
    }
}

#[cfg(windows)]
mod native {
    use super::*;
    use rendom_core::Failure;
    use std::{ffi::c_void, ptr, sync::Arc};

    type Handle = *mut c_void;
    const WS_POPUP: u32 = 0x80000000;
    const WS_EX_TRANSPARENT: u32 = 0x20;
    const WS_EX_TOOLWINDOW: u32 = 0x80;
    const WS_EX_LAYERED: u32 = 0x80000;
    const WS_EX_NOACTIVATE: u32 = 0x08000000;
    const SW_HIDE: i32 = 0;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const ULW_ALPHA: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Blend {
        operation: u8,
        flags: u8,
        opacity: u8,
        format: u8,
    }

    #[repr(C)]
    struct BitmapInfo {
        size: u32,
        width: i32,
        height: i32,
        planes: u16,
        bits: u16,
        compression: u32,
        bytes: u32,
        ppm_x: i32,
        ppm_y: i32,
        colors: u32,
        important: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateWindowExW(
            ex_style: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: Handle,
            menu: Handle,
            module: Handle,
            param: Handle,
        ) -> Handle;
        fn DestroyWindow(window: Handle) -> i32;
        fn ClientToScreen(window: Handle, point: *mut Point) -> i32;
        fn IsIconic(window: Handle) -> i32;
        fn ShowWindow(window: Handle, action: i32) -> i32;
        fn UpdateLayeredWindow(
            window: Handle,
            screen_dc: Handle,
            position: *const Point,
            size: *const Point,
            source_dc: Handle,
            source: *const Point,
            key: u32,
            blend: *const Blend,
            flags: u32,
        ) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(dc: Handle) -> Handle;
        fn DeleteDC(dc: Handle) -> i32;
        fn CreateDIBSection(
            dc: Handle,
            info: *const BitmapInfo,
            usage: u32,
            pixels: *mut *mut u8,
            section: Handle,
            offset: u32,
        ) -> Handle;
        fn SelectObject(dc: Handle, object: Handle) -> Handle;
        fn DeleteObject(object: Handle) -> i32;
    }

    fn failure(action: &str) -> Error {
        Error::new(
            Failure::Engine,
            "play.overlay",
            format!("Could not {action}: {}", std::io::Error::last_os_error()),
            "Open the window in a Windows desktop session.",
        )
    }

    #[derive(Default)]
    pub(in crate::commands::play) struct Panels {
        surfaces: Vec<Option<Surface>>,
    }

    impl Panels {
        pub fn show(&mut self, window: &Window, panels: &[Panel]) -> Result<(), Error> {
            let hwnd = window.get_window_handle();
            unsafe {
                if IsIconic(hwnd) != 0 {
                    for surface in self.surfaces.iter_mut().flatten() {
                        surface.hide();
                    }
                    return Ok(());
                }
            }
            let mut origin = Point::default();
            if unsafe { ClientToScreen(hwnd, &mut origin) } == 0 {
                return Err(failure("locate play's client area"));
            }
            for (id, slot) in self.surfaces.iter_mut().enumerate() {
                if !panels.iter().any(|panel| panel.id == id)
                    && let Some(surface) = slot
                {
                    surface.hide();
                }
            }
            for panel in panels {
                if self.surfaces.len() <= panel.id {
                    self.surfaces.resize_with(panel.id + 1, || None);
                }
                let slot = &mut self.surfaces[panel.id];
                if slot.is_none() {
                    *slot = Some(Surface::new(hwnd)?);
                }
                slot.as_mut().expect("native panel").show(panel, origin)?;
            }
            Ok(())
        }
    }

    struct Surface {
        window: Handle,
        bitmap: Option<Bitmap>,
        location: Option<(Point, u8)>,
        pixels: Arc<[u8]>,
    }

    impl Surface {
        fn new(owner: Handle) -> Result<Self, Error> {
            let class = [83, 84, 65, 84, 73, 67, 0]; // STATIC
            let window = unsafe {
                CreateWindowExW(
                    WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE,
                    class.as_ptr(),
                    ptr::null(),
                    WS_POPUP,
                    0,
                    0,
                    0,
                    0,
                    owner,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            if window.is_null() {
                return Err(failure("create a play overlay"));
            }
            Ok(Self {
                window,
                bitmap: None,
                location: None,
                pixels: Arc::default(),
            })
        }

        fn hide(&mut self) {
            if self.location.take().is_some() {
                unsafe { ShowWindow(self.window, SW_HIDE) };
            }
        }

        fn show(&mut self, panel: &Panel, origin: Point) -> Result<(), Error> {
            let at = Point {
                x: origin.x + panel.at.0 as i32,
                y: origin.y + panel.at.1 as i32,
            };
            let size = Point {
                x: panel.width as i32,
                y: panel.height as i32,
            };
            let resized = self
                .bitmap
                .as_ref()
                .is_none_or(|bitmap| bitmap.size != size);
            let changed = resized || !Arc::ptr_eq(&self.pixels, &panel.pixels);
            if !changed && self.location == Some((at, panel.opacity)) {
                return Ok(());
            }
            if resized {
                self.bitmap = Some(Bitmap::new(size)?);
            }
            let bitmap = self.bitmap.as_ref().expect("native panel bitmap");
            if changed {
                // Both the allocation and the panel are width × height × four bytes.
                unsafe {
                    ptr::copy_nonoverlapping(
                        panel.pixels.as_ptr(),
                        bitmap.pixels,
                        panel.pixels.len(),
                    )
                };
                self.pixels = panel.pixels.clone();
            }
            let blend = Blend {
                operation: 0,
                flags: 0,
                opacity: panel.opacity,
                format: 1,
            };
            if unsafe {
                UpdateLayeredWindow(
                    self.window,
                    ptr::null_mut(),
                    &at,
                    &size,
                    bitmap.dc,
                    &Point::default(),
                    0,
                    &blend,
                    ULW_ALPHA,
                )
            } == 0
            {
                return Err(failure("update a play overlay"));
            }
            if self.location.is_none() {
                unsafe { ShowWindow(self.window, SW_SHOWNOACTIVATE) };
            }
            self.location = Some((at, panel.opacity));
            Ok(())
        }
    }

    impl Drop for Surface {
        fn drop(&mut self) {
            unsafe { DestroyWindow(self.window) };
        }
    }

    struct Bitmap {
        dc: Handle,
        object: Handle,
        previous: Handle,
        pixels: *mut u8,
        size: Point,
    }

    impl Bitmap {
        fn new(size: Point) -> Result<Self, Error> {
            let info = BitmapInfo {
                size: size_of::<BitmapInfo>() as u32,
                width: size.x,
                height: -size.y,
                planes: 1,
                bits: 32,
                compression: 0,
                bytes: 0,
                ppm_x: 0,
                ppm_y: 0,
                colors: 0,
                important: 0,
            };
            let dc = unsafe { CreateCompatibleDC(ptr::null_mut()) };
            if dc.is_null() {
                return Err(failure("allocate a play overlay context"));
            }
            let mut pixels = ptr::null_mut();
            let object = unsafe { CreateDIBSection(dc, &info, 0, &mut pixels, ptr::null_mut(), 0) };
            if object.is_null() {
                let error = failure("allocate play overlay pixels");
                unsafe { DeleteDC(dc) };
                return Err(error);
            }
            let previous = unsafe { SelectObject(dc, object) };
            Ok(Self {
                dc,
                object,
                previous,
                pixels,
                size,
            })
        }
    }

    impl Drop for Bitmap {
        fn drop(&mut self) {
            unsafe {
                SelectObject(self.dc, self.previous);
                DeleteObject(self.object);
                DeleteDC(self.dc);
            }
        }
    }
}
