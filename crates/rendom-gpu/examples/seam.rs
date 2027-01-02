//! Run the backend contract on a graphics card.
//!
//! `cargo run -p rendom-gpu --example seam -- --show` includes the window cases.

use raw_window_handle::HasWindowHandle;
use rendom_gpu::backend::Backend;
use rendom_gpu::{Device, DeviceOptions, Error, Fault, Result};

#[path = "seam/frame.rs"]
mod frame;

fn main() -> Result<()> {
    let show = std::env::args().any(|arg| arg == "--show");
    let gpu = Device::new(DeviceOptions {
        present: show,
        ..DeviceOptions::default()
    })?;
    #[cfg(windows)]
    let window = if show {
        Some(win::Window::open()?)
    } else {
        None
    };
    #[cfg(windows)]
    let mut screen = window
        .as_ref()
        .map(|w| gpu.screen(w, (frame::SIZE[0], frame::SIZE[1])))
        .transpose()?;
    #[cfg(not(windows))]
    let mut screen = None;

    frame::frame(
        &gpu,
        screen.as_mut(),
        |_, _| {},
        |bytes| {
            assert!(bytes.chunks_exact(4).all(|pixel| pixel == [0, 255, 0, 255]));
        },
    )?;
    println!("Direct show, abandoned encoders, and both receipt-free readbacks passed");

    if let Some(screen) = &mut screen {
        let size = frame::SIZE;
        gpu.inject(Fault::RefuseSwapchainAfterSemaphore);
        assert_eq!(
            screen.resize(size[0], size[1]).unwrap_err().code,
            "gpu.out_of_memory"
        );
        assert_eq!(screen.image_count(), 0);
        assert!(screen.resize(size[0], size[1])?);
        gpu.check()?;
        gpu.inject(Fault::LoseDeviceAtResize);
        assert_eq!(
            screen.resize(size[0], size[1]).unwrap_err().code,
            "gpu.device_lost"
        );
        assert!(gpu.complaints().is_empty());
    } else {
        gpu.check()?;
    }
    Ok(())
}

#[cfg(windows)]
mod win {
    use super::*;
    use raw_window_handle::{HandleError, RawWindowHandle, Win32WindowHandle, WindowHandle};
    use std::{num::NonZeroIsize, ptr};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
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
            width: i32,
            height: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            parameter: *const (),
        ) -> isize;
        fn DestroyWindow(window: isize) -> i32;
    }

    pub struct Window {
        handle: NonZeroIsize,
        instance: NonZeroIsize,
    }

    impl Window {
        pub fn open() -> Result<Self> {
            let class = "STATIC\0".encode_utf16().collect::<Vec<_>>();
            let title = "RENDOM graphics seam\0".encode_utf16().collect::<Vec<_>>();
            let instance = NonZeroIsize::new(unsafe { GetModuleHandleW(ptr::null()) })
                .expect("the running program has a module handle");
            let window = unsafe {
                CreateWindowExW(
                    0,
                    class.as_ptr(),
                    title.as_ptr(),
                    0x10cf0000,
                    100,
                    100,
                    160,
                    160,
                    0,
                    0,
                    instance.get(),
                    ptr::null(),
                )
            };
            let handle = NonZeroIsize::new(window).ok_or_else(|| {
                Error::new(
                    "seam.window",
                    std::io::Error::last_os_error().to_string(),
                    "Run the example on the Windows desktop.",
                )
            })?;
            Ok(Self { handle, instance })
        }
    }

    impl HasWindowHandle for Window {
        fn window_handle(&self) -> std::result::Result<WindowHandle<'_>, HandleError> {
            let mut handle = Win32WindowHandle::new(self.handle);
            handle.hinstance = Some(self.instance);
            let raw = RawWindowHandle::Win32(handle);
            // SAFETY: this window stays open until the owner is dropped.
            Ok(unsafe { WindowHandle::borrow_raw(raw) })
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            unsafe { DestroyWindow(self.handle.get()) };
        }
    }
}
