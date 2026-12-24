use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
use rendom_sheet::{CompareOptions, compare_frames, compare_images};

fn make_f32_image(w: u32, h: u32) -> Image {
    let data: Vec<f32> = (0..(w * h * 3) as usize)
        .map(|i| ((i % 19) as f32 / 19.0) * 0.6 + 0.2)
        .collect();
    Image::from_f32(
        Extent2D::new(w, h).unwrap(),
        PixelFormat::Rgb32F,
        ColorSpace::LinearSrgb,
        data,
    )
    .unwrap()
}

#[test]
fn finding_7_compare_images_and_frames_fail_on_single_nan() {
    let clean = make_f32_image(64, 64);
    let mut with_nan = clean.clone();
    with_nan.pixels_mut().as_f32_mut().unwrap()[12] = f32::NAN;

    assert!(
        compare_images(&with_nan, &clean, None, &CompareOptions::default()).is_err(),
        "compare_images must fail when image A has a NaN"
    );
    assert!(
        compare_images(&clean, &with_nan, None, &CompareOptions::default()).is_err(),
        "compare_images must fail when image B has a NaN"
    );

    let fa = Frame::from_color(FrameMetadata::new(0), with_nan).unwrap();
    let fb = Frame::from_color(FrameMetadata::new(0), clean).unwrap();
    assert!(
        compare_frames(&fa, &fb, None, &CompareOptions::default()).is_err(),
        "compare_frames must fail when a frame has a NaN"
    );
}

#[test]
fn finding_13_compare_panel_max_width_120_to_239_does_not_panic() {
    let clean = make_f32_image(64, 64);
    for w in [120u32, 180, 200, 239] {
        let opts = CompareOptions {
            panel_max_width: w,
            ..Default::default()
        };
        let res = compare_images(&clean, &clean, None, &opts);
        match res {
            Ok(cmp) => {
                assert!(cmp.image.width() > 0 && cmp.image.height() > 0);
            }
            Err(err) => {
                assert_eq!(err.code, "sheet.invalid_option");
                assert!(!err.next.is_empty());
            }
        }
    }
    let ok = compare_images(
        &clean,
        &clean,
        None,
        &CompareOptions {
            panel_max_width: 240,
            ..Default::default()
        },
    );
    assert!(ok.is_ok());
}
