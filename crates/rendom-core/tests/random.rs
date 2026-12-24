//! The random numbers against stored values. The values were printed by `slang/random.slang`
//! in Slang's own interpreter, so they hold both languages together. If one changes, every
//! picture changes.

use rendom_core::math::add;
use rendom_core::piece::pattern_offset;
use rendom_core::random::{of_element, of_sample, unit};
use rendom_core::time::{FrameRate, Tick, sample_tick};

#[test]
fn stored_values() {
    assert_eq!(of_sample(11, 0, [0, 0], 0, 0), 99008107);
    assert_eq!(of_sample(11, 1008, [539, 959], 7, 4), 620113812);
    assert_eq!(
        of_sample(0x0123_4567_89ab_cdef, 96, [1079, 1919], 63, 5),
        146671361
    );
    assert_eq!(of_element(1234, 2), 297424589);
}

#[test]
fn every_input_counts_and_values_are_even() {
    let first = of_sample(11, 1, [2, 3], 4, 5);
    for other in [
        of_sample(12, 1, [2, 3], 4, 5),
        of_sample(11 + (1 << 32), 1, [2, 3], 4, 5),
        of_sample(11, 2, [2, 3], 4, 5),
        of_sample(11, 1, [3, 3], 4, 5),
        of_sample(11, 1, [2, 4], 4, 5),
        of_sample(11, 1, [3, 2], 4, 5),
        of_sample(11, 1, [2, 3], 5, 5),
        of_sample(11, 1, [2, 3], 4, 6),
    ] {
        assert_ne!(first, other);
    }
    let mut tenths = [0; 10];
    for x in 0..100_000 {
        let value = unit(of_sample(11, 0, [x % 1080, x / 1080], 0, 0));
        assert!((0.0..1.0).contains(&value));
        tenths[(value * 10.0) as usize] += 1;
    }
    assert!(
        tenths.iter().all(|n| (9_600..10_400).contains(n)),
        "{tenths:?}"
    );
    assert!(unit(u32::MAX) < 1.0);
    assert_ne!(pattern_offset(1), pattern_offset(2));
    assert_eq!(add(pattern_offset(1), [0.0; 3]), pattern_offset(1));
}

#[test]
fn a_draft_uses_the_first_samples_of_the_final() {
    let rate = FrameRate::new(24, 1).unwrap();
    let (open, length) = (rate.frame_to_tick(96), rate.shutter(96, 0.5));
    assert_eq!((open, length), (Tick(192_000), Tick(1000)));
    let final_ticks: Vec<_> = (0..64)
        .map(|i| sample_tick(open, length, i).0 - open.0)
        .collect();
    assert_eq!(final_ticks[..8], [0, 500, 250, 750, 125, 625, 375, 875]);
    assert!(final_ticks.iter().all(|t| (0..1000).contains(t)));
    assert_eq!(sample_tick(open, Tick(0), 5), open);
}
