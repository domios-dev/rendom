//! A file held by another program for a moment, or for good.
#![cfg(windows)]

use rendom_files::{replace, replace_within};
use std::fs::{self, File, OpenOptions};
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

/// Opens a file so that nobody else may delete or rename it.
fn hold(path: &Path) -> File {
    OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(path)
        .unwrap()
}

#[test]
fn a_short_hold_on_either_file_is_waited_for() {
    for held in ["old", "new"] {
        let dir = tempfile::tempdir().unwrap();
        let (new, old) = (dir.path().join("new"), dir.path().join("old"));
        fs::write(&new, "2").unwrap();
        fs::write(&old, "1").unwrap();
        let file = hold(&dir.path().join(held));
        let release = thread::spawn(move || {
            thread::sleep(Duration::from_millis(150));
            drop(file);
        });
        replace(&new, &old).unwrap();
        release.join().unwrap();
        assert_eq!(fs::read_to_string(&old).unwrap(), "2");
        assert!(!new.exists());
    }
}

#[test]
fn a_hold_for_good_ends_with_an_error_and_both_files_stay() {
    let dir = tempfile::tempdir().unwrap();
    let (new, old) = (dir.path().join("new"), dir.path().join("old"));
    fs::write(&new, "2").unwrap();
    fs::write(&old, "1").unwrap();
    let _file = hold(&old);
    let start = Instant::now();
    assert!(replace_within(&new, &old, Duration::from_millis(200)).is_err());
    assert!(start.elapsed() >= Duration::from_millis(200));
    assert_eq!(fs::read_to_string(&new).unwrap(), "2");
    assert_eq!(fs::read_to_string(&old).unwrap(), "1");
}

#[test]
fn a_mistake_is_reported_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let new = dir.path().join("new");
    let start = Instant::now();
    assert!(
        replace(&new, &dir.path().join("old")).is_err(),
        "nothing to move"
    );
    fs::write(&new, "2").unwrap();
    assert!(replace(&new, dir.path()).is_err(), "the target is a folder");
    assert!(start.elapsed() < Duration::from_millis(500));
}
