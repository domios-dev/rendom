//! A command line as a person types it, and a sound to import: for the tests of the commands.

/// The words after `rendom`. What stands between quotes is one word, as in a shell.
pub fn split_cmd(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut quote = None;
    let trimmed = line.trim();
    let line = trimmed.strip_prefix("rendom").unwrap_or(trimmed);
    let mut word: Option<String> = None;
    for c in line.chars() {
        match quote {
            Some(end) if c == end => quote = None,
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            None if c == ' ' => words.extend(word.take()),
            _ => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    words
}

#[allow(dead_code)] // not every test has a voice
/// A sound of so many seconds, 8000 samples in each, 16 bits.
pub fn wav(seconds: f64) -> Vec<u8> {
    let samples = (seconds * 8000.0) as u32;
    let mut file = b"RIFF".to_vec();
    file.extend((36 + 2 * samples).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend([1u16, 1].map(u16::to_le_bytes).concat());
    file.extend([8000u32, 16000].map(u32::to_le_bytes).concat());
    file.extend([2u16, 16].map(u16::to_le_bytes).concat());
    file.extend(b"data");
    file.extend((2 * samples).to_le_bytes());
    file.extend((0..samples).flat_map(|i| ((i % 20) as i16 * 400).to_le_bytes()));
    file
}
