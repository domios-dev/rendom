//! The module `names` of a film's shader, and the numbers behind it.
//!
//! A shader finds in it only what its own text speaks of, and the text of the module stays the same whatever else the
//! scene holds: another object, track or value compiles nothing anew.
//!
//! **Places.** `VALUE_WALK` is not where the track `walk` lies: tracks come and go, and their places with them. It is a
//! number that follows from the text of the shader alone: which of its words this is, and the middle of a million. The
//! buffer begins with one number for each word, where its track lies now, and `filmValue` adds what the film has added.
//! Behind that stand all tracks once, in the order of their names: films write a whole figure into tracks and read
//! `filmValue(VALUE_AAF0000 + 96 * i + j)`.
//!
//! **Doubt.** A text may do more with places than add to one: compare two, or build a name out of pieces (`##`). Then it
//! gets all names, and the places stand close together as before; such a shader compiles anew when tracks come or go.

use crate::error::refused;
use crate::values::{COPY_ROWS, buffer_name, known, slang, word};
use rendom_core::{Digest, Error, Name};
use rendom_look::Module;
use rendom_scene::{FrameState, Look, MOST_BANDS, Scene};
use rendom_shader::read_file;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// Bits of a place that count from the track of its word, half of them backwards.
const STEP_BITS: u32 = 20;
/// Words that have room in the bits above.
const MOST_WORDS: usize = 1 << (u32::BITS - STEP_BITS);

/// The function that gives one of the [`rendom_scene::BANDS`] of a look by the light, and the word of that value.
const BAND: &str = "filmBand";
const BANDS_WORD: &str = "LOOK_BANDS";

/// What the text of a shader and of all it includes speaks of.
#[derive(Debug, Default, Clone)]
struct Spoken {
    words: BTreeSet<String>,
    /// A name may be meant that does not stand there.
    all: bool,
    /// Two places are, or may be, set against each other.
    relates: bool,
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

struct CachedTracks {
    id: u64,
    keys: Vec<Name>,
    by_word: HashMap<String, usize>,
    duplicate: Option<String>,
}

static TRACK_INDEX_CACHE: Mutex<Option<Arc<CachedTracks>>> = Mutex::new(None);

fn track_index_of(scene: &Scene) -> Arc<CachedTracks> {
    {
        let guard = TRACK_INDEX_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.as_ref()
            && cached.keys.len() == scene.tracks.len()
            && cached.keys.iter().zip(scene.tracks.keys()).all(|(a, b)| a == b)
        {
            return cached.clone();
        }
    }
    let mut keys = Vec::with_capacity(scene.tracks.len());
    let mut by_word = HashMap::with_capacity(scene.tracks.len());
    let mut duplicate = None;
    for (i, name) in scene.tracks.keys().enumerate() {
        keys.push(name.clone());
        let w = track_word(name);
        if by_word.insert(w.clone(), i).is_some() && duplicate.is_none() {
            duplicate = Some(w);
        }
    }
    let built = Arc::new(CachedTracks {
        id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
        keys,
        by_word,
        duplicate,
    });
    *TRACK_INDEX_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some(built.clone());
    built
}

struct SceneOpenCache {
    scene_ptr: usize,
    tracks: Arc<CachedTracks>,
    objects: Vec<(Name, u32)>,
    known: Option<Vec<(Name, rendom_core::attribute::Kind)>>,
    copy_bits: u32,
}

thread_local! {
    static SCENE_OPEN: RefCell<Option<SceneOpenCache>> = const { RefCell::new(None) };
}

/// Scoped guard that deduplicates `track_index_of`, `known(scene)`, and `objects` signature
/// across the 20+ `names_of` calls inside a single `Full::with_cache` open on one immutable `&Scene`.
pub(crate) struct SceneNamesGuard<'a> {
    _marker: std::marker::PhantomData<&'a Scene>,
    active: bool,
}

impl<'a> SceneNamesGuard<'a> {
    pub(crate) fn begin(scene: &'a Scene) -> Self {
        let already = SCENE_OPEN.with(|cell| cell.borrow().is_some());
        if already {
            return Self {
                _marker: std::marker::PhantomData,
                active: false,
            };
        }
        let tracks = track_index_of(scene);
        let objects = scene.objects.iter().map(|o| (o.name.clone(), o.id().0)).collect();
        let copy_bits = scene.copy_bits();
        SCENE_OPEN.with(|cell| {
            *cell.borrow_mut() = Some(SceneOpenCache {
                scene_ptr: std::ptr::from_ref(scene) as usize,
                tracks,
                objects,
                known: None,
                copy_bits,
            });
        });
        Self {
            _marker: std::marker::PhantomData,
            active: true,
        }
    }
}

impl Drop for SceneNamesGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            SCENE_OPEN.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }
}

struct CachedSpoken {
    id: u64,
    files: Vec<PathBuf>,
    folder: PathBuf,
    deps: Vec<(PathBuf, Option<(SystemTime, u64)>, Digest)>,
    spoken: Arc<Spoken>,
}

static SPOKEN_CACHE: Mutex<Vec<CachedSpoken>> = Mutex::new(Vec::new());
const MAX_SPOKEN_CACHE: usize = 64;

#[derive(PartialEq, Eq)]
struct ModuleCacheKey {
    spoken_id: u64,
    tracks_id: u64,
    copy_bits: u32,
    objects: Vec<(Name, u32)>,
    look: Option<(bool, bool, Vec<(Name, usize)>)>,
    known: Vec<(Name, rendom_core::attribute::Kind)>,
}

struct CachedModule {
    key: ModuleCacheKey,
    module: Module,
}

static MODULE_CACHE: Mutex<Vec<CachedModule>> = Mutex::new(Vec::new());
const MAX_MODULE_CACHE: usize = 64;

/// The text without comments; what stood there is a blank.
fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('/') {
        let (before, from) = rest.split_at(at);
        out += before;
        rest = if from.starts_with("//") {
            &from[from.find('\n').unwrap_or(from.len())..]
        } else if from.starts_with("/*") {
            out.push(' ');
            from.find("*/").map_or("", |end| &from[end + 2..])
        } else {
            out.push('/');
            &from[1..]
        };
    }
    out + rest
}

/// What a line takes in: `None` if nothing, `Some(None)` if nobody can tell from the line alone.
fn taken(line: &str) -> Option<Option<String>> {
    let line = line.trim();
    if let Some(what) = line.strip_prefix('#').map(str::trim_start).and_then(|line| line.strip_prefix("include")) {
        let what = what.trim();
        let inside = what.strip_prefix('"').and_then(|what| what.split_once('"'));
        let inside = inside.or_else(|| what.strip_prefix('<').and_then(|what| what.split_once('>')));
        return Some(inside.map(|(file, _)| file.to_owned()));
    }
    let what = ["import", "__exported import", "__include"].into_iter().find_map(|word| line.strip_prefix(word))?;
    let what = what.strip_prefix(char::is_whitespace)?.split(';').next().unwrap_or_default().trim();
    let file = match what.strip_prefix('"') {
        Some(file) => file.trim_end_matches('"').to_owned(),
        None => what.replace('.', "/").replace('_', "-"),
    };
    Some(Some(if file.ends_with(".slang") { file } else { format!("{file}.slang") }))
}

/// Folders of the engine in which its modules lie.
const ENGINE: [&str; 8] = [
    "<rendom>",
    "<rendom>/core",
    "<rendom>/look",
    "<rendom>/look/styles",
    "<rendom>/motion",
    "<rendom>/geometry",
    "<rendom>/render",
    "<rendom>/shader",
];

fn file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

impl Spoken {
    /// Reads the files and all they take in, reusing the cached scan when all visited files match by stamp/digest.
    fn of(files: &[&Path], folder: &Path) -> (u64, Arc<Self>) {
        let file_keys: Vec<PathBuf> = files.iter().map(|p| p.to_path_buf()).collect();
        let cached_candidate = {
            let guard = SPOKEN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .find(|c| c.files == file_keys && c.folder == folder)
                .map(|c| (c.id, c.deps.clone(), c.spoken.clone()))
        };
        if let Some((id, deps, spoken)) = cached_candidate {
            let fresh = deps.iter().all(|(p, saved_stamp, saved_digest)| {
                if let (Some(expected), Some(now)) = (*saved_stamp, file_stamp(p))
                    && expected == now
                {
                    return true;
                }
                read_file(p).is_some_and(|b| Digest::of(&b) == *saved_digest)
            });
            if fresh {
                return (id, spoken);
            }
        }
        let (spoken, deps) = Self::scan(files, folder);
        let id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        let spoken = Arc::new(spoken);
        let mut guard = SPOKEN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|c| !(c.files == file_keys && c.folder == folder));
        while guard.len() >= MAX_SPOKEN_CACHE {
            guard.remove(0);
        }
        guard.push(CachedSpoken {
            id,
            files: file_keys,
            folder: folder.to_path_buf(),
            deps,
            spoken: spoken.clone(),
        });
        (id, spoken)
    }

    /// Reads the files and all they take in. `folder` is that of the film.
    fn scan(files: &[&Path], folder: &Path) -> (Self, Vec<(PathBuf, Option<(SystemTime, u64)>, Digest)>) {
        let mut spoken = Self::default();
        let mut deps = Vec::new();
        let mut open: Vec<PathBuf> = files.iter().map(|file| file.to_path_buf()).collect();
        let mut seen = BTreeSet::new();
        let beside: Vec<&Path> = files.iter().filter_map(|file| file.parent()).collect();
        while let Some(path) = open.pop() {
            if !seen.insert(path.clone()) {
                continue;
            }
            // a file that is not there is an error of the compiler, which names it better
            let Some(bytes) = read_file(&path) else {
                continue;
            };
            deps.push((path.clone(), file_stamp(&path), Digest::of(&bytes)));
            let text = without_comments(&String::from_utf8_lossy(&bytes));
            spoken.take(&text);
            for line in text.lines() {
                let Some(what) = taken(line) else { continue };
                let Some(what) = what else {
                    spoken.all = true;
                    continue;
                };
                if ["names.slang", "look_params.slang"].contains(&what.as_str()) {
                    continue;
                }
                let own = path.parent().unwrap_or(folder);
                // Slang writes a module `lamp_posts` as `lamp-posts.slang` or as it is
                let ways = [what.clone(), what.replace('-', "_")];
                let near = [own].into_iter().chain(beside.iter().copied()).chain([folder]);
                let mut near = near.flat_map(|dir| ways.iter().map(|way| dir.join(way)));
                let found: Option<PathBuf> = near.find(|path| read_file(path).is_some());
                match found {
                    Some(path) => open.push(path),
                    // the engine's own files speak of no name of a film, except its styles, which are found above
                    None => {
                        let mut engine = ENGINE.iter().flat_map(|dir| ways.iter().map(move |way| format!("{dir}/{way}")));
                        let known = engine.any(|path| read_file(path).is_some());
                        spoken.all |= !known && !what.starts_with("rendom/");
                    }
                }
            }
        }
        (spoken, deps)
    }

    /// The words of a text without comments.
    fn take(&mut self, text: &str) {
        self.all |= text.contains("##");
        let part = |c: char| c.is_alphanumeric() || c == '_';
        let mut at = 0;
        while let Some(start) = text[at..].find(part).map(|start| at + start) {
            let end = text[start..].find(|c| !part(c)).map_or(text.len(), |len| start + len);
            let word = &text[start..end];
            if ["OBJECT_", "VALUE_", "LOOK_", "piece_"].iter().any(|kind| word.starts_with(kind)) {
                self.words.insert(word.to_owned());
                if word.starts_with("VALUE_") || word.starts_with("LOOK_") {
                    self.relates |= !stands_alone(&text[..start], &text[end..]);
                }
            }
            // the function reads the value of this name
            if word == BAND {
                self.words.insert(BANDS_WORD.to_owned());
            }
            if matches!(word, "film_distance" | "fieldAt" | "film_field") {
                self.words.insert(word.to_owned());
            }
            at = end;
        }
    }

    fn speaks_of(&self, word: &str) -> bool {
        self.all || self.words.contains(word)
    }

    /// The names of a kind, by the text alone: whether the scene has them does not matter.
    fn of_kind(&self, kind: &str) -> Vec<String> {
        let own = self.words.iter().filter(|word| word.starts_with(kind));
        own.cloned().collect()
    }
}

/// Whether a surface's source or its local dependencies refer to the shared distance field.
pub fn surface_reads_distance(file: &Path, folder: &Path) -> bool {
    let (_, spoken) = Spoken::of(&[file], folder);
    ["film_distance", "fieldAt", "film_field"].iter().any(|name| spoken.words.contains(*name))
}

/// Is a place the first thing in the brackets of a call, and is nothing done with it but adding? `filmValue(VALUE_A)` and
/// `f(VALUE_A + 3 * i)`: then no second name can be set against it there.
fn stands_alone(before: &str, after: &str) -> bool {
    let Some(before) = before.trim_end().strip_suffix('(') else {
        return false;
    };
    let before = before.trim_end();
    let from = before.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |at| {
        at + before[at..].chars().next().map_or(1, char::len_utf8)
    });
    let call = &before[from..];
    let casts = ["", "int", "uint", "float", "if", "while", "for", "return", "switch", "int64_t", "uint64_t", "asfloat", "asint", "asuint"];
    let after = after.trim_start();
    !casts.contains(&call) && (after.starts_with(')') || (after.starts_with('+') && !after.starts_with("++")))
}

/// How the shader calls the places of its words.
#[derive(Debug, Clone)]
enum Order {
    /// By the places themselves, first the tracks, then the values of the look.
    Close,
    /// By the number of the word in this list, see the head of this file.
    Words(Vec<String>),
}

impl Order {
    fn new(spoken: &Spoken) -> Self {
        let words = [spoken.of_kind("VALUE_"), spoken.of_kind("LOOK_")].concat();
        match spoken.all || spoken.relates || words.len() > MOST_WORDS {
            true => Self::Close,
            false => Self::Words(words),
        }
    }

    /// What the shader calls the place, if its text speaks of the word.
    fn place(&self, word: &str, place: usize) -> Option<usize> {
        match self {
            Self::Close => Some(place),
            Self::Words(words) => {
                let number = words.iter().position(|own| own == word)?;
                Some((number << STEP_BITS) + (1 << (STEP_BITS - 1)))
            }
        }
    }

    /// Finds the number behind a place.
    fn functions(&self) -> String {
        let find = match self {
            Self::Close => "return place;".to_owned(),
            Self::Words(_) => format!(
                "return uint(film_values[place >> {STEP_BITS}]) + (place & {:#x}u) - {:#x}u;",
                (1 << STEP_BITS) - 1,
                1 << (STEP_BITS - 1)
            ),
        };
        format!(
            "public StructuredBuffer<float> film_values;\n\
             uint filmPlace(uint place) {{ {find} }}\n\
             public float filmValue(uint place) {{ return film_values[filmPlace(place)]; }}\n\
             public float3 filmValue3(uint place)\n\
             {{ uint at = filmPlace(place); return float3(film_values[at], film_values[at + 1], film_values[at + 2]); }}\n"
        )
    }
}

fn track_word(name: &Name) -> String {
    format!("VALUE_{}", name.in_shader())
}

fn look_word(name: &Name) -> String {
    format!("LOOK_{}", name.in_shader())
}

/// The module `names` for one file of the film, and for one look: ids of the objects, and places in the buffer
/// `film_values`. The values of `look` are there only in the pass of this look, and so are the functions for the values of
/// its pieces: `piece_heat(hit)`. `folder` is that of the film.
pub fn names(scene: &Scene, look: Option<&Look>, file: &Path, folder: &Path) -> Result<Module, Error> {
    names_of(scene, look, &[file], folder)
}

/// The same for a shader that takes in several files of the film.
pub fn names_of(scene: &Scene, look: Option<&Look>, files: &[&Path], folder: &Path) -> Result<Module, Error> {
    let (spoken_id, spoken) = Spoken::of(files, folder);
    let has_surface = look.is_some_and(|l| l.surface.is_some());
    let scene_ptr = std::ptr::from_ref(scene) as usize;
    let (tracks, objects, copy_bits, known_cols) = SCENE_OPEN.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if let Some(open) = borrow.as_mut()
            && open.scene_ptr == scene_ptr
        {
            let known_cols = if has_surface {
                open.known
                    .get_or_insert_with(|| known(scene).into_iter().collect())
                    .clone()
            } else {
                Vec::new()
            };
            return (open.tracks.clone(), open.objects.clone(), open.copy_bits, known_cols);
        }
        drop(borrow);
        let tracks = track_index_of(scene);
        let objects = scene.objects.iter().map(|o| (o.name.clone(), o.id().0)).collect();
        let copy_bits = scene.copy_bits();
        let known_cols = if has_surface {
            known(scene).into_iter().collect()
        } else {
            Vec::new()
        };
        (tracks, objects, copy_bits, known_cols)
    });
    if let Some(dup) = &tracks.duplicate {
        return Err(refused(
            "render.name_twice",
            format!("two names become {dup} in shaders"),
            "rename one of them; a dot and an underscore look the same there",
        ));
    }
    // Sibling looks sharing one `.slang` file get identical `names.slang` text (one compiled
    // pipeline) even when some looks omit optional keys; omitted keys read as 0.0 at runtime.
    let mut shared: BTreeMap<Name, usize> = BTreeMap::new();
    let mut any_bands = false;
    if let Some(look) = look {
        let same_surface = |other: &Look| look.surface.is_some() && other.surface == look.surface;
        let siblings = scene
            .looks
            .values()
            .filter(|other| same_surface(other))
            .chain(std::iter::once(look));
        for other in siblings {
            any_bands |= other.bands().is_some();
            for (name, numbers) in &other.values {
                let len = shared.entry(name.clone()).or_insert(0);
                *len = (*len).max(numbers.len());
            }
        }
    }
    let module_key = ModuleCacheKey {
        spoken_id,
        tracks_id: tracks.id,
        copy_bits,
        objects,
        look: look.map(|_| {
            (
                has_surface,
                any_bands,
                shared.iter().map(|(n, &len)| (n.clone(), len)).collect(),
            )
        }),
        known: known_cols.clone(),
    };
    {
        let guard = MODULE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.iter().find(|c| c.key == module_key) {
            return Ok(hit.module.clone());
        }
    }
    let mut lines = BTreeMap::new();
    let mut all = BTreeSet::new();
    let mut add = |word: String, value: Option<String>| {
        if !all.insert(word.clone()) {
            return Err(refused(
                "render.name_twice",
                format!("two names become {word} in shaders"),
                "rename one of them; a dot and an underscore look the same there",
            ));
        }
        if let Some(value) = value.filter(|_| spoken.speaks_of(&word)) {
            lines.insert(word, value);
        }
        Ok(())
    };
    for object in &scene.objects {
        let w = format!("OBJECT_{}", object.name.in_shader());
        if tracks.by_word.contains_key(&w) {
            return Err(refused(
                "render.name_twice",
                format!("two names become {w} in shaders"),
                "rename one of them; a dot and an underscore look the same there",
            ));
        }
        add(w, Some(format!("{:#010x}", object.id().0)))?;
    }
    let order = Order::new(&spoken);
    let mut close = scene.tracks.len();
    for (name, &len) in &shared {
        let word = look_word(name);
        if tracks.by_word.contains_key(&word) {
            return Err(refused(
                "render.name_twice",
                format!("two names become {word} in shaders"),
                "rename one of them; a dot and an underscore look the same there",
            ));
        }
        let place = order.place(&word, close).map(|place| place.to_string());
        add(word, place)?;
        close += len;
    }
    drop(add);
    // where the words lie among the tracks; the state of every moment has the same tracks
    let mut at = BTreeMap::new();
    if spoken.all {
        for (word, &i) in &tracks.by_word {
            if let Some(place) = order.place(word, i) {
                at.insert(word.clone(), i);
                lines.insert(word.clone(), place.to_string());
            }
        }
    } else {
        for word in spoken.of_kind("VALUE_") {
            if let Some(&i) = tracks.by_word.get(&word)
                && let Some(place) = order.place(&word, i)
            {
                at.insert(word.clone(), i);
                lines.insert(word, place.to_string());
            }
        }
    }
    let mut text = String::from("module names;\n");
    let mut own = BTreeMap::new();
    // the last pass of a film asks for names as well, but it has no hit
    if has_surface {
        for (name, kind) in known_cols {
            if let Some(other) = own.insert(word(&name), (name.clone(), kind)) {
                return Err(refused(
                    "render.name_twice",
                    format!(
                        "\"{}\" and \"{name}\" of the pieces become one name in shaders",
                        other.0
                    ),
                    "rename one of the two columns; a dot and an underscore look the same there",
                ));
            }
        }
        own.retain(|short, _| spoken.speaks_of(&format!("piece_{short}")));
    }
    if !own.is_empty() {
        text += "import hit;\n";
    }
    // the value of a body in a copy is that of the copy
    let row = match scene.copy_bits() {
        0 => "hit.row".to_owned(),
        // passes without such functions do not get the table either
        _ if own.is_empty() => String::new(),
        bits => {
            text += &format!("public StructuredBuffer<uint> {COPY_ROWS};\n");
            format!("hit.row >> 31 != 0 ? {COPY_ROWS}[(hit.row & 0x7fffffffu) >> {bits}] : hit.row")
        }
    };
    for (short, (name, kind)) in own {
        let (kind, buffer) = (slang(kind), buffer_name(&name));
        text += &format!(
            "public StructuredBuffer<{kind}> {buffer};\npublic {kind} piece_{short}(Hit hit)\n\
             {{ if (hit.row == NO_PIECE) return {kind}(0); return {buffer}[{row}]; }}\n"
        );
    }
    for (word, value) in lines {
        text += &format!("public static const uint {word} = {value};\n");
    }
    text += &order.functions();
    if any_bands && spoken.speaks_of(BANDS_WORD) {
        text += &format!(
            "public float3 {BAND}(float light)\n{{ uint at = 0; for (uint i = 1; i < {MOST_BANDS}; i++) \
             if (light >= filmValue({BANDS_WORD} + 4 * i + 3)) at = 4 * i; return filmValue3({BANDS_WORD} + at); }}\n"
        );
    }
    let tracks: Vec<_> = scene.tracks.keys().cloned().collect();
    let numbers = move |state: &FrameState, look: Option<&Look>| {
        let append_tracks = |numbers: &mut Vec<f32>| {
            if state.values.len() == tracks.len() {
                numbers.extend(state.values.values().copied());
            } else {
                numbers.extend(tracks.iter().map(|name| state.values[name]));
            }
        };
        let values = look.map(|look| &look.values);
        let mut all = Vec::new();
        match &order {
            Order::Words(words) => {
                let mut own = BTreeMap::new();
                let mut body = Vec::new();
                append_tracks(&mut body);
                if let Some(values) = values {
                    for (name, numbers) in values {
                        own.insert(look_word(name), body.len());
                        body.extend(numbers);
                    }
                }
                let mut missing_bands = false;
                let mut zero_pad = 0usize;
                for (name, &len) in &shared {
                    let word = look_word(name);
                    if words.contains(&word) && !own.contains_key(&word) {
                        if any_bands && word == BANDS_WORD {
                            missing_bands = true;
                        } else {
                            // At least 4 floats so `filmValue3(LOOK_X)` never reads past the buffer.
                            zero_pad = zero_pad.max(len.max(4));
                        }
                    }
                }
                if missing_bands {
                    let start = body.len();
                    own.insert(BANDS_WORD.to_owned(), start);
                    body.extend([0.0, 0.0, 0.0, 0.0]);
                    for _ in 1..MOST_BANDS {
                        body.extend([0.0, 0.0, 0.0, 2.0]);
                    }
                }
                if zero_pad > 0 {
                    let zero_start = body.len();
                    body.resize(zero_start + zero_pad, 0.0);
                    for name in shared.keys() {
                        let word = look_word(name);
                        if words.contains(&word) && !own.contains_key(&word) {
                            own.insert(word, zero_start);
                        }
                    }
                }
                // a word that the scene does not have is an error of the compiler
                let place = |word: &String| at.get(word).or_else(|| own.get(word)).copied().unwrap_or(0);
                all.extend(words.iter().map(|word| (words.len() + place(word)) as f32));
                all.extend(body);
            }
            Order::Close => {
                append_tracks(&mut all);
                for (name, &len) in &shared {
                    match values.and_then(|v| v.get(name)) {
                        Some(numbers) => {
                            all.extend(numbers);
                            if numbers.len() < len {
                                all.resize(all.len() + (len - numbers.len()), 0.0);
                            }
                        }
                        None if any_bands
                            && name.as_str() == rendom_scene::BANDS
                            && len == 4 * MOST_BANDS =>
                        {
                            all.extend([0.0, 0.0, 0.0, 0.0]);
                            for _ in 1..MOST_BANDS {
                                all.extend([0.0, 0.0, 0.0, 2.0]);
                            }
                        }
                        None => all.resize(all.len() + len, 0.0),
                    }
                }
            }
        }
        // a buffer cannot be empty
        if all.is_empty() {
            all.push(0.0);
        }
        all
    };
    let module = Module {
        text: Arc::from(text),
        numbers: Arc::new(numbers),
    };
    {
        let mut guard = MODULE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        while guard.len() >= MAX_MODULE_CACHE {
            guard.remove(0);
        }
        guard.push(CachedModule {
            key: module_key,
            module: module.clone(),
        });
    }
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{Strikes, Tick};
    use rendom_scene::state_at;
    use serde_json::{Value, json};

    /// Twelve tracks `a00` to `a11` and three others; the value of each is its place among them, from 0.
    fn scene() -> Value {
        let track = |n: usize| (format!("a{n:02}"), json!([{"at": 0, "value": n}]));
        let mut tracks: serde_json::Map<String, Value> = (0..12).map(track).collect();
        for (n, name) in ["glow", "sway", "walk"].iter().enumerate() {
            tracks.insert((*name).into(), json!([{"at": 0, "value": 12 + n}]));
        }
        json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "looks": {"own": {"kind": "material.film", "surface": "own.slang", "values": {"colour": [100, 101, 102], "deep": 103, "width": [104]}}},
            "objects": [{"name": "ball", "class": "free", "size": [1, 1, 1], "size_reason": "t", "at": [0, 0, 1], "look": "own"}],
            "tracks": tracks,
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -6, 1], "target": [0, 0, 1], "vfov": 30}]}]})
    }

    struct Folder(PathBuf);
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn folder(name: &str, files: &[(&str, &str)]) -> Folder {
        let folder = std::env::temp_dir().join(format!("rendom_names_{name}_{}", std::process::id()));
        std::fs::create_dir_all(folder.join("lib")).unwrap();
        for (file, text) in files {
            std::fs::write(folder.join(file), text).unwrap();
        }
        Folder(folder)
    }

    /// The text of the module and its numbers at 0 s.
    fn made(scene: &Value, folder: &Folder) -> (String, Vec<f32>) {
        let scene = Scene::read("t.json", &scene.to_string()).unwrap();
        let look = scene.looks.values().next();
        let own = names(&scene, look, &folder.0.join("own.slang"), &folder.0).unwrap();
        let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
        (own.text.to_string(), (own.numbers)(&state, look))
    }

    fn place(text: &str, word: &str) -> usize {
        let line = text.lines().find_map(|line| line.strip_prefix(&format!("public static const uint {word} = ")));
        line.unwrap_or_else(|| panic!("no {word} in {text}")).trim_end_matches(';').parse().unwrap()
    }

    /// The number that the shader reads for `word + step`.
    fn read(text: &str, numbers: &[f32], word: &str, step: i32) -> f32 {
        let place = (place(text, word) as i64 + i64::from(step)) as usize;
        let step = (place & 0xf_ffff) as i64 - 0x8_0000;
        numbers[(numbers[place >> 20] as i64 + step) as usize]
    }

    const OWN: &str = "import film; import hit;\nimport names;\n#include \"lib/figure.slang\"\n// OBJECT_LAMP is only spoken of\n\
        uint me() { return OBJECT_BALL; }\nfloat3 c() { return filmValue3(LOOK_COLOUR) * filmValue(LOOK_WIDTH) * filmValue( VALUE_WALK ); }\n";
    const FIGURE: &str = "#define JOINT(i, j) filmValue(VALUE_A03 + 4 * (i) + (j))\n";

    #[test]
    fn a_name_keeps_its_neighbours() {
        let folder = folder("window", &[("own.slang", OWN), ("lib/figure.slang", FIGURE)]);
        let (text, numbers) = made(&scene(), &folder);
        for (word, own) in [("VALUE_A03", 3), ("VALUE_WALK", 14)] {
            for n in 0..15 {
                assert_eq!(read(&text, &numbers, word, n - own), n as f32, "{word}, track {n}");
            }
        }
        for (word, own) in [("LOOK_COLOUR", 0), ("LOOK_WIDTH", 4)] {
            for n in 0..5 {
                assert_eq!(read(&text, &numbers, word, n - own), 100.0 + n as f32, "{word}, value {n}");
            }
        }
        // the tracks stand there once, however many names a shader uses
        assert_eq!(numbers.len(), 4 + 15 + 5);
        assert!(text.contains("OBJECT_BALL"));
        assert!(!text.contains("VALUE_GLOW") && !text.contains("LOOK_DEEP"), "{text}");
    }

    #[test]
    fn what_a_shader_does_not_speak_of_changes_nothing_in_it() {
        let folder = folder("still", &[("own.slang", OWN), ("lib/figure.slang", FIGURE)]);
        let (text, _) = made(&scene(), &folder);
        let mut more = scene();
        more["tracks"]["a000"] = json!([{"at": 0, "value": 7}]);
        more["tracks"]["zoom"] = json!([{"at": 0, "value": 7}]);
        more["looks"]["own"]["values"]["about"] = json!([1, 2]);
        let mut lamp = more["objects"][0].clone();
        lamp["name"] = json!("lamp");
        lamp["at"] = json!([3, 0, 1]);
        lamp["build"] = json!({"kind": "solid", "extra": {"heat": {"f32": [1]}}});
        more["objects"].as_array_mut().unwrap().insert(0, lamp);
        let (after, numbers) = made(&more, &folder);
        assert_eq!(text, after);
        // and the numbers have moved
        assert_eq!(read(&after, &numbers, "VALUE_WALK", 0), 14.0);
        assert_eq!(read(&after, &numbers, "VALUE_A03", 5), 8.0);
        assert_eq!(read(&after, &numbers, "LOOK_COLOUR", 1), 101.0);
    }

    #[test]
    fn a_shader_that_asks_for_a_band_gets_the_function_and_no_other_does() {
        let folder = folder("band", &[("own.slang", "import names;\nfloat3 c(float l) { return filmBand(l); }\n")]);
        let mut scene = scene();
        scene["looks"]["own"]["values"]["bands"] = json!([[1, 2, 3], [4, 5, 6, 0.5]]);
        let (text, numbers) = made(&scene, &folder);
        assert!(text.contains("float3 filmBand("), "{text}");
        let row = |i: i32| [0, 1, 2, 3].map(|n| read(&text, &numbers, "LOOK_BANDS", 4 * i + n));
        assert_eq!([row(0), row(1), row(7)], [[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 0.5], [4.0, 5.0, 6.0, 2.0]]);
        let folder = self::folder("no_band", &[("own.slang", OWN), ("lib/figure.slang", FIGURE)]);
        assert!(!made(&scene, &folder).0.contains("filmBand"));
    }

    #[test]
    fn where_places_are_set_against_each_other_they_stand_as_before() {
        for doubt in [
            "for (uint i = VALUE_A03; i < VALUE_A09; i++) {}",
            "int n = int(VALUE_A09) - int(VALUE_A03);",
            "f(VALUE_A03, VALUE_A09);",
            "f(VALUE_A03 + 2 - VALUE_A00);",
            "bool b = (VALUE_A03) < (VALUE_A09);",
            "#define V(n) VALUE_A ## n",
            "#define FILE \"other.slang\"\n#include FILE",
        ] {
            let folder = folder("doubt", &[("own.slang", &format!("import names;\n{doubt}\n"))]);
            let mut scene = scene();
            scene["looks"]["own"]["values"] = json!({});
            let (text, numbers) = made(&scene, &folder);
            assert_eq!(numbers.len(), 15, "{doubt}");
            assert_eq!(place(&text, "VALUE_A03"), if doubt.contains("A03") { 3 } else { place(&text, "VALUE_A03") });
        }
    }

    #[test]
    fn sibling_looks_sharing_one_shader_get_identical_names_text_and_own_runtime_values() {
        let shader = "import film; import hit; import names;\n\
            float3 c(float l) { return filmValue3(LOOK_COLOUR) + filmValue3(LOOK_RIM) * filmValue(LOOK_RIM_WIDTH) + filmBand(l); }\n";
        let folder = folder("shared_looks", &[("flat.slang", shader)]);
        let mut raw = scene();
        raw["looks"] = json!({
            "coat": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [0.1, 0.2, 0.3],
                    "rim": [1.8, 0.4, 0.05],
                    "rim_width": 0.2,
                    "bands": [[0.01, 0.02, 0.03], [0.4, 0.5, 0.6, 0.5]]
                }
            },
            "scarf": {
                "kind": "material.film",
                "surface": "flat.slang",
                "values": {
                    "colour": [1.4, 0.01, 0.01]
                }
            }
        });
        raw["objects"][0]["look"] = json!("coat");
        let parsed = Scene::read("t.json", &raw.to_string()).unwrap();
        let state = state_at(&parsed, &Strikes::default(), Tick(0)).unwrap();
        let coat = &parsed.looks[&Name::new("coat").unwrap()];
        let scarf = &parsed.looks[&Name::new("scarf").unwrap()];

        let coat_mod = names(&parsed, Some(coat), &folder.0.join("flat.slang"), &folder.0).unwrap();
        let scarf_mod = names(&parsed, Some(scarf), &folder.0.join("flat.slang"), &folder.0).unwrap();
        assert_eq!(coat_mod.text, scarf_mod.text, "shared shader must emit identical names.slang");

        let coat_nums = (coat_mod.numbers)(&state, Some(coat));
        let scarf_nums = (scarf_mod.numbers)(&state, Some(scarf));
        assert_eq!([0, 1, 2].map(|i| read(&coat_mod.text, &coat_nums, "LOOK_COLOUR", i)), [0.1, 0.2, 0.3]);
        assert_eq!([0, 1, 2].map(|i| read(&coat_mod.text, &coat_nums, "LOOK_RIM", i)), [1.8, 0.4, 0.05]);
        assert_eq!(read(&coat_mod.text, &coat_nums, "LOOK_RIM_WIDTH", 0), 0.2);

        assert_eq!([0, 1, 2].map(|i| read(&scarf_mod.text, &scarf_nums, "LOOK_COLOUR", i)), [1.4, 0.01, 0.01]);
        // Keys defined on sibling `coat` but omitted on `scarf` read cleanly as 0.0.
        assert_eq!([0, 1, 2].map(|i| read(&scarf_mod.text, &scarf_nums, "LOOK_RIM", i)), [0.0, 0.0, 0.0]);
        assert_eq!(read(&scarf_mod.text, &scarf_nums, "LOOK_RIM_WIDTH", 0), 0.0);

        // Editing a colour value leaves `names.slang` byte-for-byte identical.
        raw["looks"]["scarf"]["values"]["colour"] = json!([0.05, 0.9, 0.2]);
        let edited = Scene::read("t.json", &raw.to_string()).unwrap();
        let edited_scarf = &edited.looks[&Name::new("scarf").unwrap()];
        let edited_mod = names(&edited, Some(edited_scarf), &folder.0.join("flat.slang"), &folder.0).unwrap();
        assert_eq!(edited_mod.text, scarf_mod.text);
        let edited_nums = (edited_mod.numbers)(&state, Some(edited_scarf));
        assert_eq!([0, 1, 2].map(|i| read(&edited_mod.text, &edited_nums, "LOOK_COLOUR", i)), [0.05, 0.9, 0.2]);
    }
}
