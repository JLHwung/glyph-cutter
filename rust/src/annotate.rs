//! A local web page for judging and correcting page, border and inner-area layouts.
//!
//! Every page starts from `layout::analyze`, so a reviewer accepts a good prediction with one key, drags
//! the handles of a poor one, or flags it with a note. Every save rewrites the annotation file.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::layout::{self, Profile};
use crate::num::round_even;
use crate::raster::{Filter, Rgb};
use crate::schema::Rect;
use crate::{codec, json};

const HTML_PAGE: &str = include_str!("annotate.html");
const MAX_DISPLAY_SIDE: usize = 1400;
const IMAGE_SUFFIXES: [&str; 6] = ["jpg", "jpeg", "png", "webp", "tif", "tiff"];
/// Requests answered at once. A page's first layout takes a while, and others should not wait for it.
const WORKERS: usize = 4;

/// A page to judge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub id: String,
    pub title: String,
    pub image_path: PathBuf,
}

fn text(name: Option<&std::ffi::OsStr>) -> String {
    name.unwrap_or_default().to_string_lossy().into_owned()
}

fn sample_of(id: String, path: PathBuf) -> Sample {
    let title = text(path.parent().and_then(Path::file_name));
    Sample { id, title, image_path: path }
}

/// Each file's path below `root` without its suffix, or with it where two files would share an id.
fn page_ids(files: &[PathBuf], root: &Path) -> Vec<String> {
    let id = |path: &Path| {
        let parts = path.strip_prefix(root).unwrap_or(path).iter();
        parts.map(|part| part.to_string_lossy()).collect::<Vec<_>>().join("/")
    };
    let stems: Vec<String> = files.iter().map(|path| id(&path.with_extension(""))).collect();
    let mut count: HashMap<&str, usize> = HashMap::new();
    for stem in &stems {
        *count.entry(stem).or_default() += 1;
    }
    let ids = stems.iter().zip(files);
    ids.map(|(stem, path)| if count[stem.as_str()] == 1 { stem.clone() } else { id(path) }).collect()
}

/// The samples, once no two are known to share an id.
fn distinct(samples: Vec<Sample>) -> Result<Vec<Sample>> {
    let mut seen = HashSet::new();
    if let Some(repeated) = samples.iter().find(|sample| !seen.insert(&sample.id)) {
        bail!("several pages have the id '{}'", repeated.id);
    }
    Ok(samples)
}

fn images_under(directory: &Path, found: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(directory).with_context(|| format!("reading {}", directory.display()))? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            images_under(&path, found)?;
        } else if path
            .extension()
            .is_some_and(|suffix| IMAGE_SUFFIXES.iter().any(|known| suffix.eq_ignore_ascii_case(known)))
        {
            found.push(path);
        }
    }
    Ok(())
}

/// A JSON value as Python's `str` gives it, for the strings and numbers a listing holds.
fn plain(value: &Value) -> String {
    value.as_str().map_or_else(|| json::dumps(value), str::to_owned)
}

/// Takes one row of each book in turn, books in title order, until `limit` rows are taken.
fn round_robin(rows: Vec<Value>, limit: usize) -> Vec<Value> {
    let mut books: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for row in rows {
        let title = row.get("title").or_else(|| row.get("document")).map_or("unknown".into(), plain);
        books.entry(title).or_default().push(row);
    }
    let longest = books.values().map(Vec::len).max().unwrap_or(0);
    let turns = (0..longest).flat_map(|turn| books.values().filter_map(move |book| book.get(turn)));
    turns.take(limit).cloned().collect()
}

/// The pages of a directory of images, of a benchmark's JSONL listing, or one image.
pub fn load_samples(source: &Path, limit: usize, diverse: bool) -> Result<Vec<Sample>> {
    if source.is_dir() {
        let mut files = Vec::new();
        images_under(source, &mut files)?;
        files.sort();
        let ids = page_ids(&files, source);
        return distinct(
            ids.into_iter().zip(files).take(limit).map(|(id, path)| sample_of(id, path)).collect(),
        );
    }
    if source.extension().is_some_and(|suffix| suffix.eq_ignore_ascii_case("jsonl")) {
        let base = source.parent().unwrap_or(Path::new(""));
        let mut rows = read_rows(source)?;
        if diverse {
            rows = round_robin(rows, limit);
        } else {
            rows.truncate(limit);
        }
        let mut samples = Vec::new();
        for row in rows {
            let image = row["image"].as_str().with_context(|| format!("{}: no image", source.display()))?;
            // A page whose image is absent is left out.
            if let Ok(image_path) = base.join(image).canonicalize() {
                let id = row.get("id").with_context(|| format!("{}: no id", source.display()))?;
                let title = row.get("title").map(plain).unwrap_or_default();
                samples.push(Sample { id: plain(id), title, image_path });
            }
        }
        return distinct(samples);
    }
    if source.is_file() {
        return Ok(vec![sample_of(text(source.file_stem()), source.to_owned())]);
    }
    bail!("Source not found: {}", source.display())
}

fn read_rows(path: &Path) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let rows = text.lines().filter(|line| !line.trim().is_empty()).map(serde_json::from_str);
    rows.collect::<Result<_, _>>().with_context(|| path.display().to_string())
}

/// The annotations, kept in memory and in a JSONL file sorted by id.
pub struct Store {
    path: PathBuf,
    records: BTreeMap<String, Value>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        let mut records = BTreeMap::new();
        if path.exists() {
            for row in read_rows(path)? {
                let id = row["id"].as_str().with_context(|| format!("{}: no id", path.display()))?;
                records.insert(id.to_owned(), row);
            }
        }
        Ok(Self { path: path.to_owned(), records })
    }

    /// Adds a record, replacing the one with its id, and rewrites the file. A record that could not be
    /// written is not kept.
    pub fn save(&mut self, record: Value) -> Result<()> {
        let id = record["id"].as_str().context("a record needs an id")?.to_owned();
        let previous = self.records.insert(id.clone(), record);
        let written = self.write();
        if written.is_err() {
            match previous {
                Some(previous) => self.records.insert(id, previous),
                None => self.records.remove(&id),
            };
        }
        written
    }

    fn write(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut partial = self.path.clone().into_os_string();
        partial.push(".part");
        let lines: String = self.records.values().map(|row| json::dumps(row) + "\n").collect();
        std::fs::write(&partial, lines)?;
        std::fs::rename(&partial, &self.path)?;
        Ok(())
    }
}

/// A map whose values are made once, and made outside the lock.
struct Cache<K, V>(Mutex<HashMap<K, V>>);

impl<K: Eq + Hash + Clone, V: Clone> Cache<K, V> {
    fn new() -> Self {
        Self(Mutex::new(HashMap::new()))
    }

    fn get(&self, key: &K, make: impl FnOnce() -> Result<V>) -> Result<V> {
        if let Some(value) = lock(&self.0).get(key) {
            return Ok(value.clone());
        }
        let value = make()?;
        lock(&self.0).insert(key.clone(), value.clone());
        Ok(value)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Answers the annotator's requests.
pub struct Site {
    samples: Vec<Sample>,
    store: Mutex<Store>,
    layouts: Cache<String, Value>,
    images: Cache<String, Arc<Vec<u8>>>,
}

/// A response's status, content type and body.
pub struct Answer {
    pub status: u16,
    pub kind: &'static str,
    pub body: Vec<u8>,
}

impl Answer {
    fn json(status: u16, value: &Value) -> Self {
        Self { status, kind: "application/json; charset=utf-8", body: json::dumps(value).into_bytes() }
    }

    fn missing() -> Self {
        Self { status: 404, kind: "text/plain; charset=utf-8", body: b"Not Found".to_vec() }
    }
}

impl Site {
    pub fn new(samples: Vec<Sample>, store: Store) -> Self {
        Self { samples, store: Mutex::new(store), layouts: Cache::new(), images: Cache::new() }
    }

    fn sample(&self, id: &str) -> Option<&Sample> {
        self.samples.iter().find(|sample| sample.id == id)
    }

    pub fn get(&self, url: &str) -> Result<Answer> {
        let path = url.split(['?', '#']).next().unwrap_or_default();
        if path == "/" || path == "/index.html" {
            let body = HTML_PAGE.as_bytes().to_vec();
            return Ok(Answer { status: 200, kind: "text/html; charset=utf-8", body });
        }
        if path == "/api/items" {
            let store = lock(&self.store);
            let items = self.samples.iter().map(|sample| {
                let status = store.records.get(&sample.id).and_then(|row| row.get("status"));
                json!({
                    "id": sample.id,
                    "title": sample.title,
                    "status": status.cloned().unwrap_or_else(|| "".into()),
                })
            });
            return Ok(Answer::json(200, &items.collect()));
        }
        if let Some(id) = path.strip_prefix("/api/item/") {
            return match self.sample(&unquote(id)) {
                Some(sample) => Ok(Answer::json(200, &self.item(sample)?)),
                None => Ok(Answer::json(404, &json!({"error": "not found"}))),
            };
        }
        if let Some(sample) = path.strip_prefix("/api/image/").and_then(|id| self.sample(&unquote(id))) {
            let body = self.images.get(&sample.id, || Ok(Arc::new(thumbnail(&sample.image_path)?)))?;
            return Ok(Answer { status: 200, kind: "image/jpeg", body: body.to_vec() });
        }
        Ok(Answer::missing())
    }

    pub fn post(&self, url: &str, body: &[u8]) -> Result<Answer> {
        if url != "/api/save" {
            return Ok(Answer::missing());
        }
        lock(&self.store).save(serde_json::from_slice(body)?)?;
        Ok(Answer::json(200, &json!({"ok": true})))
    }

    fn item(&self, sample: &Sample) -> Result<Value> {
        let auto = self.layouts.get(&sample.id, || {
            let found = layout::analyze(&codec::open(&sample.image_path)?, Profile::Auto);
            Ok(json!({
                "page_size": [found.page_size.0, found.page_size.1],
                "page_box": found.page_box.rounded(),
                "gutter_box": found.gutter_box.map(|rect| rect.rounded()),
                "inner_areas": found.inner_areas.iter().map(Rect::rounded).collect::<Vec<_>>(),
                "has_border": found.has_border,
                "is_spread": found.is_spread,
            }))
        })?;
        let saved = lock(&self.store).records.get(&sample.id).cloned();
        let base = saved.as_ref().unwrap_or(&auto);
        let or = |key: &str, absent: Value| base.get(key).cloned().unwrap_or(absent);
        let note = saved.as_ref().and_then(|row| row.get("note")).cloned().unwrap_or_else(|| "".into());
        Ok(json!({
            "id": sample.id,
            "title": sample.title,
            "image_path": sample.image_path.display().to_string(),
            "page_size": base["page_size"],
            "page_box": base["page_box"],
            "gutter_box": base.get("gutter_box"),
            "inner_areas": base["inner_areas"],
            "has_border": or("has_border", false.into()),
            "is_spread": or("is_spread", false.into()),
            "note": note,
            "auto": auto,
        }))
    }
}

/// The page as a JPEG at most `MAX_DISPLAY_SIDE` long.
fn thumbnail(path: &Path) -> Result<Vec<u8>> {
    let image = codec::open(path)?;
    let (width, height) = display_size(image.width, image.height);
    let small: Rgb = if width == image.width { image } else { image.resize(width, height, Filter::Lanczos) };
    codec::encode_jpeg(&small, 88, turbojpeg::Subsamp::Sub2x2, false)
}

fn display_size(width: usize, height: usize) -> (usize, usize) {
    let longest = width.max(height);
    if longest <= MAX_DISPLAY_SIDE {
        return (width, height);
    }
    let side =
        |length: usize| round_even((length * MAX_DISPLAY_SIDE) as f64 / longest as f64).max(1) as usize;
    (side(width), side(height))
}

/// Decodes a URL's percent escapes.
fn unquote(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let digit = |offset: usize| bytes.get(at + offset).and_then(|&b| (b as char).to_digit(16));
        if let (b'%', Some(high), Some(low)) = (bytes[at], digit(1), digit(2)) {
            out.push((high * 16 + low) as u8);
            at += 3;
        } else {
            out.push(bytes[at]);
            at += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn answer(site: &Site, mut request: Request) -> Result<()> {
    let url = request.url().to_owned();
    let found = match request.method() {
        Method::Get => site.get(&url),
        Method::Post => {
            let mut body = Vec::new();
            request.as_reader().read_to_end(&mut body)?;
            site.post(&url, &body)
        }
        _ => Ok(Answer { status: 501, kind: "text/plain; charset=utf-8", body: Vec::new() }),
    };
    let found = found.unwrap_or_else(|error| {
        eprintln!("{url}: {error:#}");
        Answer::json(500, &json!({"error": format!("{error:#}")}))
    });
    let kind = Header::from_bytes("Content-Type", found.kind).map_err(|()| anyhow!("a bad content type"))?;
    let response = Response::from_data(found.body).with_status_code(found.status).with_header(kind);
    Ok(request.respond(response)?)
}

/// Serves the annotator until the program is stopped.
pub fn serve(source: &Path, out: &Path, host: &str, port: u16, limit: usize, diverse: bool) -> Result<()> {
    let samples = load_samples(source, limit, diverse)?;
    let count = samples.len();
    let site = Site::new(samples, Store::open(out)?);
    let server = Server::http((host, port)).map_err(|error| anyhow!("{host}:{port}: {error}"))?;
    println!("Annotating {count} pages -> {}", out.display());
    println!("Open http://{host}:{port}/");
    std::thread::scope(|scope| {
        for _ in 0..WORKERS {
            scope.spawn(|| {
                while let Ok(request) = server.recv() {
                    // A browser that left before its answer is no reason to stop.
                    answer(&site, request).ok();
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::Format;

    #[test]
    fn percent_escapes_are_decoded() {
        assert_eq!(unquote("%E5%AD%97%20a%2"), "字 a%2");
    }

    #[test]
    fn books_take_turns() {
        let rows =
            [("b", 1), ("b", 2), ("a", 3), ("b", 4)].map(|(title, id)| json!({"title": title, "id": id}));
        let ids: Vec<_> = round_robin(rows.to_vec(), 3).iter().map(|row| row["id"].clone()).collect();
        assert_eq!(ids, [3, 1, 2]);
    }

    #[test]
    fn pages_of_the_same_name_have_their_own_ids() {
        let folder = tempfile::tempdir().unwrap();
        for name in ["a/p1.png", "b/p1.png", "b/p2.jpg", "b/p2.png", "c.d.png"] {
            let path = folder.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let ids = |limit| -> Vec<String> {
            load_samples(folder.path(), limit, true).unwrap().into_iter().map(|sample| sample.id).collect()
        };
        assert_eq!(ids(40), ["a/p1", "b/p1", "b/p2.jpg", "b/p2.png", "c.d"]);
        assert_eq!(ids(3), ["a/p1", "b/p1", "b/p2.jpg"]);
        let listing = folder.path().join("pages.jsonl");
        std::fs::write(&listing, "{\"id\": 1, \"image\": \"a/p1.png\"}\n".repeat(2)).unwrap();
        let error = load_samples(&listing, 40, true).unwrap_err().to_string();
        assert_eq!(error, "several pages have the id '1'");
    }

    #[test]
    fn a_verdict_that_was_not_written_is_not_kept() {
        let folder = tempfile::tempdir().unwrap();
        let out = folder.path().join("annotations.jsonl");
        let mut store = Store::open(&out).unwrap();
        store.save(json!({"id": "a", "status": "accepted"})).unwrap();
        // A directory in the partial file's place stops the write.
        std::fs::create_dir(folder.path().join("annotations.jsonl.part")).unwrap();
        assert!(store.save(json!({"id": "a", "status": "rejected"})).is_err());
        assert!(store.save(json!({"id": "b", "status": "accepted"})).is_err());
        assert_eq!(store.records, Store::open(&out).unwrap().records);
    }

    #[test]
    fn a_saved_verdict_is_served_and_kept() {
        let folder = tempfile::tempdir().unwrap();
        let page = Rgb::new(120, 160, [235, 230, 215]);
        std::fs::write(folder.path().join("p 1.png"), codec::encode(&page, Format::Png, 92).unwrap())
            .unwrap();
        let out = folder.path().join("notes/annotations.jsonl");
        let samples = load_samples(folder.path(), 40, true).unwrap();
        let site = Site::new(samples, Store::open(&out).unwrap());
        let read = |url: &str| -> Value { serde_json::from_slice(&site.get(url).unwrap().body).unwrap() };
        assert_eq!(read("/api/items")[0]["status"], "");
        let auto = read("/api/item/p%201");
        assert_eq!(auto["page_size"], json!([120, 160]));
        assert_eq!(auto["page_box"], auto["auto"]["page_box"]);
        let verdict = json!({
            "id": "p 1", "status": "corrected", "page_size": [120, 160], "page_box": [1, 2, 30, 40],
            "inner_areas": [], "note": "字",
        });
        site.post("/api/save", verdict.to_string().as_bytes()).unwrap();
        assert_eq!(read("/api/items")[0]["status"], "corrected");
        assert_eq!(read("/api/item/p%201")["page_box"], json!([1, 2, 30, 40]));
        assert_eq!(Store::open(&out).unwrap().records["p 1"], verdict);
        assert_eq!(site.get("/api/image/p%201").unwrap().kind, "image/jpeg");
        assert_eq!(site.get("/api/image/none").unwrap().status, 404);
    }
}
