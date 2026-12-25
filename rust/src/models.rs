//! The model files the cutter reads, their checksums, and their download.

use std::fmt::Write as _;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::sources::expand_user;

/// The release that carries the weights.
pub const VERSION: &str = "0.1.0";
pub const RELEASE: &str = "https://github.com/mkpoli/glyph-cutter/releases/download/v0.1.0";
const SPECIALIST_RELEASE: &str = "https://github.com/mkpoli/glyph-cutter/releases/download/v0.2.0-couvreur";

/// A published file and what it must hold.
#[derive(Clone, Copy, Debug)]
pub struct ModelFile {
    pub name: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

/// Every file a cut needs.
pub const FILES: [ModelFile; 5] = [
    ModelFile {
        name: "detector.onnx",
        sha256: "ac21e5db5ec1118ce1e812d73f6daa7aeddc501df5c01aa4d27f5a7ba045a752",
        bytes: 80845313,
    },
    ModelFile {
        name: "classifier.onnx",
        sha256: "43601b024ca070dfbae5d71844ebc6fe05267191da56e15e6e2c46d1d50800f6",
        bytes: 125551320,
    },
    ModelFile {
        name: "classes.json",
        sha256: "f9b35c02863126b116affa28b3eb2a9459ada3e0851a017f1871ea0fff770920",
        bytes: 41170,
    },
    ModelFile {
        name: "frame.json",
        sha256: "3772fb14ec0c46aae91b3b0dce9940a0fe1a93738b9af73b6f8902a35f44e6b0",
        bytes: 1594,
    },
    ModelFile {
        name: "gate.json",
        sha256: "0ed9433a24d56cb1804347ba4fbfd5ee21e18aa724b2bf48941a5fde2bad2968",
        bytes: 3470,
    },
];

/// Optional book-specific headword models, by name.
pub const SPECIALISTS: [(&str, ModelFile); 1] = [(
    "couvreur",
    ModelFile {
        name: "couvreur_headword_v3.onnx",
        sha256: "a66587965473ef17f1fb05c0ebff005903a79c434b382e02551daa7dda3185f7",
        bytes: 45250642,
    },
)];

/// Where the weights live: `$GLYPH_CUTTER_MODELS`, or the XDG cache.
pub fn default_directory() -> PathBuf {
    let set = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(given) = set("GLYPH_CUTTER_MODELS") {
        return expand_user(Path::new(&given));
    }
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join(".cache"));
    cache.join("glyph-cutter").join("models")
}

pub fn digest(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut block = vec![0; 1 << 20];
    loop {
        let read = file.read(&mut block)?;
        if read == 0 {
            break;
        }
        hasher.update(&block[..read]);
    }
    let mut text = String::new();
    for byte in hasher.finalize() {
        write!(text, "{byte:02x}")?;
    }
    Ok(text)
}

fn download(release: &str, file: &ModelFile, directory: &Path) -> Result<()> {
    std::fs::create_dir_all(directory).with_context(|| format!("creating {}", directory.display()))?;
    // Another process may be fetching the same file, so each writes its own.
    let partial = directory.join(format!("{}.{}.part", file.name, std::process::id()));
    let fetched = download_to(&partial, release, file)
        .and_then(|()| Ok(std::fs::rename(&partial, directory.join(file.name))?));
    if fetched.is_err() {
        std::fs::remove_file(&partial).ok();
    }
    fetched
}

fn download_to(partial: &Path, release: &str, file: &ModelFile) -> Result<()> {
    let url = format!("{release}/{}", file.name);
    let response = ureq::get(&url)
        .header("User-Agent", format!("glyph-cutter/{VERSION}"))
        .call()
        .with_context(|| url.clone())?;
    let total = response.body().content_length().unwrap_or(0);
    let mut body = response.into_body().into_reader();
    let mut target =
        std::fs::File::create(partial).with_context(|| format!("creating {}", partial.display()))?;
    let mut block = vec![0; 1 << 20];
    let mut progress = Progress { name: file.name, read: 0, total, shown: None };
    loop {
        let read = body.read(&mut block).with_context(|| url.clone())?;
        if read == 0 {
            break;
        }
        target.write_all(&block[..read])?;
        progress.add(read as u64);
    }
    progress.end();
    target.flush()?;
    drop(target);
    if digest(partial)? != file.sha256 {
        bail!("{url}: the download does not match its SHA-256");
    }
    Ok(())
}

/// A download's progress on the standard error.
struct Progress {
    name: &'static str,
    read: u64,
    total: u64,
    /// The whole percent, or megabyte, last shown.
    shown: Option<u64>,
}

impl Progress {
    fn add(&mut self, bytes: u64) {
        self.read += bytes;
        let step = (self.read * 100).checked_div(self.total).unwrap_or(self.read / 1_000_000);
        if self.shown != Some(step) && std::io::stderr().is_terminal() {
            self.shown = Some(step);
            eprint!("\r{}", self.text());
        }
    }

    fn end(&self) {
        let start = if self.shown.is_some() { "\r" } else { "" };
        eprintln!("{start}{}", self.text());
    }

    fn text(&self) -> String {
        let megabytes = self.read as f64 / 1e6;
        if self.total == 0 {
            return format!("{:<18} {megabytes:6.1} MB", self.name);
        }
        let share = format!("{:.1}%", self.read as f64 / self.total as f64 * 100.0);
        format!("{:<18} {share:>6} {megabytes:6.1}/{:6.1} MB", self.name, self.total as f64 / 1e6)
    }
}

/// The directory given, or the default, holding every file of `files` with its checksum verified.
fn ensure_files(
    release: &str,
    files: &[ModelFile],
    directory: Option<&Path>,
    fetch: bool,
    force: bool,
    command: &str,
) -> Result<PathBuf> {
    let directory = directory.map(expand_user).unwrap_or_else(default_directory);
    let absent = || files.iter().filter(|file| !directory.join(file.name).is_file());
    let names = |files: Vec<&ModelFile>| files.iter().map(|file| file.name).collect::<Vec<_>>().join(", ");
    if force {
        for file in files {
            match std::fs::remove_file(directory.join(file.name)) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
                _ => {}
            }
        }
    }
    if fetch {
        for file in absent().collect::<Vec<_>>() {
            download(release, file, &directory)?;
        }
    }
    let missing: Vec<&ModelFile> = absent().collect();
    if !missing.is_empty() {
        bail!("missing {} in {}; run `{command}`", names(missing), directory.display());
    }
    // Hashing 200 MB takes a while on one core, so each file has its own.
    let digests: Vec<Result<String>> = std::thread::scope(|scope| {
        let paths = files.iter().map(|file| directory.join(file.name));
        let jobs: Vec<_> = paths.map(|path| scope.spawn(move || digest(&path))).collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap_or_else(|_| Err(anyhow!("hashing a model file failed"))))
            .collect()
    });
    let mut bad = Vec::new();
    for (file, digest) in files.iter().zip(digests) {
        if digest? != file.sha256 {
            bad.push(file);
        }
    }
    if !bad.is_empty() {
        let names = names(bad);
        bail!("{names} in {} does not match its SHA-256; run `{command} --force`", directory.display());
    }
    Ok(directory)
}

/// The verified model directory, downloading every missing file when `fetch` is true.
pub fn ensure(directory: Option<&Path>, fetch: bool, force: bool) -> Result<PathBuf> {
    ensure_files(RELEASE, &FILES, directory, fetch, force, "glyph-cutter fetch")
}

/// The published file of a named specialist model.
pub fn specialist(name: &str) -> Result<ModelFile> {
    SPECIALISTS.iter().find(|(known, _)| *known == name).map(|(_, file)| *file).ok_or_else(|| {
        let known: Vec<&str> = SPECIALISTS.iter().map(|(name, _)| *name).collect();
        anyhow!("unknown specialist '{name}'; expected one of {}", known.join(", "))
    })
}

/// The verified local path of a named specialist model.
pub fn ensure_specialist(name: &str, directory: Option<&Path>, fetch: bool, force: bool) -> Result<PathBuf> {
    let file = specialist(name)?;
    let command = format!("glyph-cutter fetch --specialist {name}");
    let directory = ensure_files(SPECIALIST_RELEASE, &[file], directory, fetch, force, &command)?;
    Ok(directory.join(file.name))
}

/// What a run reads: every model file, its size and its checksum.
pub fn describe(directory: &Path) -> Value {
    let present = FILES.iter().filter_map(|file| {
        let size = std::fs::metadata(directory.join(file.name)).ok()?.len();
        Some((file.name.to_owned(), json!({"bytes": size, "sha256": file.sha256})))
    });
    Value::Object(present.collect())
}

/// The model index, for a release or a bug report.
pub fn index() -> Value {
    let files =
        FILES.iter().map(|file| (file.name.to_owned(), json!({"sha256": file.sha256, "bytes": file.bytes})));
    json!({"release": RELEASE, "files": Value::Object(files.collect())})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_and_damaged_files_are_named() {
        let folder = tempfile::tempdir().unwrap();
        let ensure = || ensure(Some(folder.path()), false, false).unwrap_err().to_string();
        assert!(ensure().contains("missing detector.onnx, classifier.onnx"));
        for file in FILES {
            std::fs::write(folder.path().join(file.name), "x").unwrap();
        }
        assert!(ensure().contains("gate.json in") && ensure().contains("fetch --force"));
        assert_eq!(describe(folder.path())["gate.json"]["bytes"], 1);
    }

    #[test]
    fn digests_are_sha256() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a");
        std::fs::write(&path, "abc").unwrap();
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(digest(&path).unwrap(), expected);
    }

    #[test]
    fn unknown_specialists_are_refused() {
        let error = ensure_specialist("nobody", None, false, false).unwrap_err().to_string();
        assert_eq!(error, "unknown specialist 'nobody'; expected one of couvreur");
    }
}
