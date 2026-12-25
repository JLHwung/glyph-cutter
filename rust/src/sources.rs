//! Read the pages of a book: image files, a directory of them, or a PDF.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::codec;
use crate::raster::Rgb;

const IMAGE_SUFFIXES: [&str; 7] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"];

/// One page ready to cut.
pub struct Page {
    pub source: PathBuf,
    pub source_id: String,
    /// 1-based, within its source.
    pub number: usize,
    pub image: Rgb,
}

impl Page {
    pub fn name(&self) -> String {
        file_text(self.source.file_name())
    }
}

fn file_text(part: Option<&std::ffi::OsStr>) -> String {
    part.map(|part| part.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Which pages to read, and how.
#[derive(Clone, Debug)]
pub struct Selection {
    pub dpi: u32,
    pub pages: Option<BTreeSet<usize>>,
    pub max_pages: Option<i64>,
}

/// A page selection such as `1-5,8,11-13` as 1-based page numbers, or `None` for all.
pub fn parse_pages(text: Option<&str>) -> Result<Option<BTreeSet<usize>>> {
    let Some(text) = text.filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    let number = |text: &str| {
        text.trim().parse::<usize>().with_context(|| format!("invalid page number '{}'", text.trim()))
    };
    let mut chosen = BTreeSet::new();
    for part in text.split(',').map(str::trim).filter(|part| !part.is_empty()) {
        if let Some((first, last)) = part.split_once('-') {
            let (start, end) = (number(first)?, number(last)?);
            if start < 1 || end < start {
                bail!("bad page range '{part}'");
            }
            chosen.extend(start..=end);
        } else {
            match number(part)? {
                0 => bail!("bad page number '{part}'"),
                page => chosen.insert(page),
            };
        }
    }
    Ok(Some(chosen))
}

/// A path as Python's `Path` prints it: no doubled separators, no `.` parts, no trailing separator.
pub fn normal_path(path: &Path) -> PathBuf {
    let parts: PathBuf = path.components().filter(|part| *part != Component::CurDir).collect();
    if parts.as_os_str().is_empty() { PathBuf::from(".") } else { parts }
}

/// `path` with a leading `~` replaced by the home directory.
pub fn expand_user(path: &Path) -> PathBuf {
    match (path.strip_prefix("~"), std::env::home_dir()) {
        (Ok(rest), Some(home)) => normal_path(&home.join(rest)),
        _ => normal_path(path),
    }
}

/// The zero of every set of decimal digits in Unicode; the other nine follow it.
#[rustfmt::skip]
const ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6, 0xe50,
    0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40,
    0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066,
    0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950,
    0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec,
    0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
];

/// The value of a decimal digit of any script.
fn digit(c: char) -> Option<char> {
    let zero = ZEROS[..ZEROS.partition_point(|&zero| zero <= c as u32)].last()?;
    char::from_digit(c as u32 - zero, 10)
}

/// A file name split into text and numbers, so that `page-2` comes before `page-10`.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum NamePart {
    Text(String),
    /// The digits' count without leading zeros, then the digits: numeric order at any length.
    Number(usize, String),
}

fn natural_key(path: &Path) -> Vec<NamePart> {
    let mut parts = vec![NamePart::Text(String::new())];
    for c in file_text(path.file_name()).chars() {
        match (digit(c), parts.last_mut()) {
            (None, Some(NamePart::Text(text))) => text.extend(c.to_lowercase()),
            (Some(d), Some(NamePart::Number(count, digits))) => {
                if *count > 0 || d != '0' {
                    digits.push(d);
                    *count += 1;
                }
            }
            (None, _) => parts.push(NamePart::Text(c.to_lowercase().collect())),
            (Some('0'), _) => parts.push(NamePart::Number(0, String::new())),
            (Some(d), _) => parts.push(NamePart::Number(1, d.to_string())),
        }
    }
    if matches!(parts.last(), Some(NamePart::Number(..))) {
        parts.push(NamePart::Text(String::new()));
    }
    parts
}

fn is_image(path: &Path) -> bool {
    path.extension()
        .is_some_and(|suffix| IMAGE_SUFFIXES.iter().any(|known| suffix.eq_ignore_ascii_case(known)))
}

fn images_in(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).with_context(|| format!("reading {}", directory.display()))? {
        let path = entry?.path();
        if path.is_file() && is_image(&path) {
            files.push(path);
        }
    }
    files.sort_by(|a, b| match natural_key(a).cmp(&natural_key(b)) {
        // Names that differ only by case or leading zeros have no order in Python; give them one.
        Ordering::Equal => a.cmp(b),
        order => order,
    });
    Ok(files)
}

/// Hands every selected page of `inputs` to `visit`, in order.
pub fn each_page(
    inputs: &[PathBuf],
    selection: &Selection,
    mut visit: impl FnMut(Page) -> Result<()>,
) -> Result<()> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut emitted = 0i64;
    // Returns false once `max_pages` is reached.
    let mut emit = |source: &Path, number: usize, image: Rgb| -> Result<bool> {
        let stem = file_text(source.file_stem());
        let count = seen.entry(stem.clone()).or_insert(0);
        *count += 1;
        let source_id = if *count == 1 { stem } else { format!("{stem}-{count}") };
        visit(Page { source: source.to_owned(), source_id, number, image })?;
        emitted += 1;
        Ok(selection.max_pages.is_none_or(|most| emitted < most))
    };
    let wanted = |number: usize| selection.pages.as_ref().is_none_or(|pages| pages.contains(&number));
    for given in inputs {
        let path = expand_user(given);
        if !path.exists() {
            bail!("no such input: {}", path.display());
        }
        if path.is_dir() {
            let files = images_in(&path)?;
            if files.is_empty() {
                bail!("no images in {}", path.display());
            }
            for (index, file) in files.iter().enumerate().filter(|(index, _)| wanted(index + 1)) {
                if !emit(file, index + 1, codec::open(file)?)? {
                    return Ok(());
                }
            }
        } else if path.extension().is_some_and(|suffix| suffix.eq_ignore_ascii_case("pdf")) {
            if !each_pdf_page(&path, selection.dpi, &wanted, &mut emit)? {
                return Ok(());
            }
        } else if is_image(&path) {
            // A single image is always read, whatever pages are selected.
            if !emit(&path, 1, codec::open(&path)?)? {
                return Ok(());
            }
        } else {
            bail!("not an image, a directory of images, or a PDF: {}", path.display());
        }
    }
    Ok(())
}

#[cfg(feature = "pdf")]
fn each_pdf_page(
    path: &Path,
    dpi: u32,
    wanted: &dyn Fn(usize) -> bool,
    emit: &mut dyn FnMut(&Path, usize, Rgb) -> Result<bool>,
) -> Result<bool> {
    let text = path.to_str().context("the PDF's path is not UTF-8")?;
    let document = mupdf::Document::open(text).with_context(|| format!("opening {}", path.display()))?;
    let scale = dpi as f32 / 72.0;
    for index in 0..document.page_count()? {
        let number = index as usize + 1;
        if !wanted(number) {
            continue;
        }
        let pixmap = document.load_page(index)?.to_pixmap(
            &mupdf::Matrix::new_scale(scale, scale),
            &mupdf::Colorspace::device_rgb(),
            false,
            true,
        )?;
        let (width, height) = (pixmap.width() as usize, pixmap.height() as usize);
        let rows = pixmap.samples().chunks_exact(pixmap.stride() as usize);
        let data = rows.flat_map(|row| &row[..width * 3]).copied().collect();
        if !emit(path, number, Rgb::from_vec(width, height, data))? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(not(feature = "pdf"))]
fn each_pdf_page(
    path: &Path,
    _dpi: u32,
    _wanted: &dyn Fn(usize) -> bool,
    _emit: &mut dyn FnMut(&Path, usize, Rgb) -> Result<bool>,
) -> Result<bool> {
    bail!("{}: this build reads no PDF; rebuild with the `pdf` feature", path.display())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_selections() {
        let pages = |text| parse_pages(Some(text)).unwrap().unwrap().into_iter().collect::<Vec<_>>();
        assert_eq!(pages("1-3, 8,"), [1, 2, 3, 8]);
        assert_eq!(parse_pages(None).unwrap(), None);
        assert_eq!(parse_pages(Some("")).unwrap(), None);
        for bad in ["0", "3-1", "0-2", "x", "-1"] {
            assert!(parse_pages(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn digits_of_every_script_are_numbers() {
        let mut names = ["p١٠.png", "p𝟗.png", "p२.png"].map(PathBuf::from);
        names.sort_by_key(|name| natural_key(name));
        assert_eq!(names, ["p२.png", "p𝟗.png", "p١٠.png"].map(PathBuf::from));
        assert_eq!(
            ['/', '0', '９', ':', '²', '一'].map(digit),
            [None, Some('0'), Some('9'), None, None, None]
        );
    }

    #[test]
    fn file_names_sort_by_number() {
        let mut names = ["p10.png", "p2.png", "P1.png", "p002b.png", "１１.png", "3.png"].map(PathBuf::from);
        names.sort_by_key(|name| natural_key(name));
        assert_eq!(
            names,
            ["3.png", "１１.png", "P1.png", "p2.png", "p002b.png", "p10.png"].map(PathBuf::from)
        );
    }

    #[test]
    fn paths_print_as_python_paths() {
        for (given, printed) in [("scans/", "scans"), ("./a//b/./c", "a/b/c"), (".", "."), ("/x/", "/x")] {
            assert_eq!(normal_path(Path::new(given)), PathBuf::from(printed));
        }
    }
}
