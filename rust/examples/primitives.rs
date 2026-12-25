//! Writes the output of every image primitive over a raw RGB image, for `tools/parity.py primitives`.
//!
//! `primitives <raw rgb file> <width> <height> <output directory>`

use glyph_cutter::cv;
use glyph_cutter::num::Histogram;
use glyph_cutter::raster::{Filter, Rgb};
use std::path::Path;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (w, h): (usize, usize) = (args[1].parse().expect("width"), args[2].parse().expect("height"));
    let out = Path::new(&args[3]);
    let rgb = Rgb::from_vec(w, h, std::fs::read(&args[0])?);
    let save = |name: &str, data: &[u8]| std::fs::write(out.join(name), data);

    let gray = rgb.to_gray();
    save("pil_gray", &gray.data)?;
    save("pil_median3", &gray.median3().data)?;
    save("pil_lanczos_down", &rgb.resize(w / 3, h / 4, Filter::Lanczos).data)?;
    save("pil_lanczos_up", &rgb.resize(w * 5 / 3, h * 5 / 3, Filter::Lanczos).data)?;
    save("pil_bicubic", &rgb.resize(w.min(128), h.min(128), Filter::Bicubic).data)?;
    save("pil_bilinear", &gray.resize(96, 96, Filter::Bilinear).data)?;

    let cv_gray = cv::rgb_to_gray(&rgb);
    save("cv_gray", &cv_gray.data)?;
    save("cv_lab", &cv::rgb_to_lab(&rgb).data)?;
    save("cv_area", &cv::resize_area(&rgb, w * 10 / 23, h * 10 / 23).data)?;
    let even = gray.crop(0, 0, w / 6 * 6, h / 6 * 6);
    save("cv_area_2", &cv::resize_area(&even, even.width / 2, even.height / 2).data)?;
    save("cv_area_3", &cv::resize_area(&even, even.width / 3, even.height / 3).data)?;
    let small = cv::resize_area(&gray, w / 2, h / 2);
    save("cv_linear", &cv::resize_linear(&small, w, h).data)?;
    save("cv_cubic", &cv::resize_cubic(&rgb, w * 13 / 10, h * 13 / 10).data)?;
    save("cv_median31", &cv::median_blur(&small, 31).data)?;
    let ink = cv::adaptive_ink(&cv_gray, (w.min(h) / 20) | 1, 12);
    save("cv_adaptive", &ink.data)?;
    save("cv_erode", &cv::erode(&cv_gray, 3, 1).data)?;
    save("cv_dilate", &cv::dilate(&cv_gray, 5, 4).data)?;
    save("cv_open", &cv::open(&ink, 25, 1).data)?;
    save("cv_open_even", &cv::open(&ink, 1, 26).data)?;
    save("cv_close", &cv::close(&ink, 9, 9).data)?;
    let threshold = cv::otsu(&Histogram::of(gray.data.iter().copied().filter(|&v| v > 12)));
    save("cv_otsu", threshold.to_string().as_bytes())?;
    let (labels, parts) = cv::components(&ink);
    save("cv_labels", &labels.iter().flat_map(|l| l.to_le_bytes()).collect::<Vec<_>>())?;
    let lines: Vec<String> =
        parts.iter().map(|p| format!("{} {} {} {} {}", p.left, p.top, p.right, p.bottom, p.area)).collect();
    save("cv_components", lines.join("\n").as_bytes())
}
