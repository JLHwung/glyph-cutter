//! Reading and writing image files as the Python package's Pillow does.

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{DynamicImage, ExtendedColorType, ImageEncoder};

use crate::raster::Rgb;

/// The format crops are written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpg",
            Format::Webp => "webp",
        }
    }
}

/// An image file as RGB. The content decides the format, not the file's name.
pub fn open(path: &Path) -> Result<Rgb> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode(&bytes).with_context(|| format!("cannot read image {}", path.display()))
}

pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return decode_jpeg(bytes);
    }
    if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let image = webp::Decoder::new(bytes).decode().ok_or_else(|| anyhow!("broken WebP data"))?;
        let (width, height) = (image.width() as usize, image.height() as usize);
        let data = if image.is_alpha() { drop_alpha(&image) } else { image.to_vec() };
        return Ok(Rgb::from_vec(width, height, data));
    }
    let image = image::load_from_memory(bytes)?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let data = match image {
        // Pillow keeps the high byte of 16-bit colour and clips 16-bit grey.
        DynamicImage::ImageRgb16(image) => image.into_raw().iter().map(|v| (v >> 8) as u8).collect(),
        DynamicImage::ImageRgba16(image) => {
            image.pixels().flat_map(|p| [p[0], p[1], p[2]].map(|v| (v >> 8) as u8)).collect()
        }
        DynamicImage::ImageLuma16(image) => {
            image.into_raw().iter().flat_map(|&v| [v.min(255) as u8; 3]).collect()
        }
        DynamicImage::ImageLumaA16(image) => image.pixels().flat_map(|p| [(p[0] >> 8) as u8; 3]).collect(),
        DynamicImage::ImageRgba8(image) => drop_alpha(&image),
        other => other.into_rgb8().into_raw(),
    };
    Ok(Rgb::from_vec(width, height, data))
}

fn drop_alpha(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
}

/// Whether a JPEG's header holds an Adobe marker, however much metadata comes before it.
fn has_adobe_marker(bytes: &[u8]) -> bool {
    let mut at = 2;
    while let Some(&[mark, kind, high, low]) = bytes.get(at..).and_then(|rest| rest.first_chunk()) {
        match (mark, kind) {
            // The image data begins, or the file ends.
            (0xff, 0xda | 0xd9) => return false,
            (0xff, 0xee) if bytes[at + 4..].starts_with(b"Adobe") => return true,
            // Markers without a length.
            (0xff, 0x01 | 0xd0..=0xd8) => at += 2,
            // Filling before a marker.
            (0xff, 0xff) => at += 1,
            (0xff, _) => at += 2 + u16::from_be_bytes([high, low]) as usize,
            _ => at += 1,
        }
    }
    false
}

fn decode_jpeg(bytes: &[u8]) -> Result<Rgb> {
    let mut reader = turbojpeg::Decompressor::new()?;
    // Pillow, too, reads a file whose decoder only warns.
    reader.set_accept_warnings(true);
    let header = reader.read_header(bytes)?;
    let (width, height) = (header.width, header.height);
    let cmyk = matches!(header.colorspace, turbojpeg::Colorspace::CMYK | turbojpeg::Colorspace::YCCK);
    let format = if cmyk { turbojpeg::PixelFormat::CMYK } else { turbojpeg::PixelFormat::RGB };
    let pitch = width * format.size();
    let mut data = vec![0; pitch * height];
    let target = turbojpeg::Image { pixels: &mut data[..], width, pitch, height, format };
    reader.decompress(bytes, target)?;
    if cmyk {
        // An Adobe marker means the inks are stored inverted.
        let inverted = has_adobe_marker(bytes);
        data = data
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                let ink = |v: u8| if inverted { 255 - v as i32 } else { v as i32 };
                let light = 255 - ink(p[3]);
                [p[0], p[1], p[2]].map(|v| {
                    let product = ink(v) * light + 128;
                    (light - (((product >> 8) + product) >> 8)).clamp(0, 255) as u8
                })
            })
            .collect();
    }
    Ok(Rgb::from_vec(width, height, data))
}

/// The bytes of a crop in `format`; `quality` is for JPEG and WebP.
pub fn encode(image: &Rgb, format: Format, quality: u8) -> Result<Vec<u8>> {
    let (width, height) = (image.width as u32, image.height as u32);
    match format {
        Format::Png => {
            let mut out = Cursor::new(Vec::new());
            // Pillow's `optimize` takes level 9, which is ten times slower for files 5% smaller.
            PngEncoder::new_with_quality(&mut out, CompressionType::Level(6), FilterType::Adaptive)
                .write_image(&image.data, width, height, ExtendedColorType::Rgb8)?;
            Ok(out.into_inner())
        }
        Format::Jpeg => encode_jpeg(image, quality, turbojpeg::Subsamp::None, true),
        Format::Webp => {
            let mut config = webp::WebPConfig::new().map_err(|()| anyhow!("no WebP encoder"))?;
            config.quality = quality as f32;
            config.method = 4;
            match webp::Encoder::from_rgb(&image.data, width, height).encode_advanced(&config) {
                Ok(bytes) => Ok(bytes.to_vec()),
                Err(error) => bail!("WebP encoding failed: {error:?}"),
            }
        }
    }
}

pub fn encode_jpeg(
    image: &Rgb,
    quality: u8,
    subsampling: turbojpeg::Subsamp,
    optimize: bool,
) -> Result<Vec<u8>> {
    let mut writer = turbojpeg::Compressor::new()?;
    writer.set_quality(quality as i32)?;
    writer.set_subsamp(subsampling)?;
    writer.set_optimize(optimize)?;
    Ok(writer.compress_to_vec(turbojpeg::Image {
        pixels: &image.data[..],
        width: image.width,
        pitch: image.width * 3,
        height: image.height,
        format: turbojpeg::PixelFormat::RGB,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_grey_with_alpha_keeps_its_high_byte() {
        let pixels: Vec<u8> =
            [255u16, 0, 256, 65535, 65535, 9].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut file = Cursor::new(Vec::new());
        PngEncoder::new(&mut file).write_image(&pixels, 3, 1, ExtendedColorType::La16).unwrap();
        assert_eq!(decode(&file.into_inner()).unwrap().data, [0, 0, 0, 1, 1, 1, 255, 255, 255]);
    }

    #[test]
    fn an_adobe_marker_counts_behind_long_metadata() {
        let inks: Vec<u8> = (0..16 * 16 * 4).map(|v| v as u8).collect();
        let near = turbojpeg::Compressor::new()
            .unwrap()
            .compress_to_vec(turbojpeg::Image {
                pixels: &inks[..],
                width: 16,
                pitch: 64,
                height: 16,
                format: turbojpeg::PixelFormat::CMYK,
            })
            .unwrap();
        assert!(has_adobe_marker(&near));
        let metadata = [&[0xff, 0xe1, 0xfd, 0xea][..], &[b'x'; 65_000]].concat();
        let far = [&near[..2], &metadata, &metadata, &near[2..]].concat();
        assert_eq!(decode(&far).unwrap().data, decode(&near).unwrap().data);
        let mut other = near;
        let at = other.windows(5).position(|w| w == b"Adobe").unwrap();
        other[at] = b'B';
        assert!(!has_adobe_marker(&other));
    }
}
