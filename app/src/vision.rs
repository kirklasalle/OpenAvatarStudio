//! Opt-In Multimodal Vision Image Encoding (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Encodes user-attached images or
//! single-turn viewport snapshots into compact JPEG base64 attachments strictly
//! when the user enables Vision in Tab 7 (`vision_enabled: false` by default).

use crate::export::encode_base64;
use image::DynamicImage;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const MAX_VISION_INPUT_BYTES: u64 = 25 * 1024 * 1024;
pub const DEFAULT_VISION_MAX_DIM: u32 = 384;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub mime_type: String,
    pub base64_data: String,
    pub width: u32,
    pub height: u32,
    pub label: String,
}

impl ImageAttachment {
    pub fn data_uri(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.base64_data)
    }
}

pub fn encode_dynamic_image_attachment(
    img: DynamicImage,
    max_dim: u32,
    label: impl Into<String>,
) -> Result<ImageAttachment, String> {
    let cap = max_dim.clamp(64, 1024);
    let resized = if img.width() > cap || img.height() > cap {
        img.resize(cap, cap, FilterType::Triangle)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    let (width, height) = rgb.dimensions();
    let mut jpeg_bytes = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut jpeg_bytes, 82);
    enc.encode_image(&rgb)
        .map_err(|e| format!("JPEG encoding failed: {e}"))?;
    Ok(ImageAttachment {
        mime_type: "image/jpeg".to_string(),
        base64_data: encode_base64(&jpeg_bytes),
        width,
        height,
        label: label.into(),
    })
}

pub fn load_image_attachment_from_path(path: &Path, max_dim: u32) -> Result<ImageAttachment, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat image '{}': {e}", path.display()))?;
    if meta.len() > MAX_VISION_INPUT_BYTES {
        return Err(format!(
            "image exceeds maximum allowed size ({MAX_VISION_INPUT_BYTES} bytes)"
        ));
    }
    let img = image::open(path)
        .map_err(|e| format!("failed decoding image '{}': {e}", path.display()))?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image")
        .to_string();
    encode_dynamic_image_attachment(img, max_dim, label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::decode_base64;

    #[test]
    fn downscales_and_encodes_valid_jpeg_attachment() {
        let rgb = image::RgbImage::from_pixel(800, 400, image::Rgb([180, 120, 90]));
        let att = encode_dynamic_image_attachment(DynamicImage::ImageRgb8(rgb), DEFAULT_VISION_MAX_DIM, "snap")
            .unwrap();
        assert_eq!(att.mime_type, "image/jpeg");
        assert_eq!(att.width, 384);
        assert_eq!(att.height, 192);
        let decoded = decode_base64(&att.base64_data).unwrap();
        assert!(decoded.len() > 2 && decoded[0] == 0xFF && decoded[1] == 0xD8);
        assert!(load_image_attachment_from_path(Path::new("nonexistent_vision_img.png"), 384).is_err());
    }
}
