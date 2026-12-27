use std::io::Cursor;

use crate::{inference::run_ocr, model::OCRModel};
use base64::{Engine, engine::general_purpose::STANDARD};
use hayro::{RenderCache, hayro_syntax::Pdf, render, vello_cpu::color::palette::css::WHITE};
const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
const MAX_PDF_BYTES: usize = 20 * 1024 * 1024; // 20 MB
const MAX_PDF_PAGES: usize = 100;

pub fn run_image_ocr(models: &OCRModel, image_base64: &str) -> Result<String, String> {
    let image_bytes = decode_base64_with_limit(image_base64, MAX_IMAGE_BYTES, "IMAGE")?;
    let result = run_ocr(&models, &image_bytes)
        .map_err(|err| format!("OCR Inference Failed Error : {}", err.to_string()))?;

    if result.texts.len() == 0 {
        return Ok(format!("No text was detected in the image "));
    }
    let extracted_text = result.texts.join("\n");

    Ok(format!(
        "OCR successfully detected!  \n\n 
        Total Text Regions in the image were {},\n\n 
        Extracted Text : {}
        ",
        result.boxes.len(),
        extracted_text
    ))
}

pub fn run_pdf_ocr(models: &OCRModel, pdf_base64: &str) -> Result<String, String> {
    let pdf_bytes = decode_base64_with_limit(pdf_base64, MAX_PDF_BYTES, "PDF")?;
    let pdf = Pdf::new(pdf_bytes)
        .map_err(|err| format!("Failed to parse a PDF from the bytes {}", err))?;

    let pages = pdf.pages();
    let page_count = pages.len();
    if page_count == 0 {
        return Err(format!("PDF contains no pages"));
    }
    if page_count > MAX_PDF_PAGES {
        return Err(format!(
            "PDF contains too many pages Max Limit is {}",
            MAX_PDF_PAGES
        ));
    }
    let mut all_results: Vec<String> = Vec::new();

    let cache = RenderCache::new();

    for (page_index, page) in pages.iter().enumerate() {
        let pixmap = render(
            page,
            &cache,
            &hayro::hayro_interpret::InterpreterSettings::default(),
            &hayro::RenderSettings::default(),
            &hayro::PixmapSettings {
                x_scale: 2.78,
                y_scale: 2.78,
                bg_color: WHITE,
            },
        );

        let width = u32::from(pixmap.width());
        let height = u32::from(pixmap.height());

        let image_data = pixmap.data_as_u8_slice().to_vec();

        let image = image::RgbaImage::from_raw(width, height, image_data)
            .ok_or_else(|| format!("Failed to create a image for page {}", page_index))?;

        let mut image_bytes: Vec<u8> = Vec::new();
        image::DynamicImage::ImageRgba8(image)
            .write_to(&mut Cursor::new(&mut image_bytes), image::ImageFormat::Png)
            .map_err(|err| {
                format!(
                    "Failed to encode the image as png for page {} because of error {}",
                    page_index,
                    err.to_string()
                )
            })?;

        let result = run_ocr(&models, &image_bytes)
            .map_err(|err| format!("OCR Inference Failed Error : {}", err.to_string()))?;

        if result.texts.is_empty() {
            return Ok(format!(
                "No text was detected in the pdf page {} ",
                page_index
            ));
        }
        let extracted_text = if result.texts.is_empty() {
            "No text was found on this page".to_string()
        } else {
            result.texts.join("\n")
        };

        all_results.push(format!(
            "
            \n\n============ PAGE {} ==============\n\n 
            Total Text Regions Detected : {}\n\n 
            Extracted Text : {}\n",
            page_index,
            result.boxes.len(),
            extracted_text
        ));
    }

    Ok(format!(
        "OCR successfully detected!  \n\n 
        Total Pages in the PDF File {},\n\n 
        Extracted Text : {}
        ",
        page_count,
        all_results.join("\n")
    ))
}

fn decode_base64_with_limit(
    base64_str: &str,
    max_bytes: usize,
    file_label: &str,
) -> Result<Vec<u8>, String> {
    let b64_data = base64_str
        .split_once(",")
        .map(|(_, data)| data)
        .unwrap_or(base64_str)
        .trim();
    let max_bytes_len_allowed = (max_bytes * 4 / 3) + 4;

    if b64_data.is_empty() {
        return Err(format!("{} file is empty ", file_label));
    }
    if b64_data.len() > max_bytes_len_allowed {
        return Err(format!(
            "{} file is too big (exceeds the limit {} Mb)",
            file_label,
            max_bytes / (1024 * 1024)
        ));
    }
    let bytes = STANDARD
        .decode(b64_data)
        .map_err(|err| format!("Failed to decode base {} {}", file_label, err))?;
    if bytes.len() > max_bytes {
        return Err(format!(
            "{} file is too big {} (exceeds the limit {} Mb)",
            file_label,
            bytes.len(),
            max_bytes / (1024 * 1024)
        ));
    }
    Ok(bytes)
}
