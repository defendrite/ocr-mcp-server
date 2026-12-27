
use crate::model::OCRModels;

use crate::processor::{
    extract_crop,
    get_detected_boxes,
    preprocess_det_image,
    preprocess_rec_crop,
    TextBox,
};

use ort::value::Tensor;
use ndarray::Array2;

use std::error::Error;
use std::io;

// -------------------------
// Error Type
// -------------------------

type InferenceResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

// -------------------------
// OCR Result
// -------------------------

#[derive(Debug)]
pub struct OCRResult {
    pub boxes: Vec<TextBox>,
    pub texts: Vec<String>,
}

// -------------------------
// ndarray -> ONNX Tensor
// -------------------------

/// Convert an ndarray into an ONNX Runtime tensor.
///
/// This avoids ndarray version conflicts between
/// your application and the ort crate.
fn to_ort_tensor(
    shape: Vec<usize>,
    data: Vec<f32>,
) -> InferenceResult<Tensor<f32>> {

    Ok(Tensor::from_array((shape, data))?)
}

// -------------------------
// Main OCR Inference
// -------------------------

pub fn run_ocr(
    models: &OCRModels,
    image_bytes: &[u8],
) -> InferenceResult<OCRResult> {

    // -------------------------
    // 1. Detection Preprocessing
    // -------------------------

    let detection_input = preprocess_det_image(image_bytes)?;

    let original_w = detection_input.original_image.width();
    let original_h = detection_input.original_image.height();

    println!(
        "Processing image: {}x{}",
        original_w,
        original_h
    );

    // Convert ndarray into ONNX tensor without
    // relying on ort's ndarray version.
    let detection_shape = detection_input.tensor
        .shape()
        .to_vec();

    let detection_data = detection_input.tensor
        .iter()
        .copied()
        .collect::<Vec<f32>>();

    let detection_tensor = to_ort_tensor(
        detection_shape,
        detection_data,
    )?;

    // -------------------------
    // 2. Detection Inference
    // -------------------------

    let detection_output = {

        let mut session = models.det_session
            .lock()
            .map_err(|e| {
                io::Error::other(
                    format!("Detection session lock failed: {}", e)
                )
            })?;

        // Get input name through public accessor
        let input_name = session
            .inputs()[0]
            .name()
            .to_string();

        let outputs = session.run(
            ort::inputs![
                input_name.as_str() => detection_tensor
            ]
        )?;

        // Extract first output
        let (shape, data) =
            outputs[0].try_extract_tensor::<f32>()?;

        probability_map_to_array(
            &shape[..],
            data,
        )?
    };

    // -------------------------
    // 3. Extract Detection Boxes
    // -------------------------

    let boxes = get_detected_boxes(
        &detection_output,
        original_w,
        original_h,
    );

    println!("Detected {} text regions", boxes.len());

    // -------------------------
    // 4. Recognition
    // -------------------------

    let mut texts = Vec::new();

    for bbox in &boxes {

        // Extract crop
        let crop = match extract_crop(
            &detection_input.original_image,
            bbox,
        ) {
            Some(crop) => crop,
            None => continue,
        };

        // Recognition preprocessing
        let recognition_array = preprocess_rec_crop(&crop)?;

        let recognition_shape = recognition_array
            .shape()
            .to_vec();

        let recognition_data = recognition_array
            .iter()
            .copied()
            .collect::<Vec<f32>>();

        let recognition_tensor = to_ort_tensor(
            recognition_shape,
            recognition_data,
        )?;

        // Recognition inference
        let text = {

            let mut session = models.rec_session
                .lock()
                .map_err(|e| {
                    io::Error::other(
                        format!("Recognition session lock failed: {}", e)
                    )
                })?;

            let input_name = session
                .inputs()[0]
                .name()
                .to_string();

            let outputs = session.run(
                ort::inputs![
                    input_name.as_str() => recognition_tensor
                ]
            )?;

            let (shape, data) =
                outputs[0].try_extract_tensor::<f32>()?;

            decode_recognition(
                &shape[..],
                data,
                &models.char_list,
            )?
        };

        if !text.is_empty() {
            texts.push(text);
        }
    }

    // -------------------------
    // 5. Return Results
    // -------------------------

    Ok(OCRResult {
        boxes,
        texts,
    })
}

// -------------------------
// Detection Output Conversion
// -------------------------

fn probability_map_to_array(
    shape: &[i64],
    data: &[f32],
) -> InferenceResult<Array2<f32>> {

    if shape.len() < 2 {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid detection output dimensions",
            ).into()
        );
    }

    // Support [1, 1, H, W] and [1, H, W]
    let height = shape[shape.len() - 2] as usize;
    let width = shape[shape.len() - 1] as usize;

    if height == 0 || width == 0 {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Empty detection probability map",
            ).into()
        );
    }

    if shape.iter().any(|&dim| dim <= 0) {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid detection output shape",
            ).into()
        );
    }

    if data.len() != height * width {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Unexpected detection output shape: {:?}",
                    shape
                ),
            ).into()
        );
    }

    Ok(Array2::from_shape_vec(
        (height, width),
        data.to_vec(),
    )?)
}

// -------------------------
// Recognition Decoder
// -------------------------

/// Decode CTC recognition predictions.
///
/// Expected output: [1, sequence_length, classes]
pub fn decode_recognition(
    shape: &[i64],
    data: &[f32],
    char_list: &[String],
) -> InferenceResult<String> {

    if shape.len() != 3 || shape[0] != 1 {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Unexpected recognition output shape: {:?}",
                    shape
                ),
            ).into()
        );
    }

    let sequence_length = shape[1] as usize;
    let num_classes = shape[2] as usize;

    if sequence_length == 0 || num_classes == 0 {
        return Ok(String::new());
    }

    if data.len() != sequence_length * num_classes {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Recognition output data size mismatch",
            ).into()
        );
    }

    let mut result = String::new();

    let mut last_idx = 0usize;

    for timestep in 0..sequence_length {

        let start = timestep * num_classes;
        let end = start + num_classes;

        let values = &data[start..end];

        // Argmax
        let mut max_idx = 0usize;
        let mut max_value = f32::NEG_INFINITY;

        for (idx, &value) in values.iter().enumerate() {

            if value > max_value {
                max_value = value;
                max_idx = idx;
            }
        }

        // CTC decoding
        if max_idx != 0
            && max_idx != last_idx
            && max_idx < char_list.len()
        {
            result.push_str(&char_list[max_idx]);
        }

        last_idx = max_idx;
    }

    Ok(result)
}
