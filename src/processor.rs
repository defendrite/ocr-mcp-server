
use image::{
    imageops::FilterType,
    ImageBuffer,
    Rgb,
    RgbImage,
};
use ndarray::{Array2, Array4};
use std::collections::VecDeque;
use std::error::Error;
use std::io;

// -------------------------
// Types
// -------------------------

pub type ImageResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Debug)]
pub struct DetectionInput {
    /// Detection tensor: [1, 3, height, width]
    pub tensor: Array4<f32>,

    /// Original decoded image.
    pub original_image: RgbImage,
}

#[derive(Debug, Clone, Copy)]
pub struct TextBox {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
}

// -------------------------
// Detection Preprocessing
// -------------------------

/// Decode and preprocess an image for the detection model.
pub fn preprocess_det_image(
    image_bytes: &[u8],
) -> ImageResult<DetectionInput> {

    // Decode image
    let original_image = image::load_from_memory(image_bytes)?
        .to_rgb8();

    let (original_w, original_h) = original_image.dimensions();

    if original_w == 0 || original_h == 0 {
        return Err(
            io::Error::new(io::ErrorKind::InvalidData, "Empty image").into()
        );
    }

    // Calculate resize ratio
    let max_dimension = original_w.max(original_h) as f32;

    let ratio = (960.0 / max_dimension).min(1.0);

    // Resize dimensions to multiples of 32
    let new_h = (
        ((original_h as f32 * ratio / 32.0).round() as u32) * 32
    ).max(32);

    let new_w = (
        ((original_w as f32 * ratio / 32.0).round() as u32) * 32
    ).max(32);

    // Resize image
    let resized = image::imageops::resize(
        &original_image,
        new_w,
        new_h,
        FilterType::Triangle,
    );

    // ImageNet normalization values
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];

    // Create NCHW tensor
    let mut tensor = Array4::<f32>::zeros((
        1,
        3,
        new_h as usize,
        new_w as usize,
    ));

    for y in 0..new_h {
        for x in 0..new_w {

            let pixel = resized.get_pixel(x, y);

            // OpenCV imdecode produces BGR.
            // Preserve that channel order to match the Python code.
            let bgr = [
                pixel[2] as f32,
                pixel[1] as f32,
                pixel[0] as f32,
            ];

            for c in 0..3 {
                let normalized = (
                    bgr[c] / 255.0 - mean[c]
                ) / std[c];

                tensor[[0, c, y as usize, x as usize]] =
                    normalized;
            }
        }
    }

    Ok(DetectionInput {
        tensor,
        original_image,
    })
}

// -------------------------
// Detection Box Extraction
// -------------------------

/// Extract text bounding boxes from a detection probability map.
///
/// This uses connected components on the thresholded probability map.
/// It is a lightweight approximation of OpenCV contour extraction.
pub fn get_detected_boxes(
    prob_map: &Array2<f32>,
    original_w: u32,
    original_h: u32,
) -> Vec<TextBox> {

    let (map_h, map_w) = prob_map.dim();

    if map_h == 0 || map_w == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; map_h * map_w];

    let mut boxes = Vec::new();

    for y in 0..map_h {
        for x in 0..map_w {

            let index = y * map_w + x;

            // Threshold probability map
            if visited[index] || prob_map[[y, x]] <= 0.3 {
                continue;
            }

            let mut queue = VecDeque::new();
            queue.push_back((y, x));

            visited[index] = true;

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;

            let mut pixel_count = 0usize;
            let mut probability_sum = 0.0_f32;

            // Connected component search
            while let Some((cy, cx)) = queue.pop_front() {

                pixel_count += 1;
                probability_sum += prob_map[[cy, cx]];

                min_x = min_x.min(cx);
                max_x = max_x.max(cx);

                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                // 8-connected neighborhood
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {

                        if dx == 0 && dy == 0 {
                            continue;
                        }

                        let ny = cy as isize + dy;
                        let nx = cx as isize + dx;

                        if ny < 0 || nx < 0 {
                            continue;
                        }

                        let ny = ny as usize;
                        let nx = nx as usize;

                        if ny >= map_h || nx >= map_w {
                            continue;
                        }

                        let next_index = ny * map_w + nx;

                        if !visited[next_index]
                            && prob_map[[ny, nx]] > 0.3
                        {
                            visited[next_index] = true;
                            queue.push_back((ny, nx));
                        }
                    }
                }
            }

            // Ignore tiny components
            if pixel_count < 3 {
                continue;
            }

            let mean_probability =
                probability_sum / pixel_count as f32;

            // Confidence filtering
            if mean_probability < 0.6 {
                continue;
            }

            // Scale coordinates to original image
            let x1 = (min_x as f32 * original_w as f32
                / map_w as f32) as u32;

            let y1 = (min_y as f32 * original_h as f32
                / map_h as f32) as u32;

            let x2 = ((max_x + 1) as f32 * original_w as f32
                / map_w as f32) as u32;

            let y2 = ((max_y + 1) as f32 * original_h as f32
                / map_h as f32) as u32;

            boxes.push(TextBox {
                x1,
                y1,
                x2: x2.min(original_w),
                y2: y2.min(original_h),
            });
        }
    }

    // Sort boxes top-to-bottom, then left-to-right
    boxes.sort_by_key(|b| (b.y1, b.x1));

    boxes
}

// -------------------------
// Crop Extraction
// -------------------------

/// Extract a text region from the original image.
pub fn extract_crop(
    image: &RgbImage,
    bbox: &TextBox,
) -> Option<RgbImage> {

    let x1 = bbox.x1.min(image.width());
    let y1 = bbox.y1.min(image.height());

    let x2 = bbox.x2.min(image.width());
    let y2 = bbox.y2.min(image.height());

    if x2 <= x1 || y2 <= y1 {
        return None;
    }

    Some(
        image::imageops::crop_imm(
            image,
            x1,
            y1,
            x2 - x1,
            y2 - y1,
        )
        .to_image()
    )
}

// -------------------------
// Recognition Preprocessing
// -------------------------

/// Preprocess a detected text crop for the recognition model.
///
/// Output tensor: [1, 3, 48, width]
pub fn preprocess_rec_crop(
    crop: &RgbImage,
) -> ImageResult<Array4<f32>> {

    let (original_w, original_h) = crop.dimensions();

    if original_w == 0 || original_h == 0 {
        return Err(
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Empty recognition crop",
            ).into()
        );
    }

    let target_h = 48u32;

    // Preserve aspect ratio
    let target_w = (
        target_h as f32 * original_w as f32
            / original_h as f32
    ).max(32.0) as u32;

    // Resize crop
    let resized = image::imageops::resize(
        crop,
        target_w,
        target_h,
        FilterType::Triangle,
    );

    let mut tensor = Array4::<f32>::zeros((
        1,
        3,
        target_h as usize,
        target_w as usize,
    ));

    // Convert HWC to CHW and normalize
    for y in 0..target_h {
        for x in 0..target_w {

            let pixel = resized.get_pixel(x, y);

            // Preserve OpenCV BGR channel ordering.
            let bgr = [
                pixel[2] as f32,
                pixel[1] as f32,
                pixel[0] as f32,
            ];

            for c in 0..3 {
                let normalized = (
                    bgr[c] / 255.0 - 0.5
                ) / 0.5;

                tensor[[0, c, y as usize, x as usize]] =
                    normalized;
            }
        }
    }

    Ok(tensor)
}
