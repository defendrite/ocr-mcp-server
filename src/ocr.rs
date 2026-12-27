use base64::{Engine, engine::general_purpose::STANDARD};
use crate::{inference::run_ocr, model::OCRModel};
const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;
const MAX_PDF_BYTES: usize = 20 * 1024 * 1024;   // 20 MB

pub fn run_image_ocr(models:&OCRModel,image_base64:&str)->Result<String,String>{
    let image_bytes = decode_base64_with_limit(image_base64, MAX_IMAGE_BYTES,"IMAGE")?;
    let result = run_ocr(&models, &image_bytes).map_err(|err| format!("OCR Inference Failed Error : {}",err.to_string()))?;  
    
    if result.texts.len() == 0 {
        return Ok(format!("No text was detected in the image "))
    }
    let extracted_text = result.texts.join("\n");


    Ok(format!("OCR successfully detected!  \n\n 
        Total Text Regions in the image were {},\n\n 
        Extracted Text : {}
        ",result.boxes.len(),extracted_text))

}


pub fn run_pdf_ocr(models:&OCRModel,pdf_base64:&str)->Result<String,String>{
    let pdf_bytes = decode_base64_with_limit(pdf_base64, MAX_PDF_BYTES,"PDF")?;
    
    Ok("".to_string())

}

fn decode_base64_with_limit(
    base64_str : &str,
    max_bytes : usize,
    file_label :  &str
)-> Result<Vec<u8>,String>{
    let b64_data = base64_str.split_once(",").map(|(_,data)| data ).unwrap_or(base64_str).trim();
    let max_bytes_len_allowed = (max_bytes  *4/3) + 4;
    
    if b64_data.is_empty(){
        return Err(format!("{} file is empty ",file_label))
    }
    if b64_data.len() > max_bytes_len_allowed {
        return Err(
            format!("{} file is too big (exceeds the limit {} Mb)",file_label,max_bytes/(1024*1024))
        )
    }
    let bytes = STANDARD.decode(b64_data).map_err(|err| format!("Failed to decode base {} {}",file_label,err))?;
    if bytes.len() > max_bytes{
        return Err(
            format!("{} file is too big {} (exceeds the limit {} Mb)",file_label,bytes.len(),max_bytes/(1024*1024))
        )
    }
    Ok(bytes)
}