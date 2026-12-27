use base64::{Engine, engine::general_purpose::STANDARD};
use crate::model::OCRModel;
const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

pub fn run_ocr(models:OCRModel,image_base_64:&str)->Result<String,String>{
    let image_bytes = decode_base64_with_limit(image_base_64, MAX_IMAGE_BYTES,"IMAGE")?;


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