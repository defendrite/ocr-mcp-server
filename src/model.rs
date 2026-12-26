use std::{error::Error, path::PathBuf};
use serde_json::Value;


pub struct OCRModel {
    pub det_model_path : PathBuf,
    pub det_config : Value,
    pub rec_model_path : PathBuf,
    pub rec_config : Value,
    pub char_list : Vec<String> 
}
impl OCRModel{
   
}