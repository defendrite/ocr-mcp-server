use ort::session::Session;
use reqwest::blocking::Client;
use reqwest::header::ETAG;
use serde_json::Value;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub struct OCRModel {
    #[allow(dead_code)]
    pub det_model_path: PathBuf,
    #[allow(dead_code)]
    pub det_config: Value,
    #[allow(dead_code)]
    pub rec_model_path: PathBuf,
    #[allow(dead_code)]
    pub rec_config: Value,
    pub char_list: Vec<String>,
    pub det_session: Mutex<Session>,
    pub rec_session: Mutex<Session>,
}
impl OCRModel {
    pub fn download(repo_id: &str, cache_dir: impl AsRef<Path>) -> Result<Self, String> {
        println!("Initializing Hugging Face download client...");

        let client = Client::new();

        let model_dir_path = cache_dir.as_ref().join(repo_id.replace("/", "--"));
        fs::create_dir_all(&model_dir_path).map_err(|err| err.to_string())?;

        let det_model_path = Self::sync_file(&client, &repo_id, "model.onnx", &model_dir_path)
            .map_err(|err| err.to_string())?;

        let det_config_path = Self::sync_file(&client, &repo_id, "config.json", &model_dir_path)
            .map_err(|err| err.to_string())?;

        let rec_model_path = Self::sync_file(&client, &repo_id, "rec.onnx", &model_dir_path)
            .map_err(|err| err.to_string())?;

        let rec_config_path =
            Self::sync_file(&client, &repo_id, "rec_config.json", &model_dir_path)
                .map_err(|err| err.to_string())?;

        let dict_list_path = Self::sync_file(&client, &repo_id, "dict.txt", &model_dir_path)
            .map_err(|err| err.to_string())?;

        println!("All OCR model files ready!");

        let det_config: Value = serde_json::from_str(
            &fs::read_to_string(&det_config_path).map_err(|err| err.to_string())?,
        )
        .map_err(|err| err.to_string())?;
        let rec_config: Value = serde_json::from_str(
            &fs::read_to_string(&rec_config_path).map_err(|err| err.to_string())?,
        )
        .map_err(|err| err.to_string())?;

        println!("Loading charset from the dictionary");

        let dict_content = fs::read_to_string(&dict_list_path).map_err(|err| err.to_string())?;

        let mut char_list: Vec<String> =
            dict_content.lines().map(|line| line.to_string()).collect();

        char_list.insert(0, String::new());

        println!("Total Chatset we have {}", char_list.len());

        println!("Initializing Onnx Runtime ");
        let env = ort::init()
            .with_telemetry(false)
            .build()
            .map_err(|err| err.to_string())?;
        let det_session = Session::builder(&env)
            .map_err(|err| err.to_string())?
            .commit_from_file(&det_model_path)
            .map_err(|err| err.to_string())?;
        let rec_session = Session::builder(&env)
            .map_err(|err| err.to_string())?
            .commit_from_file(&rec_model_path)
            .map_err(|err| err.to_string())?;

        Ok(OCRModel {
            det_model_path,
            det_config,
            rec_model_path,
            rec_config,
            char_list,
            det_session: Mutex::new(det_session),
            rec_session: Mutex::new(rec_session),
        })
    }

    /// Checks whether the local file matches the remote ETag.
    /// Downloads only if missing or outdated.
    fn sync_file(
        client: &Client,
        repo_id: &str,
        filename: &str,
        dest_dir: &Path,
    ) -> Result<PathBuf, Box<dyn Error>> {
        let url = format!(
            "https://huggingface.co{}/resolve/main/{}",
            repo_id, filename
        );

        let file_path = dest_dir.join(filename);
        let etag_path = dest_dir.join(format!("{}.etag", filename));

        // -------------------------
        // HEAD Request
        // -------------------------
        let head_resp = client.head(&url).send()?.error_for_status()?;
        let remote_etag = Self::extract_etag(head_resp.headers());

        // -------------------------
        // Check Local Cache
        // -------------------------
        if file_path.exists() {
            if let (Some(remote), Ok(local)) = (&remote_etag, fs::read_to_string(&etag_path)) {
                if local.trim() == remote {
                    println!("Up to date (cached): {}", filename);
                    return Ok(file_path);
                }
            }
        }

        // -------------------------
        // Download File
        // -------------------------
        let mut resp = client.get(&url).send()?.error_for_status()?;
        let total_size = resp.content_length().unwrap_or(0);
        let download_etag = Self::extract_etag(resp.headers()).or(remote_etag);

        // -------------------------
        // Temporary File & Progress Loop
        // -------------------------
        let temp_path = dest_dir.join(format!("{}.tmp", filename));
        let mut temp_file = File::create(&temp_path)?;

        let mut downloaded: u64 = 0;
        let mut buffer = [0u8; 8192]; // 8 KB chunks
        let bar_width = 30;

        loop {
            let bytes_read = resp.read(&mut buffer)?;
            if bytes_read == 0 {
                break;
            }
            temp_file.write_all(&buffer[..bytes_read])?;
            downloaded += bytes_read as u64;

            if total_size > 0 {
                let pct = (downloaded as f64 / total_size as f64) * 100.0;
                let filled = ((downloaded as f64 / total_size as f64) * bar_width as f64) as usize;
                let bar = format!("{}{}", "#".repeat(filled), "-".repeat(bar_width - filled));
                let dl_mb = downloaded as f64 / 1_048_576.0;
                let total_mb = total_size as f64 / 1_048_576.0;

                print!(
                    "\rDownloading {}: [{}] {:.1}% ({:.2}/{:.2} MB)",
                    filename, bar, pct, dl_mb, total_mb
                );
            } else {
                let dl_mb = downloaded as f64 / 1_048_576.0;
                print!("\rDownloading {}: {:.2} MB", filename, dl_mb);
            }
            io::stdout().flush()?;
        }

        println!(); // Move to next line after download finishes
        temp_file.flush()?;

        // Replace cached file
        fs::rename(&temp_path, &file_path)?;

        // -------------------------
        // Save ETag
        // -------------------------
        if let Some(etag) = download_etag {
            fs::write(&etag_path, etag)?;
        }

        Ok(file_path)
    }
    /// Extracts ETag from Hugging Face response headers.
    fn extract_etag(headers: &reqwest::header::HeaderMap) -> Option<String> {
        headers
            .get("x-linked-etag")
            .or_else(|| headers.get(ETAG))
            .and_then(|val| val.to_str().ok())
            .map(|s| s.trim_matches('"').to_string())
    }
}
