use std::sync::Arc;

use axum::{Json, Router, routing::get};
use rmcp::{
    handler::server::wrapper::Parameters,
    schemars, tool, tool_router,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use serde::{Deserialize, Serialize};

use crate::model::OCRModel;
mod model;
mod ocr;
mod processor;
mod inference;
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct HelloParams {
    name: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ImageOCRParams {
    image_base64: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct PDFOCRParams {
    pdf_base64: String,
}
// -------------------------
// MCP Server
// -------------------------

#[derive(Clone)]
struct OCRServer{
    models : Arc<OCRModel>
}

#[tool_router(server_handler)]
impl OCRServer {
     #[tool(description = "Say hello to a user")]
    fn say_hello(
        &self,
        Parameters(HelloParams { name }): Parameters<HelloParams>,
    ) -> Result<String,String> {
        Ok(format!("Hello, {}! Welcome to Rust MCP Server.", name))
    }

     #[tool(description = "Extracts Text from the image  if it contains any text, using OCR")]
    fn extract_text_from_image(
        &self,
        Parameters(ImageOCRParams { image_base64 }): Parameters<ImageOCRParams>,
    ) -> Result<String,String> {
        ocr::run_image_ocr(&self.models, &image_base64)
    }
    #[tool(description = "Extracts Text from the pdf if it contains any text, using OCR")]
    fn extract_text_from_pdf(
        &self,
        Parameters(PDFOCRParams { pdf_base64 }): Parameters<PDFOCRParams>,
    ) -> Result<String,String> {
        ocr::run_pdf_ocr(&self.models, &pdf_base64)
    }
  
}

// -------------------------
// HTTP Response Models
// -------------------------

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
}

#[derive(Serialize)]
struct ServerInfo {
    name: &'static str,
    version: &'static str,
    description: &'static str,
    transport: &'static str,
    endpoints: Endpoints,
}

#[derive(Serialize)]
struct Endpoints {
    health: &'static str,
    mcp: &'static str,
}

// -------------------------
// HTTP Endpoints
// -------------------------

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service: "ocr-mcp-server",
    })
}

async fn root() -> Json<ServerInfo> {
    Json(ServerInfo {
        name: "ocr-mcp-server",
        version: "1.0.0",
        description: "OCR MCP Server ",
        transport: "streamable-http",
        endpoints: Endpoints {
            health: "/health",
            mcp: "/mcp",
        },
    })
}

// -------------------------
// Main
// -------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Configure MCP HTTP service
    let repo_id : String =  std::env::var("MODEL_CACHE_DIR").unwrap_or_else(|_| "/defendrite/paddle-ocr".to_string()); 
    let cache_dir = std::env::var("MODEL_CACHE_DIR").unwrap_or_else(|_| "./models_cache".to_string());
    
    println!("Checking/downloading OCR models...");
    let models = tokio::task::spawn_blocking(move || {
        OCRModel::download(&repo_id, &cache_dir)
    }).await??;
    let models = Arc::new(models);



    let mcp_service = StreamableHttpService::new(
        move || {
            Ok(OCRServer{
            models : Arc::clone(&models)
        })
        },
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default(),
    );


    // Build Axum application
    let app = Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .nest_service("/mcp", mcp_service);

    // Start HTTP server
    let port = std::env::var("PORT").unwrap_or_else(|_| "8080".to_string());
    let address = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&address).await?;

    eprintln!("MCP Server started successfully!");
    eprintln!("HTTP server listening on {}", &address);
    eprintln!("Health endpoint: http://localhost:8080/health");
    eprintln!("MCP endpoint: http://localhost:8080/mcp");

    axum::serve(listener, app).await?;

    Ok(())
}
