# ocr-mcp-server

OCR MCP Server

Build and Run

```bash
cargo build --release
./target/release/ocr-mcp-server
```

Pull Docker Image and Run

```bash
docker pull ghcr.io/defendrite/ocr-mcp-server:latest
docker run -d -e PORT=9001 -p 9001:9001 ghcr.io/defendrite/ocr-mcp-server:latest
```

Tools :
`extract_text_from_image` - OCR of image

`extract_text_from_pdf` - OCR of scanned pdf document

## Technologies

- Rust
- rmcp
- Tokio
- Serde
- Model Context Protocol (MCP)

## Resources

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Rust](https://www.rust-lang.org/)
- [rmcp SDK](https://github.com/modelcontextprotocol/rust-sdk)
- [MCP Inspector](https://github.com/modelcontextprotocol/inspector)

```

```
