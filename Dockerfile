# Build stage
FROM rust:1-trixie AS builder

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN cargo build --release

# Runtime stage
FROM debian:trixie-slim

# Install CA certificates for secure outbound API/HTTPS calls
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy compiled binary
COPY --from=builder /app/target/release/ocr-mcp-server /usr/local/bin/ocr-mcp-server

RUN useradd --create-home defendrite

ENV MODEL_CACHE_DIR=/tmp/models_cache

USER defendrite
ENTRYPOINT ["ocr-mcp-server"]