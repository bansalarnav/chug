//! CLI and server entrypoint for `chug`.
//!
//! Tokio owns the outer async layer (CLI streaming, graceful shutdown, and
//! future HTTP/SSE serving). GPU contexts, NCCL collectives, and inference
//! workers stay on dedicated synchronous OS threads behind channel handles.

use std::error::Error;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    println!("chug ready");
    Ok(())
}
