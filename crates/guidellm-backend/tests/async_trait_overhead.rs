//! Diagnostic measurement for `async_trait` dynamic dispatch.
//!
//! This test is ignored by default. Compare `Arc<dyn Backend>` calls against a
//! plain `async fn` so a future architecture decision (native async traits vs
//! boxed futures) has a rough baseline.
//!
//! ## WRITTEN BY AI ##

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use guidellm_backend::{Backend, BackendError, ScriptedBackend};

async fn native_validate() -> Result<(), BackendError> {
    Ok(())
}

/// Report ns/call for a boxed `async_trait` method and a plain async fn.
///
/// ## WRITTEN BY AI ##
#[tokio::test]
#[ignore = "perf measurement; run with --ignored --nocapture"]
async fn report_dynamic_dispatch_overhead() {
    const ITERATIONS: u32 = 1_000_000;
    const WARMUP: u32 = 10_000;

    let backend: Arc<dyn Backend> = Arc::new(ScriptedBackend::default());

    for _ in 0..WARMUP {
        black_box(backend.validate().await.ok());
        black_box(native_validate().await.ok());
    }

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        black_box(backend.validate().await.ok());
    }
    let dynamic = start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        black_box(native_validate().await.ok());
    }
    let native = start.elapsed();

    let dynamic_ns = dynamic.as_secs_f64() * 1e9 / f64::from(ITERATIONS);
    let native_ns = native.as_secs_f64() * 1e9 / f64::from(ITERATIONS);
    eprintln!(
        "async_trait dyn validate: {dynamic_ns:.1} ns/call; plain async fn: {native_ns:.1} ns/call; \
         delta: {:.1} ns/call",
        dynamic_ns - native_ns
    );
}
