//! Synthetic text dataset generation emitting conversation DAG payloads.

mod sampler;
mod synthetic;
mod trace;

pub use sampler::*;
pub use synthetic::*;
pub use trace::load_pooling_graphs;
pub use trace::load_trace_graphs;
