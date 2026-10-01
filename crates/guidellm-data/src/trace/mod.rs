//! Trace replay datasets: one timing pipeline, one plugin per format.

mod formats;
pub(crate) mod load;
mod prompt;
mod session;

pub use load::{load_pooling_graphs, load_trace_graphs};
