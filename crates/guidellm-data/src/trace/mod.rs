//! Trace replay datasets: one timing pipeline, one plugin per format.

mod formats;
mod load;
mod prompt;
mod session;

pub use load::load_trace_graphs;
