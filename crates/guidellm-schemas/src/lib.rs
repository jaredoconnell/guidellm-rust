//! Shared GuideLLM types for requests, responses, timings, and conversation graphs.

mod audio;
mod conversation;
mod metrics;
mod python_metrics;
mod request;
mod request_stats;
mod response;
mod sampler;
mod warnings;
mod window;

pub use audio::*;
pub use conversation::*;
pub use metrics::{
    evaluate_goodput, CompiledWindow, DistributionStats, GenerativeMetrics, GoodputOutcome,
    GoodputSlo, MetricRequestSets, MetricsAccumulator, ProgressSnapshot, PyDistribution,
    SloAttainmentSummary, StatusDistribution, StatusMetrics, ToolCallMetrics, TurnMetrics,
    TurnTotals,
};
pub use python_metrics::{
    compile_python_metrics, PythonGenerativeMetrics, PythonMetricSources, ScheduleDists,
};
pub use request::*;
pub use request_stats::{BenchmarkRequests, GenerativeRequestStats};
pub use response::*;
pub use sampler::{sample_optional_delay, FloatRangeSampler, IntegerRangeSampler};
pub use warnings::{
    default_warning_rules, BenchmarkWarning, MetricRef, WarningCheckComparison, WarningCheckGroup,
    WarningCheckMatch, WarningCheckNode, WarningCondition, WarningConditionOperator,
    WarningOperator, WarningRuleArgs, WarningStatistic, WarningUnit,
};
pub use window::{
    event_overlaps, resolve_measurement_window, MeasurementWindow, RequestSpan,
    TransientPhaseConfig, TransientPhaseMode,
};
