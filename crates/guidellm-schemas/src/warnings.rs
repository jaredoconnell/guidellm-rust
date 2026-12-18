//! Post-benchmark warning rules and records matching upstream GuideLLM.
//!
//! A rule resolves dotted metric paths, compares them with targets, and can
//! combine comparisons with `all` / `any` groups. The types here are shared by
//! the config, report, and analyzer crates.

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Summary read from a distribution metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WarningStatistic {
    /// The typical sample; does not grow with run length.
    #[default]
    Mean,
    /// The largest sample.
    Max,
    /// The 95th percentile.
    P95,
    /// The total across every sample.
    Sum,
}

impl WarningStatistic {
    /// Serialized spelling, also used in user-facing messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Max => "max",
            Self::P95 => "p95",
            Self::Sum => "sum",
        }
    }
}

/// How the children of a check group combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WarningCheckMatch {
    /// Every child must pass.
    #[default]
    All,
    /// At least one child must pass.
    Any,
}

/// Unit recorded on a warning's observed and target values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WarningUnit {
    /// The observed value is a ratio of two metrics.
    Ratio,
    /// The observed value is a duration in seconds.
    Seconds,
    /// The metric is true or false.
    Boolean,
    /// The metric is a count.
    Count,
}

/// Comparison operator shared by warning conditions and metric checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WarningOperator {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than.
    #[default]
    Gt,
    /// Greater than or equal.
    Ge,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
}

impl WarningOperator {
    /// Serialized spelling, also used in user-facing messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Le => "le",
        }
    }
}

/// Operator accepted by a `when` condition; upstream restricts it to eq/ne.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WarningConditionOperator {
    /// Equal.
    #[default]
    Eq,
    /// Not equal.
    Ne,
}

/// A dotted path into the compiled metric schemas, and which summary to read.
///
/// Unknown keys are rejected, matching the nested check models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricRef {
    /// Dotted path, such as `generation_delay` or `request_latency.total`.
    pub name: String,
    /// Summary read when the path ends on a distribution.
    #[serde(default)]
    pub statistic: WarningStatistic,
    /// Multiplier applied before comparing, such as `0.001` for milliseconds.
    #[serde(default = "default_scale")]
    pub scale: f64,
}

fn default_scale() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Requires a compiled path to match a value before a rule runs.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WarningCondition {
    /// Dotted path compared to the configured value.
    pub name: String,
    /// Whether the path must equal or not equal `value`.
    #[serde(skip_serializing_if = "condition_operator_is_eq")]
    pub operator: WarningConditionOperator,
    /// Value the path is compared with.
    pub value: Value,
}

fn condition_operator_is_eq(operator: &WarningConditionOperator) -> bool {
    *operator == WarningConditionOperator::Eq
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWarningCondition {
    name: String,
    #[serde(default)]
    operator: WarningConditionOperator,
    value: Value,
}

impl<'de> Deserialize<'de> for WarningCondition {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawWarningCondition::deserialize(deserializer)?;
        if !matches!(
            raw.value,
            Value::String(_) | Value::Bool(_) | Value::Number(_)
        ) {
            return Err(de::Error::custom(
                "condition value must be a string, number, or boolean",
            ));
        }
        Ok(Self {
            name: raw.name,
            operator: raw.operator,
            value: raw.value,
        })
    }
}

/// One metric compared with an optional baseline and a target.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WarningCheckComparison {
    /// Metric the comparison reads.
    pub metric: MetricRef,
    /// When set, the comparison uses `metric / relative_to`.
    pub relative_to: Option<MetricRef>,
    /// How the observed value is compared with `target`.
    #[serde(default, skip_serializing_if = "operator_is_gt")]
    pub operator: WarningOperator,
    /// Number the observed value is compared against.
    pub target: f64,
}

fn operator_is_gt(operator: &WarningOperator) -> bool {
    *operator == WarningOperator::Gt
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWarningCheckComparison {
    metric: MetricRef,
    #[serde(default)]
    relative_to: Option<MetricRef>,
    #[serde(default)]
    operator: WarningOperator,
    target: f64,
}

impl<'de> Deserialize<'de> for WarningCheckComparison {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawWarningCheckComparison::deserialize(deserializer)?;
        Ok(Self {
            metric: raw.metric,
            relative_to: raw.relative_to,
            operator: raw.operator,
            target: raw.target,
        })
    }
}

/// Combines child checks with `all` or `any`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WarningCheckGroup {
    /// Whether every child must pass, or any one child.
    #[serde(rename = "match")]
    pub match_: WarningCheckMatch,
    /// Nested comparisons or groups.
    pub checks: Vec<WarningCheckNode>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWarningCheckGroup {
    #[serde(rename = "match", default)]
    match_: WarningCheckMatch,
    checks: Vec<WarningCheckNode>,
}

impl<'de> Deserialize<'de> for WarningCheckGroup {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawWarningCheckGroup::deserialize(deserializer)?;
        if raw.checks.is_empty() {
            return Err(de::Error::custom("checks must not be empty"));
        }
        Ok(Self {
            match_: raw.match_,
            checks: raw.checks,
        })
    }
}

/// One node in a rule's check tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WarningCheckNode {
    /// A single metric comparison.
    Comparison(WarningCheckComparison),
    /// A group of nested checks.
    Group(WarningCheckGroup),
}

/// A post-benchmark warning defined by a tree of metric comparisons.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WarningRuleArgs {
    /// Whether this rule is reported when its comparison passes.
    pub enabled: bool,
    /// Free-form tag stored on the warning.
    pub code: String,
    /// Top-level metric when `checks` is omitted.
    pub metric: Option<MetricRef>,
    /// Top-level baseline when `checks` is omitted.
    pub relative_to: Option<MetricRef>,
    /// Top-level comparison operator when `checks` is omitted.
    #[serde(skip_serializing_if = "operator_is_none_or_gt")]
    pub operator: Option<WarningOperator>,
    /// Top-level target when `checks` is omitted.
    pub target: Option<f64>,
    /// Comparison or group that defines when the rule fires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checks: Option<WarningCheckNode>,
    /// Extra context printed with the warning.
    pub note: String,
    /// When set, the rule runs only if this path matches the given value.
    pub when: Option<WarningCondition>,
}

fn operator_is_none_or_gt(operator: &Option<WarningOperator>) -> bool {
    matches!(operator, None | Some(WarningOperator::Gt))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWarningRuleArgs {
    #[serde(default = "default_true")]
    enabled: bool,
    code: String,
    #[serde(default)]
    metric: Option<MetricRef>,
    #[serde(default)]
    relative_to: Option<MetricRef>,
    #[serde(default)]
    operator: Option<WarningOperator>,
    #[serde(default)]
    target: Option<f64>,
    #[serde(default)]
    checks: Option<WarningCheckNode>,
    #[serde(default)]
    note: String,
    #[serde(default)]
    when: Option<WarningCondition>,
}

impl<'de> Deserialize<'de> for WarningRuleArgs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawWarningRuleArgs::deserialize(deserializer)?;
        let has_shorthand = raw.metric.is_some()
            || raw.relative_to.is_some()
            || raw.operator.is_some()
            || raw.target.is_some();
        if raw.checks.is_some() {
            if has_shorthand {
                return Err(de::Error::custom(
                    "set checks or top-level metric/operator/target, not both",
                ));
            }
        } else if raw.metric.is_none() || raw.target.is_none() {
            return Err(de::Error::custom(
                "metric and target are required when checks is omitted",
            ));
        }
        Ok(Self {
            enabled: raw.enabled,
            code: raw.code,
            metric: raw.metric,
            relative_to: raw.relative_to,
            operator: raw.operator,
            target: raw.target,
            checks: raw.checks,
            note: raw.note,
            when: raw.when,
        })
    }
}

impl WarningRuleArgs {
    /// Return the check tree the analyzer should evaluate.
    ///
    /// Uses the explicit `checks` tree when set, otherwise builds a comparison
    /// from the top-level shorthand.
    pub fn effective_checks(&self) -> Option<WarningCheckNode> {
        if let Some(checks) = &self.checks {
            return Some(checks.clone());
        }
        let (metric, target) = (self.metric.as_ref()?, self.target?);
        Some(WarningCheckNode::Comparison(WarningCheckComparison {
            metric: metric.clone(),
            relative_to: self.relative_to.clone(),
            operator: self.operator.unwrap_or(WarningOperator::Gt),
            target,
        }))
    }
}

/// One post-benchmark warning, with the measurement that triggered it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkWarning {
    /// Stable identifier for this warning.
    pub code: String,
    /// User-facing description of what went wrong.
    pub message: String,
    /// Observed value compared with the target.
    pub observed: f64,
    /// Operator that passed between `observed` and `target`.
    #[serde(default)]
    pub operator: WarningOperator,
    /// Configured value the observed value was compared against.
    pub target: f64,
    /// Unit of `observed` and `target`.
    pub unit: WarningUnit,
    /// Number of samples in the rule's primary metric.
    pub sample_count: u64,
    /// Extra context from the rule.
    #[serde(default)]
    pub note: String,
}

fn metric(name: &str, statistic: WarningStatistic) -> MetricRef {
    MetricRef {
        name: name.into(),
        statistic,
        scale: 1.0,
    }
}

fn scaled_metric(name: &str, statistic: WarningStatistic, scale: f64) -> MetricRef {
    MetricRef {
        name: name.into(),
        statistic,
        scale,
    }
}

fn comparison(
    metric: MetricRef,
    relative_to: Option<MetricRef>,
    target: f64,
) -> WarningCheckComparison {
    WarningCheckComparison {
        metric,
        relative_to,
        operator: WarningOperator::Gt,
        target,
    }
}

fn group(match_: WarningCheckMatch, checks: Vec<WarningCheckNode>) -> WarningCheckGroup {
    WarningCheckGroup { match_, checks }
}

fn shorthand(
    code: &str,
    metric: MetricRef,
    relative_to: Option<MetricRef>,
    operator: Option<WarningOperator>,
    target: f64,
    when: Option<WarningCondition>,
    note: &str,
) -> WarningRuleArgs {
    WarningRuleArgs {
        enabled: true,
        code: code.into(),
        metric: Some(metric),
        relative_to,
        operator,
        target: Some(target),
        checks: None,
        note: note.into(),
        when,
    }
}

fn group_rule(
    code: &str,
    checks: WarningCheckGroup,
    when: Option<WarningCondition>,
    note: &str,
) -> WarningRuleArgs {
    WarningRuleArgs {
        enabled: true,
        code: code.into(),
        metric: None,
        relative_to: None,
        operator: None,
        target: None,
        checks: Some(WarningCheckNode::Group(checks)),
        note: note.into(),
        when,
    }
}

/// The rules used when `metrics.warnings` is omitted.
///
/// The third rule is the Rust analogue of upstream's `worker_loop_lag_ttft`:
/// the latency of the benchmark runtime's timer rather than asyncio event-loop
/// lag, so it uses a Rust-native metric name.
///
/// Rule order and intent:
/// 1. `generation_delay_ttft` — data generation delay is large relative to TTFT
///    (non-trace runs).
/// 2. `trace_generation_delay_root_late` — trace variant that also requires
///    late root dispatch.
/// 3. `runtime_scheduling_lag_ttft` — benchmark timer lag overstates TTFT.
/// 4. `root_late` — first turns were dispatched late.
/// 5. `dataset_incomplete` — a trace dataset was not fully loaded.
/// 6. `error_rate` — errored share exceeds 5%.
///
/// Each rule's `when` gates on scenario metadata; `scaled_metric` expresses
/// "metric exceeds `target` × other_metric".
pub fn default_warning_rules() -> Vec<WarningRuleArgs> {
    vec![
        shorthand(
            "generation_delay_ttft",
            metric("generation_delay", WarningStatistic::Mean),
            Some(scaled_metric(
                "time_to_first_token_ms.total",
                WarningStatistic::Mean,
                0.001,
            )),
            None,
            0.01,
            Some(WarningCondition {
                name: "strategy_type".into(),
                operator: WarningConditionOperator::Ne,
                value: Value::String("trace".into()),
            }),
            "This means that the benchmark was likely bottlenecked by the data generation. See the troubleshooting guide for more information.",
        ),
        group_rule(
            "trace_generation_delay_root_late",
            group(
                WarningCheckMatch::All,
                vec![
                    WarningCheckNode::Comparison(comparison(
                        metric("generation_delay", WarningStatistic::Mean),
                        Some(scaled_metric(
                            "time_to_first_token_ms.total",
                            WarningStatistic::Mean,
                            0.001,
                        )),
                        0.01,
                    )),
                    WarningCheckNode::Group(group(
                        WarningCheckMatch::Any,
                        vec![
                            WarningCheckNode::Comparison(comparison(
                                metric("root_dispatch_delay", WarningStatistic::Mean),
                                None,
                                0.25,
                            )),
                            WarningCheckNode::Comparison(comparison(
                                metric("root_dispatch_delay", WarningStatistic::P95),
                                None,
                                0.75,
                            )),
                        ],
                    )),
                ],
            ),
            Some(WarningCondition {
                name: "strategy_type".into(),
                operator: WarningConditionOperator::Eq,
                value: Value::String("trace".into()),
            }),
            "Late first turns coincide with slow dataset generation, so root dispatch delay is likely due to data loading. See the troubleshooting guide for more information.",
        ),
        shorthand(
            "runtime_scheduling_lag_ttft",
            metric("runtime_scheduling_lag", WarningStatistic::P95),
            Some(scaled_metric(
                "time_to_first_token_ms.total",
                WarningStatistic::Mean,
                0.001,
            )),
            None,
            0.1,
            None,
            "This means that GuideLLM's benchmark runtime ran late, which may overstate time to first token.",
        ),
        group_rule(
            "root_late",
            group(
                WarningCheckMatch::Any,
                vec![
                    WarningCheckNode::Comparison(comparison(
                        metric("root_dispatch_delay", WarningStatistic::Mean),
                        None,
                        0.25,
                    )),
                    WarningCheckNode::Comparison(comparison(
                        metric("root_dispatch_delay", WarningStatistic::P95),
                        None,
                        0.75,
                    )),
                ],
            ),
            None,
            "This means that conversations were loaded late. See the troubleshooting guide for more information.",
        ),
        shorthand(
            "dataset_incomplete",
            metric("dataset_incomplete", WarningStatistic::Mean),
            None,
            Some(WarningOperator::Eq),
            1.0,
            Some(WarningCondition {
                name: "strategy_type".into(),
                operator: WarningConditionOperator::Eq,
                value: Value::String("trace".into()),
            }),
            "The trace dataset was not fully loaded. This could result in late arrivals of trace conversations if you didn't limit the trace session concurrency. See the troubleshooting guide for more information.",
        ),
        shorthand(
            "error_rate",
            metric("request_totals.errored", WarningStatistic::Mean),
            Some(metric("request_totals.total", WarningStatistic::Mean)),
            None,
            0.05,
            None,
            "The latency tables cover only successful requests, while the throughput table counts errored requests too. Check the backend logs for the cause of the errors.",
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A condition defaults to eq and accepts ne with any scalar value.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn condition_uses_operator_and_value() {
        let matching: WarningCondition =
            serde_json::from_value(json!({"name": "strategy_type", "value": "trace"})).unwrap();
        assert_eq!(matching.operator, WarningConditionOperator::Eq);
        assert_eq!(matching.value, json!("trace"));

        let differing: WarningCondition = serde_json::from_value(json!({
            "name": "strategy_type",
            "operator": "ne",
            "value": "trace"
        }))
        .unwrap();
        assert_eq!(differing.operator, WarningConditionOperator::Ne);
        assert_eq!(differing.value, json!("trace"));

        let boolean: WarningCondition =
            serde_json::from_value(json!({"name": "flag", "operator": "ne", "value": false}))
                .unwrap();
        assert_eq!(boolean.value, Value::Bool(false));

        assert!(
            serde_json::from_value::<WarningCondition>(json!({"name": "strategy_type"})).is_err()
        );
        assert!(serde_json::from_value::<WarningCondition>(json!({
            "name": "strategy_type",
            "operator": "gt",
            "value": "trace"
        }))
        .is_err());
        assert!(serde_json::from_value::<WarningCondition>(json!({
            "name": "strategy_type",
            "equals": "trace"
        }))
        .is_err());
    }

    /// A rule uses either a check tree or the shorthand, never both.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rule_requires_checks_or_shorthand() {
        let shorthand: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"},
            "target": 1.0
        }))
        .unwrap();
        assert!(shorthand.effective_checks().is_some());

        let with_operator: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"},
            "operator": "lt",
            "target": -1.0
        }))
        .unwrap();
        let effective = with_operator.effective_checks().unwrap();
        let WarningCheckNode::Comparison(effective) = effective else {
            panic!("expected comparison");
        };
        assert_eq!(effective.operator, WarningOperator::Lt);
        assert_eq!(effective.target, -1.0);

        let checks: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "checks": {"metric": {"name": "generation_delay"}, "target": 1.0}
        }))
        .unwrap();
        assert!(checks.effective_checks().is_some());

        assert!(serde_json::from_value::<WarningRuleArgs>(json!({"code": "slow"})).is_err());
        assert!(serde_json::from_value::<WarningRuleArgs>(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"}
        }))
        .is_err());
        assert!(serde_json::from_value::<WarningRuleArgs>(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"},
            "target": 1.0,
            "checks": {"metric": {"name": "generation_delay"}, "target": 1.0}
        }))
        .is_err());
        assert!(serde_json::from_value::<WarningRuleArgs>(json!({
            "code": "slow",
            "operator": "lt",
            "checks": {"metric": {"name": "generation_delay"}, "target": 1.0}
        }))
        .is_err());
    }

    /// Shorthand serializes stably without mutating the rule.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn shorthand_serializes_like_python() {
        let rule: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "metric": {"name": "generation_delay", "statistic": "mean"},
            "relative_to": {"name": "request_latency.total"},
            "operator": "le",
            "target": 0.1
        }))
        .unwrap();
        let value = serde_json::to_value(&rule).unwrap();
        assert!(value.get("checks").is_none());
        assert_eq!(value["metric"]["name"], json!("generation_delay"));
        assert_eq!(value["relative_to"]["name"], json!("request_latency.total"));
        assert_eq!(value["operator"], json!("le"));
        assert_eq!(value["target"], json!(0.1));
        assert!(value.get("threshold").is_none());

        let reloaded: WarningRuleArgs = serde_json::from_value(value).unwrap();
        assert_eq!(reloaded, rule);
        let WarningCheckNode::Comparison(effective) = reloaded.effective_checks().unwrap() else {
            panic!("expected comparison");
        };
        assert_eq!(effective.operator, WarningOperator::Le);
        assert_eq!(effective.target, 0.1);

        let default_rule: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"},
            "target": 1.0
        }))
        .unwrap();
        let serialized = serde_json::to_value(&default_rule).unwrap();
        assert!(serialized.get("operator").is_none());
    }

    /// A nested all/any tree round-trips and preserves variant types.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn checks_tree_round_trips() {
        let value = json!({
            "match": "all",
            "checks": [
                {"metric": {"name": "a"}, "operator": "ge", "target": 1.0},
                {"match": "any", "checks": [
                    {"metric": {"name": "b"}, "target": 2.0},
                    {"metric": {"name": "c"}, "relative_to": {"name": "d"}, "target": 0.5}
                ]}
            ]
        });
        let group: WarningCheckGroup = serde_json::from_value(value).unwrap();
        assert_eq!(group.match_, WarningCheckMatch::All);
        let WarningCheckNode::Comparison(first) = &group.checks[0] else {
            panic!("expected comparison");
        };
        assert_eq!(first.operator, WarningOperator::Ge);
        assert!(matches!(group.checks[1], WarningCheckNode::Group(_)));
        let serialized = serde_json::to_value(&group).unwrap();
        let reloaded: WarningCheckGroup = serde_json::from_value(serialized.clone()).unwrap();
        assert_eq!(reloaded, group);
        assert_eq!(serde_json::to_value(&reloaded).unwrap(), serialized);
    }

    /// A group needs at least one child.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn group_requires_at_least_one_check() {
        assert!(
            serde_json::from_value::<WarningCheckGroup>(json!({"match": "all", "checks": []}))
                .is_err()
        );
    }

    /// Check models reject mixed or legacy dictionaries.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn check_models_reject_extra_keys() {
        assert!(serde_json::from_value::<WarningCheckNode>(json!({
            "metric": {"name": "a"},
            "target": 1.0,
            "checks": [{"metric": {"name": "b"}, "target": 2.0}]
        }))
        .is_err());
        assert!(serde_json::from_value::<WarningCheckNode>(json!({
            "match": "all",
            "checks": [{"metric": {"name": "b"}, "target": 2.0}],
            "target": 1.0
        }))
        .is_err());
        assert!(serde_json::from_value::<WarningCheckComparison>(json!({
            "metric": {"name": "a"},
            "threshold": 1.0
        }))
        .is_err());
    }

    /// A rule and a metric reference reject unknown keys, as do the nested
    /// check models.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn rule_and_metric_ref_reject_extra_keys() {
        assert!(serde_json::from_value::<MetricRef>(json!({
            "name": "generation_delay",
            "bogus": 1.0
        }))
        .is_err());

        assert!(serde_json::from_value::<WarningRuleArgs>(json!({
            "code": "slow",
            "metric": {"name": "generation_delay"},
            "target": 1.0,
            "threshold": 1.0
        }))
        .is_err());

        assert!(serde_json::from_value::<WarningCheckComparison>(json!({
            "metric": {"name": "generation_delay"},
            "target": 1.0,
            "threshold": 1.0
        }))
        .is_err());

        let valid: WarningRuleArgs = serde_json::from_value(json!({
            "code": "slow",
            "checks": {
                "match": "all",
                "checks": [{"metric": {"name": "generation_delay"}, "target": 1.0}]
            }
        }))
        .unwrap();
        assert!(valid.effective_checks().is_some());
    }

    /// A comparison defaults to gt and accepts every named operator.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn comparison_operator_defaults_and_validates() {
        let default: WarningCheckComparison = serde_json::from_value(json!({
            "metric": {"name": "generation_delay"},
            "target": 1
        }))
        .unwrap();
        assert_eq!(default.operator, WarningOperator::Gt);

        for (name, operator) in [
            ("eq", WarningOperator::Eq),
            ("ne", WarningOperator::Ne),
            ("gt", WarningOperator::Gt),
            ("ge", WarningOperator::Ge),
            ("lt", WarningOperator::Lt),
            ("le", WarningOperator::Le),
        ] {
            let comparison: WarningCheckComparison = serde_json::from_value(json!({
                "metric": {"name": "generation_delay"},
                "operator": name,
                "target": 1
            }))
            .unwrap();
            assert_eq!(comparison.operator, operator);
        }

        assert!(serde_json::from_value::<WarningCheckComparison>(json!({
            "metric": {"name": "generation_delay"},
            "operator": "bogus",
            "target": 1
        }))
        .is_err());
    }

    /// Negative targets are valid for lt/le rules.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn targets_accept_negative_values() {
        let comparison: WarningCheckComparison = serde_json::from_value(json!({
            "metric": {"name": "generation_delay"},
            "operator": "lt",
            "target": -1
        }))
        .unwrap();
        assert_eq!(comparison.target, -1.0);

        let rule: WarningRuleArgs = serde_json::from_value(json!({
            "code": "code",
            "metric": {"name": "generation_delay"},
            "operator": "lt",
            "target": -1
        }))
        .unwrap();
        assert_eq!(rule.target, Some(-1.0));
    }

    /// Condition values keep bool and number distinct.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn condition_values_preserve_type() {
        let flag: WarningCondition =
            serde_json::from_value(json!({"name": "flag", "value": true})).unwrap();
        assert_eq!(flag.value, Value::Bool(true));
        let number: WarningCondition =
            serde_json::from_value(json!({"name": "flag", "value": 1})).unwrap();
        assert_eq!(number.value, json!(1));
        assert_ne!(flag.value, number.value);
    }

    /// Default rules keep upstream order and structure.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_rules_keep_order_and_structure() {
        let rules = default_warning_rules();
        let codes: Vec<&str> = rules.iter().map(|rule| rule.code.as_str()).collect();
        assert_eq!(
            codes,
            vec![
                "generation_delay_ttft",
                "trace_generation_delay_root_late",
                "runtime_scheduling_lag_ttft",
                "root_late",
                "dataset_incomplete",
                "error_rate",
            ]
        );
        let generation = rules[0].when.as_ref().unwrap();
        assert_eq!(generation.operator, WarningConditionOperator::Ne);
        assert_eq!(generation.value, json!("trace"));

        assert!(matches!(
            rules[1].checks,
            Some(WarningCheckNode::Group(WarningCheckGroup {
                match_: WarningCheckMatch::All,
                ..
            }))
        ));
        let attribution = match rules[1].checks.as_ref().unwrap() {
            WarningCheckNode::Group(group) => group,
            _ => panic!("expected group"),
        };
        let WarningCheckNode::Comparison(first) = &attribution.checks[0] else {
            panic!("expected comparison");
        };
        assert_eq!(first.operator, WarningOperator::Gt);

        assert!(matches!(
            rules[3].checks,
            Some(WarningCheckNode::Group(WarningCheckGroup {
                match_: WarningCheckMatch::Any,
                ..
            }))
        ));
        assert_eq!(rules[4].operator, Some(WarningOperator::Eq));
        assert_eq!(rules[4].target, Some(1.0));
        assert_eq!(rules[5].target, Some(0.05));
        assert!(rules.iter().all(|rule| rule.enabled));
    }

    /// Every default rule survives a JSON round-trip.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_rules_round_trip() {
        for rule in default_warning_rules() {
            let value = serde_json::to_value(&rule).unwrap();
            let reloaded: WarningRuleArgs = serde_json::from_value(value).unwrap();
            assert_eq!(reloaded, rule);
        }
    }

    /// Default serialization matches the Python operator/target shape.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_rules_serialize_like_python() {
        let rules = default_warning_rules();
        let generation = serde_json::to_value(&rules[0]).unwrap();
        assert_eq!(generation["when"]["operator"], json!("ne"));
        assert_eq!(generation["when"]["value"], json!("trace"));
        assert_eq!(generation["target"], json!(0.01));
        assert!(generation.get("threshold").is_none());

        let attribution = serde_json::to_value(&rules[1]).unwrap();
        assert!(attribution["when"].get("operator").is_none());
        assert_eq!(attribution["when"]["value"], json!("trace"));
        assert!(attribution["metric"].is_null());
        assert!(attribution["relative_to"].is_null());
        assert!(attribution["target"].is_null());
        assert!(attribution["checks"]["checks"][0].get("operator").is_none());

        let incomplete = serde_json::to_value(&rules[4]).unwrap();
        assert_eq!(incomplete["operator"], json!("eq"));
        assert_eq!(incomplete["target"], json!(1.0));
        assert!(incomplete["when"].get("operator").is_none());
    }

    /// A warning record always serializes operator and target.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn benchmark_warning_serializes_operator_and_target() {
        let warning = BenchmarkWarning {
            code: "slow".into(),
            message: "message".into(),
            observed: 2.0,
            operator: WarningOperator::Le,
            target: 1.0,
            unit: WarningUnit::Seconds,
            sample_count: 1,
            note: String::new(),
        };
        let value = serde_json::to_value(&warning).unwrap();
        assert_eq!(value["operator"], json!("le"));
        assert_eq!(value["target"], json!(1.0));
        assert!(value.get("threshold").is_none());

        let default: BenchmarkWarning = serde_json::from_value(json!({
            "code": "slow",
            "message": "message",
            "observed": 2.0,
            "target": 1.0,
            "unit": "seconds",
            "sample_count": 1
        }))
        .unwrap();
        assert_eq!(default.operator, WarningOperator::Gt);
        let serialized = serde_json::to_value(&default).unwrap();
        assert_eq!(serialized["operator"], json!("gt"));

        assert!(serde_json::from_value::<BenchmarkWarning>(json!({
            "code": "slow",
            "message": "message",
            "observed": 2.0,
            "target": 1.0,
            "unit": "seconds",
            "sample_count": 1,
            "threshold": 1.0
        }))
        .is_err());
    }
}
