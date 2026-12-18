//! Evaluate configured warning rules against compiled benchmark metrics.
//!
//! The analyzer is a faithful port of upstream GuideLLM's
//! `BenchmarkWarningAnalyzer`: rules name dotted metric paths, evaluate a tree
//! of comparisons, and produce structured [`BenchmarkWarning`] records.

use guidellm_report::SchedulerMetrics;
use guidellm_schemas::{
    BenchmarkWarning, MetricRef, PythonGenerativeMetrics, WarningCheckComparison,
    WarningCheckMatch, WarningCheckNode, WarningCondition, WarningConditionOperator,
    WarningOperator, WarningRuleArgs, WarningStatistic, WarningUnit,
};
use serde_json::Value;

/// Evaluate configured metric rules against one compiled benchmark.
pub struct BenchmarkWarningAnalyzer {
    rules: Vec<WarningRuleArgs>,
}

impl BenchmarkWarningAnalyzer {
    /// Create an analyzer for the given rules.
    pub fn new(rules: Vec<WarningRuleArgs>) -> Self {
        Self { rules }
    }

    /// Return warnings whose check tree passed.
    pub fn analyze(
        &self,
        scheduler_metrics: &SchedulerMetrics,
        metrics: &PythonGenerativeMetrics,
    ) -> Vec<BenchmarkWarning> {
        let scheduler = serde_json::to_value(scheduler_metrics).unwrap_or(Value::Null);
        let metrics = metrics.analysis_value();
        self.analyze_values(&scheduler, &metrics)
    }

    /// Evaluate rules against prebuilt JSON metric trees.
    ///
    /// The generative tree must include optional fields as `null` rather than
    /// omitting them; otherwise a null metric is reported as unknown.
    pub fn analyze_values(&self, scheduler: &Value, metrics: &Value) -> Vec<BenchmarkWarning> {
        let mut warnings = Vec::new();
        for rule in &self.rules {
            evaluate_rule(rule, &mut warnings, scheduler, metrics);
        }
        warnings
    }
}

#[derive(Debug, Clone)]
struct MetricValue {
    value: f64,
    count: i64,
    boolean: bool,
    integer: bool,
}

struct ComparisonLeaf {
    comparison: WarningCheckComparison,
    observed: MetricValue,
    ratio: Option<f64>,
    baseline: Option<MetricValue>,
}

fn evaluate_rule(
    rule: &WarningRuleArgs,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &Value,
    metrics: &Value,
) {
    if !rule.enabled {
        return;
    }
    if let Some(when) = &rule.when {
        if !condition_matches(rule, when, warnings, scheduler, metrics) {
            return;
        }
    }
    let Some(checks) = rule.effective_checks() else {
        return;
    };
    let (passed, leaves) = evaluate_check_node(&checks, rule, warnings, scheduler, metrics);
    if !passed || leaves.is_empty() {
        return;
    }
    if let Some(warning) = warning_from_leaves(rule, &leaves) {
        warnings.push(warning);
    }
}

fn evaluate_check_node(
    node: &WarningCheckNode,
    rule: &WarningRuleArgs,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &Value,
    metrics: &Value,
) -> (bool, Vec<ComparisonLeaf>) {
    match node {
        WarningCheckNode::Comparison(comparison) => {
            match try_comparison(comparison, rule, warnings, scheduler, metrics) {
                Some(leaf) => (true, vec![leaf]),
                None => (false, Vec::new()),
            }
        }
        WarningCheckNode::Group(group) => {
            // Every child is evaluated even when an earlier child decides the
            // result, so unknown paths are logged and passing leaves collected.
            let child_results: Vec<(bool, Vec<ComparisonLeaf>)> = group
                .checks
                .iter()
                .map(|child| evaluate_check_node(child, rule, warnings, scheduler, metrics))
                .collect();
            if group.match_ == WarningCheckMatch::Any {
                let mut leaves = Vec::new();
                let mut any_passed = false;
                for (passed, child_leaves) in child_results {
                    if passed {
                        any_passed = true;
                        leaves.extend(child_leaves);
                    }
                }
                if any_passed {
                    (true, leaves)
                } else {
                    (false, Vec::new())
                }
            } else if child_results.iter().all(|(passed, _)| *passed) {
                let mut leaves = Vec::new();
                for (_, child_leaves) in child_results {
                    leaves.extend(child_leaves);
                }
                (true, leaves)
            } else {
                (false, Vec::new())
            }
        }
    }
}

fn try_comparison(
    comparison: &WarningCheckComparison,
    rule: &WarningRuleArgs,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &Value,
    metrics: &Value,
) -> Option<ComparisonLeaf> {
    let observed = resolve_metric(rule, &comparison.metric, warnings, scheduler, metrics)?;
    if observed.count == 0 && !observed.integer {
        return None;
    }
    let Some(relative_to) = &comparison.relative_to else {
        if !compare(observed.value, comparison.operator, comparison.target) {
            return None;
        }
        return Some(ComparisonLeaf {
            comparison: comparison.clone(),
            observed,
            ratio: None,
            baseline: None,
        });
    };
    let baseline = resolve_metric(rule, relative_to, warnings, scheduler, metrics)?;
    if baseline.count == 0 || baseline.value <= 0.0 {
        return None;
    }
    let ratio = observed.value / baseline.value;
    if !compare(ratio, comparison.operator, comparison.target) {
        return None;
    }
    Some(ComparisonLeaf {
        comparison: comparison.clone(),
        observed,
        ratio: Some(ratio),
        baseline: Some(baseline),
    })
}

/// Apply one comparison operator to two resolved numbers.
fn compare(left: f64, operator: WarningOperator, right: f64) -> bool {
    match operator {
        WarningOperator::Eq => left == right,
        WarningOperator::Ne => left != right,
        WarningOperator::Gt => left > right,
        WarningOperator::Ge => left >= right,
        WarningOperator::Lt => left < right,
        WarningOperator::Le => left <= right,
    }
}

fn warning_from_leaves(
    rule: &WarningRuleArgs,
    leaves: &[ComparisonLeaf],
) -> Option<BenchmarkWarning> {
    if leaves.is_empty() {
        return None;
    }
    let mut message_parts = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let comparison = &leaf.comparison;
        if let (Some(ratio), Some(baseline), Some(relative_to)) = (
            leaf.ratio,
            leaf.baseline.as_ref(),
            comparison.relative_to.as_ref(),
        ) {
            message_parts.push(ratio_message(
                &comparison.metric,
                &leaf.observed,
                relative_to,
                baseline,
                ratio,
                comparison.operator,
                comparison.target,
            ));
        } else if leaf.observed.boolean {
            message_parts.push(boolean_message(&comparison.metric, leaf.observed.value));
        } else if leaf.observed.integer {
            message_parts.push(count_message(
                &comparison.metric,
                leaf.observed.value,
                comparison.operator,
                comparison.target,
            ));
        } else {
            message_parts.push(absolute_message(
                &comparison.metric,
                leaf.observed.value,
                leaf.observed.count,
                comparison.operator,
                comparison.target,
            ));
        }
    }

    let first = leaves.first()?;
    let first_comparison = &first.comparison;
    let unit = if first.ratio.is_some() {
        WarningUnit::Ratio
    } else if first.observed.boolean {
        WarningUnit::Boolean
    } else if first.observed.integer {
        WarningUnit::Count
    } else {
        WarningUnit::Seconds
    };
    Some(BenchmarkWarning {
        code: rule.code.clone(),
        message: message_parts.join(" "),
        observed: first.ratio.unwrap_or(first.observed.value),
        operator: first_comparison.operator,
        target: first_comparison.target,
        unit,
        sample_count: u64::try_from(first.observed.count).unwrap_or(0),
        note: rule.note.clone(),
    })
}

fn resolve_metric(
    rule: &WarningRuleArgs,
    reference: &MetricRef,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &Value,
    metrics: &Value,
) -> Option<MetricValue> {
    let root = metric_root(rule, &reference.name, warnings, scheduler, metrics)?;
    let node = walk_path(rule, root, &reference.name, warnings)?;
    let Some(mut resolved) = read_statistic(node, reference.statistic) else {
        log_unknown_metric(rule, &reference.name, warnings);
        return None;
    };
    resolved.value *= reference.scale;
    Some(resolved)
}

fn metric_root<'a>(
    rule: &WarningRuleArgs,
    path: &str,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &'a Value,
    metrics: &'a Value,
) -> Option<&'a Value> {
    let first = path.split('.').next().unwrap_or("");
    if scheduler.get(first).is_some() {
        return Some(scheduler);
    }
    if metrics.get(first).is_some() {
        return Some(metrics);
    }
    log_unknown_metric(rule, path, warnings);
    None
}

fn walk_path<'a>(
    rule: &WarningRuleArgs,
    root: &'a Value,
    path: &str,
    warnings: &mut Vec<BenchmarkWarning>,
) -> Option<&'a Value> {
    let mut current = root;
    for key in path.split('.') {
        if key.is_empty() {
            log_unknown_metric(rule, path, warnings);
            return None;
        }
        let Some(next) = current.get(key) else {
            log_unknown_metric(rule, path, warnings);
            return None;
        };
        if next.is_null() {
            return None;
        }
        current = next;
    }
    Some(current)
}

fn read_statistic(node: &Value, statistic: WarningStatistic) -> Option<MetricValue> {
    if node.is_null() {
        return None;
    }
    if let Some(value) = node.as_bool() {
        return Some(MetricValue {
            value: if value { 1.0 } else { 0.0 },
            count: 1,
            boolean: true,
            integer: false,
        });
    }
    if let Some(value) = node.as_i64() {
        return Some(MetricValue {
            value: value as f64,
            count: value,
            boolean: false,
            integer: true,
        });
    }
    if let Some(value) = node.as_u64() {
        return Some(MetricValue {
            value: value as f64,
            count: i64::try_from(value).unwrap_or(i64::MAX),
            boolean: false,
            integer: true,
        });
    }
    if let Some(value) = node.as_f64() {
        return Some(MetricValue {
            value,
            count: 1,
            boolean: false,
            integer: false,
        });
    }
    let map = node.as_object()?;
    let count = map.get("count")?.as_u64()?;
    if count == 0 {
        return Some(MetricValue {
            value: 0.0,
            count: 0,
            boolean: false,
            integer: false,
        });
    }
    let value = match statistic {
        WarningStatistic::Mean => map.get("mean")?.as_f64()?,
        WarningStatistic::Max => map.get("max")?.as_f64()?,
        WarningStatistic::Sum => map.get("total_sum")?.as_f64()?,
        WarningStatistic::P95 => map.get("percentiles")?.get("p95")?.as_f64()?,
    };
    Some(MetricValue {
        value,
        count: i64::try_from(count).unwrap_or(i64::MAX),
        boolean: false,
        integer: false,
    })
}

fn condition_matches(
    rule: &WarningRuleArgs,
    condition: &WarningCondition,
    warnings: &mut Vec<BenchmarkWarning>,
    scheduler: &Value,
    metrics: &Value,
) -> bool {
    let Some(root) = metric_root(rule, &condition.name, warnings, scheduler, metrics) else {
        return false;
    };
    let Some(node) = walk_path(rule, root, &condition.name, warnings) else {
        return false;
    };
    match condition.operator {
        WarningConditionOperator::Eq => values_equal(node, &condition.value),
        WarningConditionOperator::Ne => !values_equal(node, &condition.value),
    }
}

fn values_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Bool(left), Value::Bool(right)) => left == right,
        (Value::Bool(_), _) | (_, Value::Bool(_)) => false,
        (Value::Number(left), Value::Number(right)) => match (left.as_f64(), right.as_f64()) {
            (Some(left), Some(right)) => left == right,
            _ => false,
        },
        _ => left == right,
    }
}

fn log_unknown_metric(rule: &WarningRuleArgs, path: &str, warnings: &mut Vec<BenchmarkWarning>) {
    let message = format!(
        "Metric '{path}' in rule '{}' was not found on the compiled scheduler or generative metrics.",
        rule.code
    );
    tracing::warn!("{message}");
    warnings.push(BenchmarkWarning {
        code: "unknown_metric".into(),
        message,
        observed: 0.0,
        operator: WarningOperator::Gt,
        target: rule.target.unwrap_or(0.0),
        unit: WarningUnit::Seconds,
        sample_count: 0,
        note: String::new(),
    });
}

fn target_phrase(operator: WarningOperator, target_text: &str) -> String {
    if operator == WarningOperator::Gt {
        format!("target {target_text}")
    } else {
        format!("operator {}, target {target_text}", operator.as_str())
    }
}

fn ratio_message(
    metric: &MetricRef,
    metric_value: &MetricValue,
    relative_to: &MetricRef,
    baseline_value: &MetricValue,
    ratio: f64,
    operator: WarningOperator,
    target: f64,
) -> String {
    format!(
        "{} was {} of {} ({} / {}; {}).",
        metric_label(metric, metric_value.integer),
        format_ratio(ratio),
        metric_label(relative_to, baseline_value.integer),
        format_value(metric_value.value, metric_value.integer),
        format_value(baseline_value.value, baseline_value.integer),
        target_phrase(operator, &format_ratio(target)),
    )
}

fn boolean_message(metric: &MetricRef, observed: f64) -> String {
    let value = if observed != 0.0 { "true" } else { "false" };
    format!("{} was {value}.", metric_label(metric, false))
}

fn count_message(
    metric: &MetricRef,
    observed: f64,
    operator: WarningOperator,
    target: f64,
) -> String {
    format!(
        "{} was {} ({}).",
        metric_label(metric, true),
        format_count(observed),
        target_phrase(operator, &format_count(target)),
    )
}

fn absolute_message(
    metric: &MetricRef,
    observed: f64,
    count: i64,
    operator: WarningOperator,
    target: f64,
) -> String {
    let sample = if count == 1 { "sample" } else { "samples" };
    format!(
        "{} was {} over {count} {sample} ({}).",
        metric_label(metric, false),
        format_seconds(observed),
        target_phrase(operator, &format_seconds(target)),
    )
}

fn metric_label(metric: &MetricRef, integer: bool) -> String {
    let name = metric.name.replace('_', " ");
    if integer {
        name
    } else {
        format!("{} {name}", metric.statistic.as_str())
    }
}

fn decimal_places(value: f64, minimum: usize, limit: usize) -> usize {
    let mut decimals = minimum;
    while decimals < limit && value != 0.0 && rounds_to_zero(value, decimals) {
        decimals += 1;
    }
    decimals
}

fn rounds_to_zero(value: f64, decimals: usize) -> bool {
    format!("{value:.decimals$}")
        .parse::<f64>()
        .map(|rounded| rounded == 0.0)
        .unwrap_or(false)
}

fn format_ratio(ratio: f64) -> String {
    let percent = ratio * 100.0;
    let decimals = decimal_places(percent, 0, 4);
    format!("{percent:.decimals$}%")
}

fn format_seconds(value: f64) -> String {
    let decimals = decimal_places(value, 3, 9);
    format!("{value:.decimals$}s")
}

fn format_count(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        value.to_string()
    }
}

fn format_value(value: f64, integer: bool) -> String {
    if integer {
        format_count(value)
    } else {
        format_seconds(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guidellm_schemas::WarningCheckGroup;
    use serde_json::json;

    fn analyze(rule: WarningRuleArgs, scheduler: Value, metrics: Value) -> Vec<BenchmarkWarning> {
        BenchmarkWarningAnalyzer::new(vec![rule]).analyze_values(&scheduler, &metrics)
    }

    fn comparison_rule(metric: &str, relative_to: Option<&str>, target: f64) -> WarningRuleArgs {
        comparison_rule_with(metric, relative_to, WarningOperator::Gt, target)
    }

    fn comparison_rule_with(
        metric: &str,
        relative_to: Option<&str>,
        operator: WarningOperator,
        target: f64,
    ) -> WarningRuleArgs {
        let metric = MetricRef {
            name: metric.into(),
            statistic: WarningStatistic::Mean,
            scale: 1.0,
        };
        let relative_to = relative_to.map(|name| MetricRef {
            name: name.into(),
            statistic: WarningStatistic::Mean,
            scale: 1.0,
        });
        WarningRuleArgs {
            enabled: true,
            code: "test".into(),
            metric: Some(metric),
            relative_to,
            operator: Some(operator),
            target: Some(target),
            checks: None,
            note: "note".into(),
            when: None,
        }
    }

    fn distribution(mean: f64, max: f64, p95: f64, count: u64) -> Value {
        json!({
            "mean": mean,
            "max": max,
            "total_sum": mean * count as f64,
            "count": count,
            "percentiles": {"p95": p95}
        })
    }

    /// A ratio fires above the target and lists both measurements.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn ratio_warns_with_exact_message() {
        let rule = comparison_rule("request_latency.total", Some("request_latency.base"), 0.25);
        let metrics = json!({
            "request_latency": {
                "total": distribution(0.040, 0.040, 0.040, 2),
                "base": distribution(0.100, 0.100, 0.100, 2)
            }
        });
        let warnings = analyze(rule, json!({}), metrics);
        assert_eq!(warnings.len(), 1);
        let warning = &warnings[0];
        assert_eq!(warning.unit, WarningUnit::Ratio);
        assert!((warning.observed - 0.4).abs() < 1e-12);
        assert_eq!(warning.operator, WarningOperator::Gt);
        assert_eq!(warning.target, 0.25);
        assert_eq!(warning.sample_count, 2);
        assert_eq!(warning.note, "note");
        assert_eq!(
            warning.message,
            "mean request latency.total was 40% of mean request latency.base (0.040s / 0.100s; target 25%)."
        );
    }

    /// Equality at the target never fires for the default gt operator.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn gt_equality_is_quiet() {
        let rule = comparison_rule("value", None, 0.5);
        let warnings = analyze(rule, json!({"value": 0.5}), json!({}));
        assert!(warnings.is_empty());
    }

    /// Disabled rules do not warn or log unknown metrics.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn disabled_rule_is_quiet() {
        let mut rule = comparison_rule("missing", None, 0.0);
        rule.enabled = false;
        let warnings = analyze(rule, json!({}), json!({}));
        assert!(warnings.is_empty());
    }

    /// Unknown paths are logged and stored.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn unknown_metric_is_recorded() {
        let rule = comparison_rule("generation_dealy", None, 0.0);
        let warnings = analyze(rule, json!({"generation_delay": 1.0}), json!({}));
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "unknown_metric");
        assert_eq!(warnings[0].operator, WarningOperator::Gt);
        assert_eq!(warnings[0].target, 0.0);
        assert_eq!(
            warnings[0].message,
            "Metric 'generation_dealy' in rule 'test' was not found on the compiled scheduler or generative metrics."
        );
        assert_eq!(warnings[0].sample_count, 0);
    }

    /// A boolean metric reports its truth value.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn boolean_metric_warns() {
        let rule = comparison_rule("dataset_incomplete", None, 0.0);
        let warnings = analyze(rule, json!({"dataset_incomplete": true}), json!({}));
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].unit, WarningUnit::Boolean);
        assert_eq!(warnings[0].observed, 1.0);
        assert_eq!(warnings[0].message, "mean dataset incomplete was true.");
    }

    /// An integer leaf reports a count, using the integer as its sample count.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn count_metric_warns() {
        let rule = comparison_rule("request_totals.errored", None, 2.5);
        let metrics = json!({"request_totals": {"errored": 3}});
        let warnings = analyze(rule, json!({}), metrics);
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].unit, WarningUnit::Count);
        assert_eq!(warnings[0].observed, 3.0);
        assert_eq!(warnings[0].sample_count, 3);
        assert_eq!(
            warnings[0].message,
            "request totals.errored was 3 (target 2.5)."
        );
    }

    /// Error rate uses request totals for both sides.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn error_rate_uses_request_totals() {
        let rule = comparison_rule("request_totals.errored", Some("request_totals.total"), 0.05);
        let metrics = json!({"request_totals": {"errored": 10, "total": 10}});
        let warnings = analyze(rule, json!({}), metrics);
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].message,
            "request totals.errored was 100% of request totals.total (10 / 10; target 5%)."
        );
    }

    /// A group collects leaves from every passing child.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn any_group_collects_all_passing_leaves() {
        let rule = WarningRuleArgs {
            enabled: true,
            code: "root_late".into(),
            metric: None,
            relative_to: None,
            operator: None,
            target: None,
            checks: Some(WarningCheckNode::Group(WarningCheckGroup {
                match_: WarningCheckMatch::Any,
                checks: vec![
                    WarningCheckNode::Comparison(WarningCheckComparison {
                        metric: MetricRef {
                            name: "root_dispatch_delay".into(),
                            statistic: WarningStatistic::Mean,
                            scale: 1.0,
                        },
                        relative_to: None,
                        operator: WarningOperator::Gt,
                        target: 0.25,
                    }),
                    WarningCheckNode::Comparison(WarningCheckComparison {
                        metric: MetricRef {
                            name: "root_dispatch_delay".into(),
                            statistic: WarningStatistic::P95,
                            scale: 1.0,
                        },
                        relative_to: None,
                        operator: WarningOperator::Gt,
                        target: 0.75,
                    }),
                ],
            })),
            note: String::new(),
            when: None,
        };
        let metrics = json!({
            "root_dispatch_delay": distribution(1.0, 1.0, 2.0, 1)
        });
        let warnings = analyze(rule, json!({}), metrics);
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].message,
            "mean root dispatch delay was 1.000s over 1 sample (target 0.250s). p95 root dispatch delay was 2.000s over 1 sample (target 0.750s)."
        );
        assert_eq!(warnings[0].observed, 1.0);
        assert_eq!(warnings[0].sample_count, 1);
    }

    /// A null optional metric is skipped, while a missing one is reported.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn null_is_skipped_but_missing_is_unknown() {
        let rule = comparison_rule("root_dispatch_delay", None, 0.0);
        let warnings = analyze(rule, json!({}), json!({"root_dispatch_delay": Value::Null}));
        assert!(warnings.is_empty());

        let rule = comparison_rule("root_dispatch_delay", None, 0.0);
        let warnings = analyze(rule, json!({}), json!({}));
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "unknown_metric");
    }

    /// The when condition gates a rule by the strategy type.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn when_condition_gates_rule() {
        let mut rule = comparison_rule("generation_delay", None, 0.0);
        rule.when = Some(WarningCondition {
            name: "strategy_type".into(),
            operator: WarningConditionOperator::Ne,
            value: json!("trace"),
        });
        let warnings = analyze(
            rule.clone(),
            json!({"generation_delay": 1.0, "strategy_type": "trace"}),
            json!({}),
        );
        assert!(warnings.is_empty());

        let warnings = analyze(
            rule,
            json!({"generation_delay": 1.0, "strategy_type": "concurrent"}),
            json!({}),
        );
        assert_eq!(warnings.len(), 1);
    }

    /// Sub-millisecond values keep enough precision to be visible.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn seconds_keep_sub_millisecond_precision() {
        let rule = comparison_rule("delay", None, 0.0001);
        let warnings = analyze(rule, json!({"delay": 0.0002}), json!({}));
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].message.contains("0.0002s"));
    }

    /// A zero-count distribution never fires.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn zero_distribution_is_skipped() {
        let rule = comparison_rule("delay", None, 0.0);
        let warnings = analyze(
            rule,
            json!({"delay": distribution(0.0, 0.0, 0.0, 0)}),
            json!({}),
        );
        assert!(warnings.is_empty());
    }

    /// Each operator decides a tie at the target as its name implies.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn comparison_operators_at_the_target() {
        for (operator, warns) in [
            (WarningOperator::Gt, false),
            (WarningOperator::Ge, true),
            (WarningOperator::Lt, false),
            (WarningOperator::Le, true),
            (WarningOperator::Eq, true),
            (WarningOperator::Ne, false),
        ] {
            let rule = comparison_rule_with("value", None, operator, 0.5);
            let warnings = analyze(rule, json!({"value": 0.5}), json!({}));
            assert_eq!(!warnings.is_empty(), warns, "{operator:?}");
            if warns {
                assert_eq!(warnings[0].operator, operator);
                assert_eq!(warnings[0].target, 0.5);
            }
        }
    }

    /// A non-default operator is named in the message and target phrase.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn lt_comparison_reports_the_operator() {
        let rule = comparison_rule_with("generation_delay", None, WarningOperator::Lt, 1.0);
        let warnings = analyze(rule.clone(), json!({"generation_delay": 0.5}), json!({}));
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].unit, WarningUnit::Seconds);
        assert!((warnings[0].observed - 0.5).abs() < 1e-12);
        assert!(warnings[0].message.contains("operator lt"));
        assert!(warnings[0].message.contains("target 1.000s"));

        let quiet = analyze(rule, json!({"generation_delay": 1.5}), json!({}));
        assert!(quiet.is_empty());
    }

    /// A ratio rule with a non-default operator names it in the message.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn ratio_lt_comparison_reports_the_operator() {
        let rule = comparison_rule_with(
            "generation_delay",
            Some("request_latency.total"),
            WarningOperator::Lt,
            0.5,
        );
        let metrics = json!({
            "request_latency": {"total": distribution(0.10, 0.10, 0.10, 1)}
        });
        let warnings = analyze(rule, json!({"generation_delay": 0.04}), metrics);
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].unit, WarningUnit::Ratio);
        assert!((warnings[0].observed - 0.4).abs() < 1e-12);
        assert!(warnings[0].message.contains("operator lt"));
        assert!(warnings[0].message.contains("target 50%"));
    }

    /// A zero integer count is a value for eq, not missing data.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn eq_zero_integer_count_fires() {
        let rule = comparison_rule_with("request_totals.errored", None, WarningOperator::Eq, 0.0);
        let warnings = analyze(rule, json!({}), json!({"request_totals": {"errored": 0}}));
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].unit, WarningUnit::Count);
        assert_eq!(warnings[0].observed, 0.0);
        assert_eq!(warnings[0].operator, WarningOperator::Eq);
        assert_eq!(warnings[0].target, 0.0);
        assert_eq!(
            warnings[0].message,
            "request totals.errored was 0 (operator eq, target 0)."
        );
    }

    /// An unresolved path never passes a ne/lt comparison.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn unknown_metric_never_passes_an_inequality() {
        for operator in [WarningOperator::Ne, WarningOperator::Lt] {
            let rule = comparison_rule_with("generation_dealy", None, operator, 1.0);
            let warnings = analyze(rule, json!({}), json!({}));
            assert_eq!(warnings.len(), 1, "{operator:?}");
            assert_eq!(warnings[0].code, "unknown_metric");
        }
    }

    /// A comparison uses 1.0/0.0 while a when value stays strictly typed.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn boolean_comparison_and_condition_use_different_equality() {
        let comparison = comparison_rule_with("dataset_incomplete", None, WarningOperator::Eq, 1.0);
        let compared = analyze(comparison, json!({"dataset_incomplete": true}), json!({}));
        assert_eq!(compared.len(), 1);
        assert_eq!(compared[0].unit, WarningUnit::Boolean);
        assert!(compared[0].message.contains("was true"));

        let mut numeric_when = comparison_rule("dataset_incomplete", None, 0.0);
        numeric_when.when = Some(WarningCondition {
            name: "dataset_incomplete".into(),
            operator: WarningConditionOperator::Eq,
            value: json!(1),
        });
        let strict = analyze(numeric_when, json!({"dataset_incomplete": true}), json!({}));
        assert!(strict.is_empty());

        let mut boolean_when = comparison_rule("dataset_incomplete", None, 0.0);
        boolean_when.when = Some(WarningCondition {
            name: "dataset_incomplete".into(),
            operator: WarningConditionOperator::Eq,
            value: json!(true),
        });
        let matched = analyze(boolean_when, json!({"dataset_incomplete": true}), json!({}));
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].unit, WarningUnit::Boolean);
    }

    /// Default rules report only the error-rate warning when every request errors.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_rules_warn_on_total_failure() {
        let analyzer = BenchmarkWarningAnalyzer::new(guidellm_schemas::default_warning_rules());
        let warnings = analyzer.analyze_values(
            &json!({
                "strategy_type": "concurrent",
                "generation_delay": distribution(0.0, 0.0, 0.0, 0),
                "runtime_scheduling_lag": distribution(0.0, 0.0, 0.0, 0),
                "dataset_incomplete": false
            }),
            &json!({
                "request_totals": {"errored": 10, "total": 10},
                "request_latency": {
                    "successful": Value::Null,
                    "incomplete": Value::Null,
                    "errored": Value::Null,
                    "total": Value::Null
                },
                "time_to_first_token_ms": {
                    "successful": Value::Null,
                    "incomplete": Value::Null,
                    "errored": Value::Null,
                    "total": Value::Null
                },
                "root_dispatch_delay": Value::Null
            }),
        );
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0].code, "error_rate");
        assert_eq!(warnings[0].operator, WarningOperator::Gt);
        assert_eq!(warnings[0].target, 0.05);
    }

    /// The default dataset_incomplete rule fires only for trace and true.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_dataset_incomplete_rule_fires_only_for_trace() {
        let analyzer = BenchmarkWarningAnalyzer::new(guidellm_schemas::default_warning_rules());
        let metrics = json!({
            "request_totals": {"errored": 0, "total": 10},
            "request_latency": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": Value::Null
            },
            "time_to_first_token_ms": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": Value::Null
            },
            "root_dispatch_delay": Value::Null
        });
        let scheduler = |strategy: &str, incomplete: bool| {
            json!({
                "strategy_type": strategy,
                "generation_delay": distribution(0.0, 0.0, 0.0, 0),
                "runtime_scheduling_lag": distribution(0.0, 0.0, 0.0, 0),
                "dataset_incomplete": incomplete
            })
        };

        let fired = analyzer.analyze_values(&scheduler("trace", true), &metrics);
        assert!(
            fired
                .iter()
                .any(|warning| warning.code == "dataset_incomplete"),
            "{fired:?}"
        );

        let quiet = analyzer.analyze_values(&scheduler("trace", false), &metrics);
        assert!(
            !quiet
                .iter()
                .any(|warning| warning.code == "dataset_incomplete"),
            "{quiet:?}"
        );

        let non_trace = analyzer.analyze_values(&scheduler("concurrent", true), &metrics);
        assert!(
            !non_trace
                .iter()
                .any(|warning| warning.code == "dataset_incomplete"),
            "{non_trace:?}"
        );
    }

    /// Timer-resolution lag stays quiet; a genuinely late runtime fires.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn runtime_lag_rule_respects_timer_resolution() {
        let analyzer = BenchmarkWarningAnalyzer::new(guidellm_schemas::default_warning_rules());
        let metrics = json!({
            "request_totals": {"errored": 0, "total": 10},
            "request_latency": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": Value::Null
            },
            "time_to_first_token_ms": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": distribution(13.0, 13.0, 13.0, 10)
            },
            "root_dispatch_delay": Value::Null
        });

        let quiet = analyzer.analyze_values(
            &json!({
                "strategy_type": "concurrent",
                "generation_delay": distribution(0.0, 0.0, 0.0, 0),
                "runtime_scheduling_lag": distribution(0.0005, 0.001, 0.001, 100),
                "dataset_incomplete": false
            }),
            &metrics,
        );
        assert!(
            quiet
                .iter()
                .all(|warning| warning.code != "runtime_scheduling_lag_ttft"),
            "{quiet:?}"
        );

        let loud = analyzer.analyze_values(
            &json!({
                "strategy_type": "concurrent",
                "generation_delay": distribution(0.0, 0.0, 0.0, 0),
                "runtime_scheduling_lag": distribution(0.002, 0.002, 0.002, 100),
                "dataset_incomplete": false
            }),
            &metrics,
        );
        assert!(
            loud.iter()
                .any(|warning| warning.code == "runtime_scheduling_lag_ttft"),
            "{loud:?}"
        );
    }

    fn default_rule(code: &str) -> WarningRuleArgs {
        guidellm_schemas::default_warning_rules()
            .into_iter()
            .find(|rule| rule.code == code)
            .unwrap_or_else(|| panic!("missing default rule {code}"))
    }

    /// Scheduler metrics for a trace replay with one generation-delay sample.
    fn trace_scheduler(generation_mean: f64, count: u64) -> Value {
        json!({
            "strategy_type": "trace",
            "generation_delay": distribution(
                generation_mean,
                generation_mean,
                generation_mean,
                count
            ),
            "runtime_scheduling_lag": distribution(0.0, 0.0, 0.0, 0),
            "dataset_incomplete": false
        })
    }

    /// Metrics for a trace replay with the given first-turn dispatch delay.
    fn trace_metrics(root_mean: f64, root_p95: f64, count: u64) -> Value {
        json!({
            "request_totals": {"errored": 0, "total": count},
            "time_to_first_token_ms": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": distribution(100.0, 100.0, 100.0, count)
            },
            "root_dispatch_delay": distribution(root_mean, root_p95, root_p95, count)
        })
    }

    /// A trace replay reports the attribution rule and `root_late`, never the
    /// non-trace TTFT rule.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn default_trace_rules_report_both_nested_warnings() {
        let analyzer = BenchmarkWarningAnalyzer::new(guidellm_schemas::default_warning_rules());
        let warnings =
            analyzer.analyze_values(&trace_scheduler(0.002, 1), &trace_metrics(1.0, 1.0, 1));

        let codes: Vec<&str> = warnings
            .iter()
            .map(|warning| warning.code.as_str())
            .collect();
        assert_eq!(
            codes,
            vec!["trace_generation_delay_root_late", "root_late"],
            "{warnings:?}"
        );
        let attribution = &warnings[0];
        assert_eq!(attribution.unit, WarningUnit::Ratio);
        assert!((attribution.observed - 0.02).abs() < 1e-12);
        assert_eq!(attribution.target, 0.01);
        assert_eq!(attribution.sample_count, 1);
        assert!(
            attribution
                .message
                .contains("mean root dispatch delay was 1.000s"),
            "{}",
            attribution.message
        );
        assert!(
            attribution
                .message
                .contains("p95 root dispatch delay was 1.000s"),
            "{}",
            attribution.message
        );
    }

    /// The trace attribution rule requires both high generation delay and a
    /// late root dispatch.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn trace_attribution_requires_both_conditions() {
        let rule = default_rule("trace_generation_delay_root_late");

        let generation_only = analyze(
            rule.clone(),
            trace_scheduler(0.002, 1),
            trace_metrics(0.01, 0.01, 1),
        );
        assert!(generation_only.is_empty(), "{generation_only:?}");

        let root_only = analyze(
            rule.clone(),
            trace_scheduler(0.0001, 1),
            trace_metrics(1.0, 1.0, 1),
        );
        assert!(root_only.is_empty(), "{root_only:?}");

        let both = analyze(rule, trace_scheduler(0.002, 1), trace_metrics(1.0, 1.0, 1));
        assert_eq!(both.len(), 1, "{both:?}");
        assert_eq!(both[0].code, "trace_generation_delay_root_late");
    }

    /// The root-late any group lists only the statistic that passed.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn root_late_reports_only_the_passing_statistic() {
        let rule = default_rule("root_late");
        let metrics = json!({
            "root_dispatch_delay": distribution(0.1, 1.0, 1.0, 20)
        });
        let warnings = analyze(rule, json!({}), metrics);

        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let warning = &warnings[0];
        assert_eq!(warning.unit, WarningUnit::Seconds);
        assert!((warning.observed - 1.0).abs() < 1e-12);
        assert_eq!(warning.target, 0.75);
        assert_eq!(warning.sample_count, 20);
        assert!(
            warning.message.contains("p95 root dispatch delay"),
            "{}",
            warning.message
        );
        assert!(
            !warning.message.contains("mean root dispatch delay"),
            "{}",
            warning.message
        );
    }

    /// A checks tree produces the same warning as the top-level shorthand.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn checks_based_ratio_matches_shorthand() {
        let metric = MetricRef {
            name: "request_totals.errored".into(),
            statistic: WarningStatistic::Mean,
            scale: 1.0,
        };
        let relative_to = MetricRef {
            name: "request_totals.total".into(),
            statistic: WarningStatistic::Mean,
            scale: 1.0,
        };
        let shorthand = WarningRuleArgs {
            enabled: true,
            code: "error_rate".into(),
            metric: Some(metric.clone()),
            relative_to: Some(relative_to.clone()),
            operator: None,
            target: Some(0.05),
            checks: None,
            note: String::new(),
            when: None,
        };
        let explicit = WarningRuleArgs {
            enabled: true,
            code: "error_rate".into(),
            metric: None,
            relative_to: None,
            operator: None,
            target: None,
            checks: Some(WarningCheckNode::Comparison(WarningCheckComparison {
                metric,
                relative_to: Some(relative_to),
                operator: WarningOperator::Gt,
                target: 0.05,
            })),
            note: String::new(),
            when: None,
        };
        let metrics = json!({"request_totals": {"errored": 10, "total": 10}});

        let shorthand_warnings = analyze(shorthand, json!({}), metrics.clone());
        let checks_warnings = analyze(explicit, json!({}), metrics);

        assert_eq!(checks_warnings.len(), 1, "{checks_warnings:?}");
        assert_eq!(checks_warnings, shorthand_warnings);
        assert_eq!(
            checks_warnings[0].message,
            "request totals.errored was 100% of request totals.total (10 / 10; target 5%)."
        );
    }

    /// Every passing leaf is described, but the record follows the first leaf.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn mixed_units_follow_the_first_passing_leaf() {
        let ratio = WarningCheckComparison {
            metric: MetricRef {
                name: "generation_delay".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            },
            relative_to: Some(MetricRef {
                name: "request_latency.total".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            }),
            operator: WarningOperator::Gt,
            target: 0.25,
        };
        let count = WarningCheckComparison {
            metric: MetricRef {
                name: "request_totals.errored".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            },
            relative_to: None,
            operator: WarningOperator::Gt,
            target: 2.0,
        };
        let rule = WarningRuleArgs {
            enabled: true,
            code: "mixed".into(),
            metric: None,
            relative_to: None,
            operator: None,
            target: None,
            checks: Some(WarningCheckNode::Group(WarningCheckGroup {
                match_: WarningCheckMatch::Any,
                checks: vec![
                    WarningCheckNode::Comparison(ratio),
                    WarningCheckNode::Comparison(count),
                ],
            })),
            note: String::new(),
            when: None,
        };
        let scheduler = json!({
            "generation_delay": distribution(0.04, 0.04, 0.04, 2)
        });
        let metrics = json!({
            "request_latency": {"total": distribution(0.10, 0.10, 0.10, 2)},
            "request_totals": {"errored": 3, "total": 10}
        });

        let warnings = analyze(rule, scheduler, metrics);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let warning = &warnings[0];
        assert_eq!(warning.unit, WarningUnit::Ratio);
        assert!((warning.observed - 0.4).abs() < 1e-12);
        assert_eq!(warning.sample_count, 2);
        assert!(warning.message.contains("40%"), "{}", warning.message);
        assert!(
            warning.message.contains("request totals.errored was 3"),
            "{}",
            warning.message
        );
    }

    /// An unknown branch fails an all group and is reported on its own.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn unknown_metric_in_all_group_does_not_fire_rule() {
        let known = WarningCheckComparison {
            metric: MetricRef {
                name: "root_dispatch_delay".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            },
            relative_to: None,
            operator: WarningOperator::Gt,
            target: 0.1,
        };
        let missing = WarningCheckComparison {
            metric: MetricRef {
                name: "generation_dealy".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            },
            relative_to: None,
            operator: WarningOperator::Gt,
            target: 0.1,
        };
        let rule = WarningRuleArgs {
            enabled: true,
            code: "compound".into(),
            metric: None,
            relative_to: None,
            operator: None,
            target: None,
            checks: Some(WarningCheckNode::Group(WarningCheckGroup {
                match_: WarningCheckMatch::All,
                checks: vec![
                    WarningCheckNode::Comparison(known),
                    WarningCheckNode::Comparison(missing),
                ],
            })),
            note: String::new(),
            when: None,
        };
        let metrics = json!({
            "root_dispatch_delay": distribution(1.0, 1.0, 1.0, 1)
        });

        let warnings = analyze(rule, json!({}), metrics);
        assert_eq!(
            warnings
                .iter()
                .map(|warning| warning.code.as_str())
                .collect::<Vec<_>>(),
            vec!["unknown_metric"],
            "{warnings:?}"
        );
    }

    /// A zero count is skipped even when the target is zero.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn zero_count_integer_leaf_is_skipped() {
        let rule = comparison_rule("request_totals.errored", None, 0.0);
        let metrics = json!({"request_totals": {"errored": 0, "total": 10}});
        let warnings = analyze(rule, json!({}), metrics);
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    /// A metric scale applies to the resolved denominator.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn metric_scale_applies_before_comparison() {
        let rule = WarningRuleArgs {
            enabled: true,
            code: "generation_delay_ttft".into(),
            metric: Some(MetricRef {
                name: "generation_delay".into(),
                statistic: WarningStatistic::Mean,
                scale: 1.0,
            }),
            relative_to: Some(MetricRef {
                name: "time_to_first_token_ms.total".into(),
                statistic: WarningStatistic::Mean,
                scale: 0.001,
            }),
            operator: None,
            target: Some(0.01),
            checks: None,
            note: String::new(),
            when: None,
        };
        let scheduler = json!({
            "generation_delay": distribution(0.002, 0.002, 0.002, 1)
        });
        let metrics = json!({
            "time_to_first_token_ms": {
                "successful": Value::Null,
                "incomplete": Value::Null,
                "errored": Value::Null,
                "total": distribution(100.0, 100.0, 100.0, 1)
            }
        });

        let warnings = analyze(rule, scheduler, metrics);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0].unit, WarningUnit::Ratio);
        assert!((warnings[0].observed - 0.02).abs() < 1e-12);
        assert!(
            warnings[0].message.contains("2%"),
            "{}",
            warnings[0].message
        );
        assert!(
            warnings[0].message.contains("0.002s / 0.100s"),
            "{}",
            warnings[0].message
        );
    }
}
