//! HTML report view and shared-asset checks.
//!
//! ## WRITTEN BY AI ##

use std::path::PathBuf;

use guidellm_report::{build_report_view, render_html_report};
use serde_json::json;

#[test]
fn render_embeds_shared_assets_and_peak_kpis() {
    let report = json!({
        "metadata": {"guidellm_version": "0.6.0"},
        "config": {
            "spec": {
                "backend": {"model": "demo", "target": "http://localhost:8000"},
                "profile": {"kind": "synchronous"},
                "tokenizer": {"model": "unused"}
            }
        },
        "benchmarks": [{
            "start_time": 1_700_000_000.0,
            "strategy": {"type_": "constant", "rate": 1.5},
            "metrics": {
                "request_totals": {"successful": 10, "incomplete": 0, "errored": 0, "total": 10},
                "requests_per_second": {"total": {"mean": 1.5, "count": 10}},
                "tokens_per_second": {"total": {"mean": 12.0, "count": 10}},
                "output_tokens_per_second": {"total": {"mean": 8.0, "count": 10}},
                "prompt_tokens_per_second": {"total": {"mean": 4.0, "count": 10}},
                "request_latency": {"successful": {"percentiles": {"p95": 0.2, "p99": 0.4}}},
                "time_to_first_token_ms": {"successful": {"percentiles": {"p95": 20.0, "p99": 40.0}}},
                "inter_token_latency_ms": {"successful": {"percentiles": {"p95": 5.0, "p99": 9.0}}},
                "text": {
                    "tokens": {
                        "input": {"successful": {"mean": 8.0, "count": 10, "percentiles": {"p95": 8.0}}},
                        "output": {"successful": {"mean": 4.0, "count": 10, "percentiles": {"p95": 4.0}}}
                    }
                }
            },
            "requests": {"successful": []}
        }]
    });
    let view = build_report_view(&report);
    assert_eq!(view["runs"][0]["label"], "constant@1.50");
    assert_eq!(view["runs"][0]["request_rate"], 1.5);
    assert_eq!(view["runs"][0]["request_latency_p95_ms"], 200.0);
    assert_eq!(view["header"]["model"], "demo");
    assert_eq!(
        view["details"]["modality_sections"]["text"]["label"],
        "Text"
    );

    let html = render_html_report(&view);
    assert!(html.contains("<style>"));
    assert!(html.contains("function"));
    assert!(!html.contains("__GUIDELLM_REPORT_CSS__"));
    assert!(!html.contains("__GUIDELLM_REPORT_JS__"));
    assert!(!html.contains("__GUIDELLM_REPORT_JSON__"));
    assert!(!html.contains("__GUIDELLM_STATIC_TABLE__"));
    assert!(!html.contains("__GUIDELLM_KPI_RPS__"));
    assert!(html.contains("constant@1.50"));
    assert!(html.contains("id=\"kpi-rps\">1.50</div>"));
}

#[test]
fn rust_shaped_metrics_map_into_the_same_view() {
    let report = json!({
        "metadata": {"guidellm_version": "0.1.0+rust"},
        "config": {"spec": {"backend": {"target": "http://127.0.0.1:9"}, "profile": {"kind": "concurrent"}}},
        "benchmarks": [{
            "strategy": {"kind": "concurrent", "streams": 4},
            "metrics": {
                "requests_per_second": 3.0,
                "tokens_per_second": 30.0,
                "input_tokens_per_second": 10.0,
                "output_tokens_per_second": 20.0,
                "request_totals": {"successful": 2, "incomplete": 0, "errored": 1, "total": 3},
                "successful": {
                    "request_latency_ms": {"mean": 100.0, "count": 2, "percentiles": {"p95": 110.0, "p99": 120.0}},
                    "time_to_first_token_ms": {"mean": 10.0, "count": 2, "percentiles": {"p95": 12.0, "p99": 13.0}},
                    "input_tokens_per_request": {"mean": 8.0, "median": 8.0, "count": 2, "percentiles": {"p95": 8.0}}
                }
            },
            "requests": {
                "successful": [
                    {"request_latency": 0.1, "time_to_first_token_ms": 10.0, "inter_token_latency_ms": 2.0, "prompt_tokens": 8, "info": {"turn_index": 0, "history_len": 0, "agent_id": null}},
                    {"request_latency": 0.2, "time_to_first_token_ms": 20.0, "inter_token_latency_ms": 4.0, "prompt_tokens": 16, "info": {"turn_index": 1, "history_len": 1, "agent_id": "worker"}}
                ]
            }
        }]
    });
    let view = build_report_view(&report);
    assert_eq!(view["runs"][0]["label"], "concurrent@4");
    assert_eq!(view["runs"][0]["configured_concurrency"], 4);
    assert_eq!(view["runs"][0]["error_rate"], 1.0 / 3.0);
    assert_eq!(view["runs"][0]["request_latency_p95_ms"], 110.0);
    assert!(view["by_turn"].is_array());
    assert_eq!(view["turn_agents"][0]["label"], "default");
}

#[test]
fn html_assets_match_python_when_checkout_present() {
    let py = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../guidellm/src/guidellm/benchmark/outputs/html_report");
    if !py.is_dir() {
        return;
    }
    for name in ["template.html", "report.css", "report.js"] {
        let ours = std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("html_report")
                .join(name),
        )
        .unwrap();
        let theirs = std::fs::read(py.join(name)).unwrap();
        assert_eq!(
            ours, theirs,
            "{name} drifted from the Python package; copy it into crates/guidellm-report/html_report"
        );
    }
}

/// Users runs get a users@N label and their configured concurrency.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_runs_report_label_and_configured_concurrency() {
    let report = json!({
        "metadata": {"guidellm_version": "0.6.0"},
        "config": {"spec": {"backend": {"target": "http://127.0.0.1:9"}, "profile": {"kind": "users"}}},
        "benchmarks": [{
            "strategy": {
                "type_": "users",
                "users": 8,
                "rampup_duration": 5.0,
            },
            "metrics": {
                "requests_per_second": 3.0,
                "request_totals": {"successful": 2, "incomplete": 0, "errored": 0, "total": 2}
            },
            "requests": {"successful": []}
        }]
    });
    let view = build_report_view(&report);
    assert_eq!(view["runs"][0]["label"], "users@8");
    assert_eq!(view["runs"][0]["configured_concurrency"], 8);
}

/// Warning cards render into the report view and the placeholder is filled.
///
/// ## WRITTEN BY AI ##
#[test]
fn warning_cards_render_and_escape() {
    let report = json!({
        "metadata": {"guidellm_version": "0.6.0"},
        "config": {
            "spec": {
                "backend": {"model": "demo", "target": "http://localhost:8000"},
                "profile": {"kind": "synchronous"},
                "tokenizer": {"model": "unused"}
            }
        },
        "benchmarks": [{
            "start_time": 1_700_000_000.0,
            "strategy": {"type_": "constant", "rate": 1.5},
            "warnings": [{
                "code": "slow",
                "message": "mean <delay> was 1.000s",
                "observed": 1.0,
                "operator": "gt",
                "target": 0.5,
                "unit": "seconds",
                "sample_count": 1,
                "note": "check <this>"
            }],
            "metrics": {
                "request_totals": {"successful": 1, "incomplete": 0, "errored": 0, "total": 1},
                "requests_per_second": {"total": {"mean": 1.5, "count": 1}},
                "tokens_per_second": {"total": {"mean": 12.0, "count": 1}},
                "output_tokens_per_second": {"total": {"mean": 8.0, "count": 1}},
                "prompt_tokens_per_second": {"total": {"mean": 4.0, "count": 1}},
                "request_latency": {"successful": {"percentiles": {"p95": 0.2, "p99": 0.4}}},
                "time_to_first_token_ms": {"successful": {"percentiles": {"p95": 20.0, "p99": 40.0}}},
                "inter_token_latency_ms": {"successful": {"percentiles": {"p95": 5.0, "p99": 9.0}}},
                "text": {
                    "tokens": {
                        "input": {"successful": {"mean": 8.0, "count": 1, "percentiles": {"p95": 8.0}}},
                        "output": {"successful": {"mean": 4.0, "count": 1, "percentiles": {"p95": 4.0}}}
                    }
                }
            },
            "requests": {"successful": []}
        }]
    });
    let view = build_report_view(&report);
    let cards = view["warnings"].as_array().expect("warnings array");
    assert_eq!(cards.len(), 1);
    assert_eq!(cards[0]["strategy"], "constant@1.50");
    assert_eq!(cards[0]["code"], "slow");
    assert_eq!(cards[0]["operator"], "gt");
    assert_eq!(cards[0]["target"], 0.5);
    assert!(cards[0].get("threshold").is_none());

    let html = render_html_report(&view);
    assert!(html.contains("<section class=\"warnings\" aria-label=\"Warnings\">"));
    assert!(html.contains("warning-card-message"));
    assert!(html.contains("mean &lt;delay&gt; was 1.000s"));
    assert!(html.contains("check &lt;this&gt;"));
    assert!(!html.contains("__GUIDELLM_WARNINGS__"));
}
