//! Override carry-forward semantics.
//!
//! ## WRITTEN BY AI ##

use guidellm_config::{
    build_run_scenario, overrides_to_benchmarks, ConstraintArgs, ProfileArgs, RunSpec, BLANK,
};
use serde_json::{json, Value};

fn override_values(items: &[Value]) -> Vec<Value> {
    items.to_vec()
}

/// Blank and past-end positions reuse the most recent prior value.
///
/// ## WRITTEN BY AI ##
#[test]
fn blank_and_overflow_reuse_last_value() {
    let overrides = vec![
        (
            "profile.streams".to_string(),
            override_values(&[json!(1), json!(5)]),
        ),
        (
            "constraints[0].seconds".to_string(),
            override_values(&[json!(10), json!(20), json!(30)]),
        ),
    ];
    let benchmarks = overrides_to_benchmarks(&overrides);
    assert_eq!(benchmarks.len(), 3);
    assert_eq!(benchmarks[2]["profile.streams"], json!(5));
    assert_eq!(benchmarks[2]["constraints[0].seconds"], json!(30));
}

/// Positions before an override's first value leave the key unset.
///
/// ## WRITTEN BY AI ##
#[test]
fn leading_blank_leaves_key_unset() {
    let overrides = vec![(
        "profile.rate".to_string(),
        override_values(&[json!(BLANK), json!(2)]),
    )];
    let benchmarks = overrides_to_benchmarks(&overrides);
    assert!(benchmarks[0].get("profile.rate").is_none());
    assert_eq!(benchmarks[1]["profile.rate"], json!(2));
}

/// End-to-end: carried-forward rows give equal-length lists to the resolver.
///
/// ## WRITTEN BY AI ##
#[test]
fn end_to_end_override_lengths_follow_carry_forward() {
    let spec = RunSpec {
        backend: Some("kind=openai_http,target=http://localhost:8000".into()),
        profile: Some("kind=concurrent".into()),
        constraints: vec!["kind=max_duration".into()],
        data: vec![r#"{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}"#.into()],
        overrides: vec![
            ("profile.streams".into(), "1,5".into()),
            ("constraints[0].seconds".into(), "10,20,30".into()),
        ],
        ..Default::default()
    };
    let scenario = build_run_scenario(&spec).expect("scenario");

    match &scenario.spec.profile.known {
        ProfileArgs::Concurrent { streams, .. } => assert_eq!(streams, &vec![1, 5, 5]),
        other => panic!("unexpected profile: {other:?}"),
    }
    match &scenario.spec.constraints[0] {
        ConstraintArgs::MaxDuration {
            seconds: Some(seconds),
            ..
        } => assert_eq!(seconds.at(2), Some(30.0)),
        other => panic!("unexpected constraint: {other:?}"),
    }
}
