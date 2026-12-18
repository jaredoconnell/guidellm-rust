//! Parse the two prototype example CLI shapes end-to-end.

use guidellm_config::{
    build_run_scenario, cli_field, cli_field_list, parse_overrides, BenchmarkScenario, ProfileArgs,
    RunSpec,
};
use serde_json::{Map, Value};

/// First example: synchronous + DAG branches + dual constraints.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_sync_dag_example() {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions,validate_backend=false,model=Qwen/Qwen3-0.6B",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("tokenizer", "kind=huggingface_auto,model=Qwen/Qwen3-0.6B").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=synchronous").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "constraints",
        &[
            "kind=max_requests,count=15".into(),
            "kind=max_duration,seconds=20".into(),
        ],
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"{"kind":"synthetic_text","prompt_tokens":256,"output_tokens":128,"turns":10,"branches":[{"at_turn":3,"turns":4,"merge_after":3}]}"#.into()],
    )
    .unwrap();
    fields.insert(k, v);

    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    match &*scenario.spec.profile {
        ProfileArgs::Synchronous { .. } => {}
        _ => panic!("expected synchronous"),
    }
    match &scenario.spec.data[0] {
        guidellm_config::DataArgs::SyntheticText(d) => {
            assert_eq!(d.turns, 10);
            assert_eq!(d.branches.len(), 1);
            assert_eq!(d.branches[0].at_turn, 3);
            assert_eq!(d.branches[0].merge_after, 3);
        }
        _ => panic!("expected synthetic_text"),
    }
}

/// Synthetic audio ArgString parses into the upstream config shape.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_synthetic_audio_args() {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,request_format=/v1/audio/speech",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=synchronous").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &["kind=synthetic_audio,duration_seconds=0.25,sample_rate=24000,content=noise,format=flac"
            .into()],
    )
    .unwrap();
    fields.insert(k, v);

    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    match &scenario.spec.data[0] {
        guidellm_config::DataArgs::SyntheticAudio(audio) => {
            assert!((audio.duration_seconds - 0.25).abs() < 1e-9);
            assert_eq!(audio.sample_rate, 24_000);
            assert_eq!(
                audio.content,
                guidellm_schemas::SyntheticAudioContent::Noise
            );
            assert_eq!(audio.format, guidellm_schemas::AudioFormat::Flac);
        }
        _ => panic!("expected synthetic_audio"),
    }
    assert_eq!(
        scenario.spec.backend.as_openai().request_format,
        guidellm_config::RequestFormat::AudioSpeech
    );
}

/// Second example: concurrent streams + constraint seconds list overrides.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_concurrent_override_example() {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8001,request_format=/v1/chat/completions,timeout=30,timeout_connect=10",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=concurrent").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}"#.into()],
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_duration".into()]).unwrap();
    fields.insert(k, v);
    fields.insert(
        "tokenizer".into(),
        serde_json::json!({"kind":"huggingface_auto","model":"gpt2"}),
    );

    let overrides = parse_overrides(&[
        (
            "profile.streams".into(),
            "1,5,25,50,75,100,200,300,500,1000,2000,3000".into(),
        ),
        (
            "constraints[0].seconds".into(),
            "60,120,120,240,240,300,300,400,400,600,900,1200".into(),
        ),
    ])
    .unwrap();
    assert_eq!(overrides.len(), 12);

    let scenario = BenchmarkScenario::merge_cli(None, fields, overrides).unwrap();
    scenario.spec.validate().unwrap();
    match &*scenario.spec.profile {
        ProfileArgs::Concurrent { streams, .. } => {
            assert_eq!(streams.len(), 12);
            assert_eq!(streams[0], 1);
            assert_eq!(streams[11], 3000);
        }
        _ => panic!("expected concurrent"),
    }
    match &scenario.spec.constraints[0] {
        guidellm_config::ConstraintArgs::MaxDuration {
            seconds: Some(seconds),
            ..
        } => {
            let list = seconds.as_list();
            assert_eq!(list.len(), 12);
            assert_eq!(list[0], 60.0);
            assert_eq!(list[1], 120.0);
            assert_eq!(list[11], 1200.0);
        }
        guidellm_config::ConstraintArgs::MaxDuration { seconds: None, .. } => {
            panic!("expected max_duration.seconds from overrides");
        }
        _ => panic!("expected max_duration"),
    }
    let _ = Value::Null;
}

/// Reported parity command: knee profile with explicit `initial_streams`.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_knee_initial_streams_example() {
    let scenario = build_run_scenario(&RunSpec {
        backend: Some("kind=openai_http,target=http://localhost:8000".into()),
        profile: Some(r#"{"kind":"knee","initial_streams":[1,5,10,20,40,80,160]}"#.into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1000,output_tokens=1000".into()],
        constraints: vec!["kind=max_duration,seconds=60".into()],
        ..Default::default()
    })
    .unwrap();
    scenario.spec.validate().unwrap();
    match &*scenario.spec.profile {
        ProfileArgs::Knee(args) => {
            assert_eq!(
                args.resolved_initial_streams(),
                vec![1, 5, 10, 20, 40, 80, 160]
            );
        }
        _ => panic!("expected knee"),
    }
    assert_eq!(scenario.spec.profile.planned_strategy_count(), 7);
}

/// Bare max_duration without seconds/override must fail validation.
///
/// ## WRITTEN BY AI ##
#[test]
fn bare_max_duration_without_override_fails() {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=synchronous").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}"#.into()],
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_duration".into()]).unwrap();
    fields.insert(k, v);
    fields.insert(
        "tokenizer".into(),
        serde_json::json!({"kind":"huggingface_auto","model":"gpt2"}),
    );

    let err = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("max_duration.seconds is required"),
        "unexpected error: {msg}"
    );
}

fn base_fields() -> Map<String, Value> {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=synchronous").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"{"kind":"synthetic_text","prompt_tokens":1,"output_tokens":1}"#.into()],
    )
    .unwrap();
    fields.insert(k, v);
    fields.insert(
        "tokenizer".into(),
        serde_json::json!({"kind":"huggingface_auto","model":"gpt2"}),
    );
    fields
}

/// New error / OSD constraint kinds parse with Python-matching defaults.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_new_constraint_kinds_and_defaults() {
    use guidellm_config::{ConstraintArgs, OverSaturationMode, StoppingScope};

    let mut fields = base_fields();
    let (k, v) = cli_field_list(
        "constraints",
        &[
            "kind=max_errors,count=10,stopping_scope=all".into(),
            "kind=max_error_rate,rate=0.05".into(),
            "kind=max_global_error_rate,rate=0.1".into(),
            "kind=over_saturation".into(),
        ],
    )
    .unwrap();
    fields.insert(k, v);

    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    assert_eq!(scenario.spec.constraints.len(), 4);

    match &scenario.spec.constraints[0] {
        ConstraintArgs::MaxErrors {
            count: Some(c),
            stopping_scope,
        } => {
            assert_eq!(c.at(0), Some(10));
            assert_eq!(*stopping_scope, StoppingScope::All);
        }
        _ => panic!("expected max_errors"),
    }
    match &scenario.spec.constraints[1] {
        ConstraintArgs::MaxErrorRate {
            rate: Some(r),
            window,
            stopping_scope,
        } => {
            assert!((r.at(0).unwrap() - 0.05).abs() < 1e-9);
            assert_eq!(*window, 30);
            assert_eq!(*stopping_scope, StoppingScope::Current);
        }
        _ => panic!("expected max_error_rate"),
    }
    match &scenario.spec.constraints[2] {
        ConstraintArgs::MaxGlobalErrorRate {
            rate: Some(r),
            minimum,
            ..
        } => {
            assert!((r.at(0).unwrap() - 0.1).abs() < 1e-9);
            assert_eq!(*minimum, 30);
        }
        _ => panic!("expected max_global_error_rate"),
    }
    match &scenario.spec.constraints[3] {
        ConstraintArgs::OverSaturation {
            mode,
            min_seconds,
            max_window_seconds,
            moe_threshold,
            ..
        } => {
            assert_eq!(*mode, OverSaturationMode::Enforce);
            assert_eq!(*min_seconds, 30.0);
            assert_eq!(*max_window_seconds, 120.0);
            assert_eq!(*moe_threshold, 2.0);
        }
        _ => panic!("expected over_saturation"),
    }
}

/// Invalid error rates (not in (0, 1)) fail validation.
///
/// ## WRITTEN BY AI ##
#[test]
fn invalid_error_rate_fails_validation() {
    let mut fields = base_fields();
    let (k, v) = cli_field_list("constraints", &["kind=max_error_rate,rate=1.5".into()]).unwrap();
    fields.insert(k, v);
    let err = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap_err();
    assert!(
        err.to_string().contains("0 < rate < 1"),
        "unexpected: {err}"
    );
}

/// Override list merge works for max_errors.count and max_error_rate.rate.
///
/// ## WRITTEN BY AI ##
#[test]
fn override_merges_error_constraint_lists() {
    use guidellm_config::ConstraintArgs;

    let mut fields = base_fields();
    let (k, v) = cli_field("profile", "kind=concurrent").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "constraints",
        &["kind=max_errors".into(), "kind=max_error_rate".into()],
    )
    .unwrap();
    fields.insert(k, v);

    let overrides = parse_overrides(&[
        ("profile.streams".into(), "1,2,3".into()),
        ("constraints[0].count".into(), "5,10,15".into()),
        ("constraints[1].rate".into(), "0.1,0.2,0.3".into()),
    ])
    .unwrap();

    let scenario = BenchmarkScenario::merge_cli(None, fields, overrides).unwrap();
    scenario.spec.validate().unwrap();

    match &scenario.spec.constraints[0] {
        ConstraintArgs::MaxErrors {
            count: Some(count), ..
        } => {
            assert_eq!(count.as_list(), vec![5, 10, 15]);
        }
        _ => panic!("expected max_errors"),
    }
    match &scenario.spec.constraints[1] {
        ConstraintArgs::MaxErrorRate {
            rate: Some(rate), ..
        } => {
            assert_eq!(rate.as_list(), vec![0.1, 0.2, 0.3]);
        }
        _ => panic!("expected max_error_rate"),
    }
}

fn constraint_spec(constraint: &str) -> RunSpec {
    RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,validate_backend=false".into(),
        ),
        profile: Some("kind=synchronous".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        constraints: vec![constraint.into()],
        outputs: vec!["kind=console".into()],
        ..Default::default()
    }
}

/// Order is the `ConstraintArgs` serde variant order, not a separate registry.
const CONSTRAINT_USAGE: &str = "Expected format: kind=<type>,key=value,... or JSON/YAML object with a 'kind' field\n  Valid kinds: max_requests, min_requests, max_duration, max_errors, max_error_rate, max_global_error_rate, over_saturation";

/// A bare constraint type is not a config object.
///
/// ## WRITTEN BY AI ##
#[test]
fn bare_constraint_reports_invalid_config_value() {
    let err = build_run_scenario(&constraint_spec("max_duration,seconds=15"))
        .unwrap_err()
        .to_string();
    assert_eq!(
        err,
        format!(
            "Invalid value for '--constraint': invalid config value (expected key=value pairs or JSON/YAML object).\n{CONSTRAINT_USAGE}"
        )
    );
}

/// Key=value without `kind` names the missing discriminator.
///
/// ## WRITTEN BY AI ##
#[test]
fn constraint_without_kind_reports_missing_key() {
    let err = build_run_scenario(&constraint_spec("seconds=15"))
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("Invalid value for '--constraint': missing required key 'kind'."));
    assert!(err.contains(CONSTRAINT_USAGE));
}

/// An unregistered kind lists the valid ones.
///
/// ## WRITTEN BY AI ##
#[test]
fn unknown_constraint_kind_reports_invalid_kind() {
    let err = build_run_scenario(&constraint_spec("kind=not_a_constraint"))
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("Invalid value for '--constraint': invalid kind 'not_a_constraint'."));
    assert!(err.contains(CONSTRAINT_USAGE));
}

/// `kind=max_duration,seconds=15` still builds a scenario.
///
/// ## WRITTEN BY AI ##
#[test]
fn kind_max_duration_still_parses() {
    let scenario = build_run_scenario(&constraint_spec("kind=max_duration,seconds=15")).unwrap();
    match &scenario.spec.constraints[0] {
        guidellm_config::ConstraintArgs::MaxDuration {
            seconds: Some(seconds),
            ..
        } => {
            assert_eq!(seconds.at(0), Some(15.0));
        }
        _ => panic!("expected max_duration"),
    }
}

/// `kind=min_requests` keeps queuing until the processed count is set.
///
/// ## WRITTEN BY AI ##
#[test]
fn kind_min_requests_parses() {
    let scenario = build_run_scenario(&constraint_spec("kind=min_requests,count=8")).unwrap();
    match &scenario.spec.constraints[0] {
        guidellm_config::ConstraintArgs::MinRequests {
            count: Some(count), ..
        } => {
            assert_eq!(count.at(0), Some(8));
        }
        _ => panic!("expected min_requests"),
    }
}

/// Replay profile and nested trace data use the Python kind names.
///
/// ## WRITTEN BY AI ##
#[test]
fn replay_profile_and_trace_data_parse() {
    let mut fields = Map::new();
    let (k, v) = cli_field(
        "profile",
        "kind=replay,schedule_turn=timestamp,time_scale=0.5",
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("backend", "kind=openai_http,target=http://localhost:8000").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"kind=trace_synthetic,source.kind=json_file,source.path=replay.jsonl,time_scale=2,copies=3,copy_offset=0"#.into()],
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=1".into()]).unwrap();
    fields.insert(k, v);
    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    match scenario.spec.profile.known {
        ProfileArgs::Replay {
            time_scale,
            schedule_turn,
            ..
        } => {
            assert!((time_scale - 0.5).abs() < 1e-9);
            assert_eq!(schedule_turn, guidellm_config::ScheduleTurn::Timestamp);
        }
        _ => panic!("expected replay"),
    }
    match &scenario.spec.data[0] {
        guidellm_config::DataArgs::TraceSynthetic(trace) => {
            assert_eq!(trace.copies, 3);
            assert!((trace.time_scale - 2.0).abs() < 1e-9);
            assert!((trace.copy_offset - 0.0).abs() < 1e-9);
        }
        other => panic!("expected trace_synthetic, got {other:?}"),
    }
}

/// Trace requeue-delay derivation defaults on and serializes only when off.
///
/// ## WRITTEN BY AI ##
#[test]
fn trace_calculate_requeue_delay_defaults_true_and_serializes_only_when_false() {
    let default: guidellm_config::DataArgs = serde_json::from_str(
        r#"{"kind":"trace_synthetic","source":{"kind":"json_file","path":"traces.jsonl"}}"#,
    )
    .unwrap();
    let guidellm_config::DataArgs::TraceSynthetic(trace) = default else {
        panic!("expected trace_synthetic");
    };
    assert!(trace.calculate_requeue_delay);
    let value = serde_json::to_value(&trace).unwrap();
    assert!(value.get("calculate_requeue_delay").is_none());

    let disabled: guidellm_config::DataArgs = serde_json::from_str(
        r#"{"kind":"trace_synthetic","source":{"kind":"json_file","path":"traces.jsonl"},"calculate_requeue_delay":false}"#,
    )
    .unwrap();
    let guidellm_config::DataArgs::TraceSynthetic(trace) = disabled else {
        panic!("expected trace_synthetic");
    };
    assert!(!trace.calculate_requeue_delay);
    let value = serde_json::to_value(&trace).unwrap();
    assert_eq!(value["calculate_requeue_delay"], Value::Bool(false));

    let (_, arg_string) = cli_field(
        "data",
        "kind=trace_synthetic,source.kind=json_file,source.path=traces.jsonl,calculate_requeue_delay=false",
    )
    .unwrap();
    let parsed: guidellm_config::DataArgs = serde_json::from_value(arg_string).unwrap();
    let guidellm_config::DataArgs::TraceSynthetic(trace) = parsed else {
        panic!("expected trace_synthetic");
    };
    assert!(!trace.calculate_requeue_delay);
}

/// Trace max_concurrent_sessions survives CLI ArgString parsing.
///
/// ## WRITTEN BY AI ##
#[test]
fn trace_max_concurrent_sessions_parses_from_arg_string() {
    let (_, value) = cli_field(
        "data",
        "kind=weka,source.kind=json_file,source.path=traces.jsonl,max_context_len=150000,max_concurrent_sessions=30",
    )
    .unwrap();
    let data: guidellm_config::DataArgs = serde_json::from_value(value).unwrap();
    let guidellm_config::DataArgs::Weka(cfg) = data else {
        panic!("expected weka");
    };
    assert_eq!(cfg.trace.max_concurrent_sessions, Some(30));
    assert_eq!(cfg.trace.min_concurrent_sessions, None);
}

/// The profile `prefetch` key is the same as Python's and round-trips.
///
/// ## WRITTEN BY AI ##
#[test]
fn profile_prefetch_is_the_python_id() {
    use guidellm_config::MinPrefetch;

    let zero: ProfileArgs = serde_json::from_str(r#"{"kind":"replay","prefetch":0}"#).unwrap();
    assert_eq!(zero.min_prefetch(), MinPrefetch::Count(0));
    assert_eq!(
        serde_json::to_value(&zero).unwrap()["prefetch"],
        serde_json::json!(0)
    );
    let all: ProfileArgs = serde_json::from_str(r#"{"kind":"replay","prefetch":"all"}"#).unwrap();
    assert_eq!(all.min_prefetch(), MinPrefetch::Count(-1));
    let start: ProfileArgs =
        serde_json::from_str(r#"{"kind":"replay","prefetch":"start"}"#).unwrap();
    assert_eq!(start.min_prefetch(), MinPrefetch::Start);
    let explicit: ProfileArgs = serde_json::from_str(r#"{"kind":"replay","prefetch":3}"#).unwrap();
    assert_eq!(explicit.min_prefetch(), MinPrefetch::Count(3));
    assert_eq!(
        serde_json::to_value(&explicit).unwrap()["prefetch"],
        serde_json::json!(3)
    );
}

/// The old port-only `min_prefetch` CLI key now points at `prefetch`.
///
/// ## WRITTEN BY AI ##
#[test]
fn profile_min_prefetch_is_rejected_with_rename_hint() {
    let spec = RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,validate_backend=false".into(),
        ),
        profile: Some("kind=replay,min_prefetch=0".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        constraints: vec!["kind=max_requests,count=1".into()],
        outputs: vec!["kind=console".into()],
        ..Default::default()
    };
    let err = build_run_scenario(&spec).unwrap_err().to_string();
    assert!(
        err.contains("min_prefetch was renamed to prefetch"),
        "unexpected error: {err}"
    );
}

fn trace_scenario(data: &str) -> Result<BenchmarkScenario, String> {
    let mut fields = Map::new();
    let (k, v) = cli_field("backend", "kind=openai_http,target=http://localhost:8000").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=replay").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("data", &[data.to_string()]).unwrap();
    fields.insert(k, v);
    fields.insert(
        "tokenizer".into(),
        serde_json::json!({"kind":"huggingface_auto","model":"gpt2"}),
    );
    BenchmarkScenario::merge_cli(None, fields, vec![]).map_err(|err| err.to_string())
}

/// Concurrent-session bounds reject zero and min above max.
///
/// ## WRITTEN BY AI ##
#[test]
fn trace_concurrent_session_bounds_validate() {
    let base = "kind=trace_synthetic,source.kind=json_file,source.path=traces.jsonl";
    let err = trace_scenario(&format!("{base},max_concurrent_sessions=0")).unwrap_err();
    assert!(
        err.contains("max_concurrent_sessions must be >= 1"),
        "unexpected error: {err}"
    );

    let err = trace_scenario(&format!("{base},min_concurrent_sessions=0")).unwrap_err();
    assert!(
        err.contains("min_concurrent_sessions must be >= 1"),
        "unexpected error: {err}"
    );

    let err = trace_scenario(&format!(
        "{base},min_concurrent_sessions=4,max_concurrent_sessions=2"
    ))
    .unwrap_err();
    assert!(
        err.contains("min_concurrent_sessions cannot be greater than max_concurrent_sessions"),
        "unexpected error: {err}"
    );

    let scenario = trace_scenario(&format!(
        "{base},min_concurrent_sessions=2,max_concurrent_sessions=4"
    ))
    .unwrap();
    scenario.spec.validate().unwrap();
}

/// Top-level trace `load_kwargs` merge into a nested Hugging Face `source`.
///
/// ## WRITTEN BY AI ##
#[test]
fn mooncake_trace_merges_load_kwargs_into_hf_source() {
    let mut fields = Map::new();
    let (k, v) = cli_field("backend", "kind=openai_http,target=http://localhost:8000").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field("profile", "kind=concurrent,streams=5").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list(
        "data",
        &[r#"kind=mooncake,source.kind=huggingface,source.source=valeriol29/mooncake-traces,load_kwargs.name=mooncake"#.into()],
    )
    .unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=1".into()]).unwrap();
    fields.insert(k, v);
    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    match &scenario.spec.data[0] {
        guidellm_config::DataArgs::Mooncake(mooncake) => {
            assert_eq!(
                mooncake.trace.load_kwargs.get("name"),
                Some(&Value::String("mooncake".into()))
            );
            let merged = mooncake.trace.load_source_args();
            match merged {
                guidellm_config::DataArgs::HuggingFace { load_kwargs, .. } => {
                    assert_eq!(
                        load_kwargs.get("name"),
                        Some(&Value::String("mooncake".into()))
                    );
                }
                other => panic!("expected huggingface source, got {other:?}"),
            }
        }
        other => panic!("expected mooncake data, got {other:?}"),
    }
}

/// Users profile parses with only users and rampup (think time is dataset data).
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_users_profile_example() {
    let mut fields = base_fields();
    let (k, v) = cli_field("profile", "kind=users,users=8,rampup_duration=10").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=15".into()]).unwrap();
    fields.insert(k, v);

    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    scenario.spec.validate().unwrap();
    let profile = &*scenario.spec.profile;
    match profile {
        ProfileArgs::Users(args) => {
            assert_eq!(args.users, vec![8]);
            assert_eq!(args.rampup_duration, Some(10.0));
        }
        _ => panic!("expected users"),
    }
    assert_eq!(profile.strategy_types(), vec!["users".to_string()]);
    assert_eq!(profile.planned_strategy_count(), 1);
    assert_eq!(profile.streams_list(), vec![8]);
    assert!(!profile.defines_arrival_schedule());
}

/// `--override profile.users 2,4,8` fans out into a merged users list.
///
/// ## WRITTEN BY AI ##
#[test]
fn parse_users_override_sweep() {
    let mut fields = base_fields();
    let (k, v) = cli_field("profile", "kind=users").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=15".into()]).unwrap();
    fields.insert(k, v);

    let overrides = parse_overrides(&[("profile.users".into(), "2,4,8".into())]).unwrap();
    assert_eq!(overrides.len(), 3);

    let scenario = BenchmarkScenario::merge_cli(None, fields, overrides).unwrap();
    scenario.spec.validate().unwrap();
    let profile = &*scenario.spec.profile;
    match profile {
        ProfileArgs::Users(args) => {
            assert_eq!(args.users, vec![2, 4, 8]);
        }
        _ => panic!("expected users"),
    }
    assert_eq!(profile.planned_strategy_count(), 3);
    assert_eq!(
        profile.strategy_types(),
        vec![
            "users".to_string(),
            "users".to_string(),
            "users".to_string()
        ]
    );
    assert_eq!(profile.streams_list(), vec![2, 4, 8]);
}

/// Overrides that change a non-list users field between entries are rejected.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_override_rejects_mismatched_rampup() {
    let mut fields = base_fields();
    let (k, v) = cli_field("profile", "kind=users,users=2").unwrap();
    fields.insert(k, v);
    let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=15".into()]).unwrap();
    fields.insert(k, v);

    let overrides = parse_overrides(&[
        ("profile.users".into(), "2,4".into()),
        ("profile.rampup_duration".into(), "1,2".into()),
    ])
    .unwrap();
    let err = BenchmarkScenario::merge_cli(None, fields, overrides).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("warmup/cooldown/rampup/prefetch must match"),
        "unexpected error: {msg}"
    );
}

/// Users profile validation: missing/zero users and a negative ramp.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_profile_validation_errors() {
    for (profile_str, expected) in [
        ("kind=users", "users profile requires users"),
        ("kind=users,users=0", "users values must be positive"),
        (
            "kind=users,users=2,rampup_duration=-1",
            "users rampup_duration must be >= 0",
        ),
    ] {
        let mut fields = base_fields();
        let (k, v) = cli_field("profile", profile_str).unwrap();
        fields.insert(k, v);
        let (k, v) = cli_field_list("constraints", &["kind=max_requests,count=15".into()]).unwrap();
        fields.insert(k, v);
        // Validation runs inside merge_cli (see bare_max_duration_without_override_fails).
        let err = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(expected),
            "for {profile_str}: unexpected error: {msg}"
        );
    }
}

/// A bare users profile without an override fails validation.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_profile_requires_users() {
    let spec = RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,validate_backend=false".into(),
        ),
        profile: Some("kind=users".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        constraints: vec!["kind=max_requests,count=15".into()],
        outputs: vec!["kind=console".into()],
        ..Default::default()
    };
    let err = build_run_scenario(&spec).unwrap_err().to_string();
    assert!(
        err.contains("users profile requires users"),
        "unexpected error: {err}"
    );
}

/// The users field accepts scalars, integer-valued floats, lists, and strings.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_scalar_and_list_json_accepted() {
    for (json, expected) in [
        (r#"{"kind":"users","users":8}"#, vec![8]),
        (r#"{"kind":"users","users":8.0}"#, vec![8]),
        (r#"{"kind":"users","users":[2,4]}"#, vec![2, 4]),
        (r#"{"kind":"users","users":"[8,16]"}"#, vec![8, 16]),
        (r#"{"kind":"users","users":"8"}"#, vec![8]),
    ] {
        let profile: ProfileArgs = serde_json::from_str(json).unwrap();
        match &profile {
            ProfileArgs::Users(args) => assert_eq!(args.users, expected, "for {json}"),
            _ => panic!("expected users for {json}"),
        }
    }
}

/// A stale profile-level think_time key is rejected on the CLI.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_profile_rejects_stale_think_time() {
    let spec = RunSpec {
        backend: Some(
            "kind=openai_http,target=http://localhost:8000,validate_backend=false".into(),
        ),
        profile: Some("kind=users,users=2,think_time=1".into()),
        data: vec!["kind=synthetic_text,prompt_tokens=1".into()],
        constraints: vec!["kind=max_requests,count=15".into()],
        outputs: vec!["kind=console".into()],
        ..Default::default()
    };
    let err = build_run_scenario(&spec).unwrap_err().to_string();
    assert!(err.contains("think_time fields were removed"), "{err}");
}

/// Python profile dumps may carry `prefetch`; reports still load.
///
/// ## WRITTEN BY AI ##
#[test]
fn users_profile_tolerates_python_prefetch_field() {
    let parsed: ProfileArgs = serde_json::from_str(
        r#"{"kind":"users","users":[2,4],"rampup_duration":1.0,"prefetch":0}"#,
    )
    .expect("python users profile should load");
    match parsed {
        ProfileArgs::Users(args) => assert_eq!(args.users, vec![2, 4]),
        _ => panic!("expected users"),
    }
}

/// `multiturn_reasoning` accepts bool/template values and validates the
/// `{reasoning}` placeholder.
///
/// ## WRITTEN BY AI ##
#[test]
fn multiturn_reasoning_parses_and_validates() {
    use guidellm_config::MultiturnReasoning;

    let mut fields = base_fields();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,multiturn_reasoning=true",
    )
    .unwrap();
    fields.insert(k, v);
    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    assert_eq!(
        scenario.spec.backend.as_openai().multiturn_reasoning,
        MultiturnReasoning::Bool(true)
    );

    let mut fields = base_fields();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,multiturn_reasoning=<r>{reasoning}</r>",
    )
    .unwrap();
    fields.insert(k, v);
    let scenario = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap();
    assert_eq!(
        scenario.spec.backend.as_openai().multiturn_reasoning,
        MultiturnReasoning::Template("<r>{reasoning}</r>".into())
    );

    let mut fields = base_fields();
    let (k, v) = cli_field(
        "backend",
        "kind=openai_http,target=http://localhost:8000,multiturn_reasoning=no-placeholder",
    )
    .unwrap();
    fields.insert(k, v);
    let err = BenchmarkScenario::merge_cli(None, fields, vec![]).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("multiturn_reasoning string must contain '{reasoning}' placeholder"),
        "unexpected error: {msg}"
    );
}
