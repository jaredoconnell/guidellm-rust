//! Synthetic audio → ConversationGraph. Encoding runs on the feed producer.

use guidellm_audio::{synthesize_audio, SyntheticAudioRequest};
use guidellm_config::SyntheticAudioDataArgs;
use guidellm_schemas::{ConversationGraph, ConversationTurnData, GenerationRequest, UsageMetrics};
use serde_json::Map;

use crate::DataError;

/// Produces one deterministic single-turn audio conversation per call.
pub struct SyntheticAudioGenerator {
    config: SyntheticAudioDataArgs,
    seed: u64,
    iteration: u64,
}

impl SyntheticAudioGenerator {
    pub fn new(config: SyntheticAudioDataArgs, seed: u64) -> Result<Self, DataError> {
        config.validate().map_err(DataError::Message)?;
        if !config.format.synthesis_supported() {
            return Err(DataError::Message(format!(
                "unsupported synthetic audio format '{}' in this port; use wav, mp3, or flac",
                config.format.as_str()
            )));
        }
        Ok(Self {
            config,
            seed,
            iteration: 0,
        })
    }

    pub fn next_graph(&mut self) -> Result<ConversationGraph, DataError> {
        let row_index = self.iteration;
        self.iteration += 1;
        let input = synthesize_audio(SyntheticAudioRequest {
            duration_seconds: self.config.duration_seconds,
            sample_rate: self.config.sample_rate,
            content: self.config.content,
            format: self.config.format,
            seed: self.seed,
            row_index,
        })
        .map_err(|err| DataError::Message(err.to_string()))?;

        let node_id = format!("audio-{row_index}");
        let turn = ConversationTurnData {
            node_id: node_id.clone(),
            agent_id: "default".into(),
            parents: Vec::new(),
            columns: Map::new(),
            settings: None,
        };
        let mut request = GenerationRequest::new("", 0, None);
        request.text = None;
        request.input_metrics = UsageMetrics::default();
        request.input_metrics.add_audio_metrics(&input);
        request.output_metrics = UsageMetrics::default();
        request.audio = vec![input];

        ConversationGraph::from_turns(
            Some(format!("audio-graph-{row_index}")),
            vec![(turn, request)],
        )
        .map_err(DataError::from)
    }
}
