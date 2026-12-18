//! One-pass JSON scan. Prompt text is counted with the Python mock tokenizer
//! rule (`word`, punctuation, or whitespace run) and is not stored unless a
//! real processor needs the string.

use crate::config::MockServerConfig;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scan {
    pub stream: bool,
    pub max_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub include_usage: bool,
    /// GuideLLM's synthetic workloads ask for an exact output length.
    pub ignore_eos: bool,
    pub tool_choice_required: bool,
    /// First function name under `tools`, when the body names one.
    pub tool_name: Option<String>,
    /// Completions: explicit `"stop": null` means emit `max_tokens` exactly.
    pub stop_is_null: bool,
    pub text_tokens: u64,
    pub prompt_text: Option<String>,
    pub images: u64,
    pub videos: u64,
    pub audio_parts: u64,
    pub audio_seconds: f64,
    pub detokenize_len: u64,
    pub modalities_seen: bool,
    pub modalities_audio: bool,
    pub modalities_text: bool,
}

impl Default for Scan {
    fn default() -> Self {
        Self {
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            max_output_tokens: None,
            include_usage: false,
            ignore_eos: false,
            tool_choice_required: false,
            tool_name: None,
            stop_is_null: false,
            text_tokens: 0,
            prompt_text: None,
            images: 0,
            videos: 0,
            audio_parts: 0,
            audio_seconds: 0.0,
            detokenize_len: 0,
            modalities_seen: false,
            modalities_audio: false,
            modalities_text: false,
        }
    }
}

#[derive(Debug)]
pub(crate) struct ScanError;

impl Scan {
    /// Chat prefers `max_completion_tokens`, then `max_tokens`. Zero is a real cap.
    pub(crate) fn chat_cap(&self) -> Option<u64> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    pub(crate) fn responses_cap(&self) -> Option<u64> {
        self.max_output_tokens
    }

    /// `ignore_eos` asks the server to emit the full token budget instead of
    /// stopping at EOS, which is how GuideLLM requests synthetic fixed lengths.
    pub(crate) fn fixed_output(&self) -> bool {
        self.ignore_eos
    }
}

/// JSON object key the one-pass parser cares about; everything else is `Other`.
/// Matching by enum (set when a key string is read) avoids re-comparing the
/// raw key bytes at every value site.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Key {
    Other,
    Stream,
    MaxTokens,
    MaxCompletionTokens,
    MaxOutputTokens,
    IncludeUsage,
    IgnoreEos,
    ToolChoice,
    Tools,
    Name,
    Content,
    Text,
    Prompt,
    Input,
    Instructions,
    Type,
    Data,
    Format,
    Stop,
    Tokens,
    InputAudio,
    Modalities,
}

/// Character class used by [`Tok`] to collapse consecutive same-class
/// characters into a single token (matching the Python mock tokenizer rule).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    None,
    Word,
    Space,
}

/// Streaming token counter: counts transitions between word/space/punctuation
/// runs without buffering the text, so prompt text need not be allocated.
struct Tok {
    prev: Class,
    count: u64,
}

impl Tok {
    /// Feed one character, incrementing `count` only on a class change (a new
    /// word/space/punctuation run starting).
    fn push(&mut self, c: char) {
        if c.is_whitespace() {
            if self.prev != Class::Space {
                self.count += 1;
                self.prev = Class::Space;
            }
            return;
        }
        if c.is_alphanumeric() || c == '_' {
            if self.prev != Class::Word {
                self.count += 1;
                self.prev = Class::Word;
            }
            return;
        }
        self.count += 1;
        self.prev = Class::None;
    }
}

/// Hand-rolled single-pass JSON scanner (not a full parser): walks the byte
/// stream tracking just enough nesting state (`audio_depth`, `tools_depth`)
/// to pull out the fields [`Scan`] needs, without building a `serde_json::Value`
/// tree for the whole (potentially large, base64-media-laden) request body.
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    capture: bool,
    scan: Scan,
    counting_tokens: bool,
    audio_depth: u32,
    audio_bytes: u64,
    audio_wav: bool,
    tools_depth: u32,
}

/// Entry point: scan a raw JSON request body into a [`Scan`] in one pass.
/// `capture_text` controls whether prompt text is retained (only needed when
/// a real tokenizer/processor must be run on it instead of the fast word-count rule).
pub(crate) fn scan(input: &[u8], capture_text: bool) -> Result<Scan, ScanError> {
    if input.iter().all(u8::is_ascii_whitespace) {
        return Ok(Scan::default());
    }
    let mut parser = Parser {
        s: input,
        i: 0,
        capture: capture_text,
        scan: Scan {
            prompt_text: capture_text.then(String::new),
            ..Scan::default()
        },
        counting_tokens: false,
        audio_depth: 0,
        audio_bytes: 0,
        audio_wav: false,
        tools_depth: 0,
    };
    parser.skip_ws()?;
    parser.parse_value(Key::Other)?;
    parser.skip_ws()?;
    if parser.i != parser.s.len() {
        return Err(ScanError);
    }
    Ok(parser.scan)
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) -> Result<(), ScanError> {
        while let Some(b) = self.s.get(self.i) {
            if b.is_ascii_whitespace() {
                self.i += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn peek(&self) -> Result<u8, ScanError> {
        self.s.get(self.i).copied().ok_or(ScanError)
    }

    fn parse_value(&mut self, key: Key) -> Result<(), ScanError> {
        self.skip_ws()?;
        match self.peek()? {
            b'{' => self.parse_object(key == Key::InputAudio),
            b'[' => self.parse_array(key),
            b'"' => self.parse_string(key),
            b't' | b'f' => self.parse_bool(key),
            b'n' => self.parse_null(key),
            b'-' | b'0'..=b'9' => self.parse_number(key),
            _ => Err(ScanError),
        }
    }

    fn parse_object(&mut self, enter_audio: bool) -> Result<(), ScanError> {
        self.i += 1;
        if enter_audio {
            self.audio_depth += 1;
        }
        loop {
            self.skip_ws()?;
            if self.peek()? == b'}' {
                self.i += 1;
                break;
            }
            let key = self.parse_key()?;
            self.skip_ws()?;
            if self.peek()? != b':' {
                return Err(ScanError);
            }
            self.i += 1;
            self.parse_value(key)?;
            self.skip_ws()?;
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    break;
                }
                _ => return Err(ScanError),
            }
        }
        if enter_audio {
            self.audio_depth -= 1;
            if self.audio_depth == 0 {
                self.flush_audio();
            }
        }
        Ok(())
    }

    fn flush_audio(&mut self) {
        let seconds = if self.audio_wav {
            self.audio_bytes as f64 / 32_000.0
        } else {
            self.audio_bytes as f64 / 8_000.0
        };
        self.scan.audio_parts += 1;
        self.scan.audio_seconds += seconds;
        self.audio_bytes = 0;
        self.audio_wav = false;
    }

    fn parse_array(&mut self, key: Key) -> Result<(), ScanError> {
        if key == Key::Modalities {
            return self.parse_modalities();
        }
        self.i += 1;
        let outer = self.counting_tokens;
        if key == Key::Tokens {
            self.counting_tokens = true;
        }
        let entered_tools = key == Key::Tools;
        if entered_tools {
            self.tools_depth += 1;
        }
        loop {
            self.skip_ws()?;
            if self.peek()? == b']' {
                self.i += 1;
                break;
            }
            self.parse_value(Key::Other)?;
            self.skip_ws()?;
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    break;
                }
                _ => return Err(ScanError),
            }
        }
        self.counting_tokens = outer;
        if entered_tools {
            self.tools_depth -= 1;
        }
        Ok(())
    }

    fn parse_modalities(&mut self) -> Result<(), ScanError> {
        self.i += 1;
        self.scan.modalities_seen = true;
        loop {
            self.skip_ws()?;
            if self.peek()? == b']' {
                self.i += 1;
                return Ok(());
            }
            if self.peek()? == b'"' {
                let value = self.parse_string_value()?;
                match value.as_str() {
                    "audio" => self.scan.modalities_audio = true,
                    "text" => self.scan.modalities_text = true,
                    _ => {}
                }
            } else {
                self.parse_value(Key::Other)?;
            }
            self.skip_ws()?;
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(ScanError),
            }
        }
    }

    fn parse_string_value(&mut self) -> Result<String, ScanError> {
        if self.peek()? != b'"' {
            return Err(ScanError);
        }
        self.i += 1;
        let mut out = String::new();
        while let Some(byte) = self.s.get(self.i).copied() {
            self.i += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(escaped) = self.s.get(self.i).copied() else {
                        return Err(ScanError);
                    };
                    self.i += 1;
                    match escaped {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        _ => return Err(ScanError),
                    }
                }
                byte if byte < 0x80 => out.push(byte as char),
                _ => return Err(ScanError),
            }
        }
        Err(ScanError)
    }

    fn parse_key(&mut self) -> Result<Key, ScanError> {
        if self.peek()? != b'"' {
            return Err(ScanError);
        }
        self.i += 1;
        let start = self.i;
        let mut escaped = false;
        while let Some(b) = self.s.get(self.i) {
            if *b == b'\\' {
                escaped = true;
                self.i += 2;
                continue;
            }
            if *b == b'"' {
                let raw = &self.s[start..self.i];
                self.i += 1;
                if escaped {
                    return Ok(Key::Other);
                }
                return Ok(match raw {
                    b"stream" => Key::Stream,
                    b"max_tokens" => Key::MaxTokens,
                    b"max_completion_tokens" => Key::MaxCompletionTokens,
                    b"max_output_tokens" => Key::MaxOutputTokens,
                    b"include_usage" => Key::IncludeUsage,
                    b"ignore_eos" => Key::IgnoreEos,
                    b"tool_choice" => Key::ToolChoice,
                    b"tools" => Key::Tools,
                    b"name" => Key::Name,
                    b"content" => Key::Content,
                    b"text" => Key::Text,
                    b"prompt" => Key::Prompt,
                    b"input" => Key::Input,
                    b"instructions" => Key::Instructions,
                    b"type" => Key::Type,
                    b"data" => Key::Data,
                    b"format" => Key::Format,
                    b"stop" => Key::Stop,
                    b"tokens" => Key::Tokens,
                    b"input_audio" => Key::InputAudio,
                    b"modalities" => Key::Modalities,
                    _ => Key::Other,
                });
            }
            self.i += 1;
        }
        Err(ScanError)
    }

    fn parse_bool(&mut self, key: Key) -> Result<(), ScanError> {
        let value = if self.s[self.i..].starts_with(b"true") {
            self.i += 4;
            true
        } else if self.s[self.i..].starts_with(b"false") {
            self.i += 5;
            false
        } else {
            return Err(ScanError);
        };
        match key {
            Key::Stream => self.scan.stream = value,
            Key::IncludeUsage if value => self.scan.include_usage = true,
            Key::IgnoreEos => self.scan.ignore_eos = value,
            _ => {}
        }
        Ok(())
    }

    fn parse_null(&mut self, key: Key) -> Result<(), ScanError> {
        if self.s[self.i..].starts_with(b"null") {
            self.i += 4;
            if key == Key::Stop {
                self.scan.stop_is_null = true;
            }
            Ok(())
        } else {
            Err(ScanError)
        }
    }

    fn parse_number(&mut self, key: Key) -> Result<(), ScanError> {
        let start = self.i;
        if self.peek()? == b'-' {
            self.i += 1;
        }
        let mut saw_digit = false;
        while let Some(b) = self.s.get(self.i) {
            if b.is_ascii_digit() {
                saw_digit = true;
                self.i += 1;
            } else if matches!(*b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.i += 1;
            } else {
                break;
            }
        }
        if !saw_digit {
            return Err(ScanError);
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| ScanError)?;
        let value: f64 = text.parse().map_err(|_| ScanError)?;
        let as_u = if value <= 0.0 { 0 } else { value as u64 };
        match key {
            Key::MaxTokens => self.scan.max_tokens = Some(as_u),
            Key::MaxCompletionTokens => self.scan.max_completion_tokens = Some(as_u),
            Key::MaxOutputTokens => self.scan.max_output_tokens = Some(as_u),
            _ => {}
        }
        if self.counting_tokens && value >= 0.0 {
            self.scan.detokenize_len += 1;
        }
        Ok(())
    }

    /// Walk one JSON string literal without allocating a `serde_json::Value`.
    ///
    /// Escapes and UTF-8 are decoded one character at a time so token
    /// counting (prompt text), literal capture (`type`/`name`/`format`), and
    /// base64 accounting for audio all happen in the same pass.
    fn parse_string(&mut self, key: Key) -> Result<(), ScanError> {
        self.i += 1;
        let count_prompt = matches!(
            key,
            Key::Content | Key::Text | Key::Prompt | Key::Input | Key::Instructions
        );
        let mut tok = Tok {
            prev: Class::None,
            count: 0,
        };
        let mut literal = String::new();
        let keep_literal = matches!(key, Key::Type | Key::ToolChoice | Key::Format | Key::Name);
        let count_b64 = key == Key::Data && self.audio_depth > 0;
        let mut b64_chars = 0u64;

        loop {
            let b = self.peek()?;
            self.i += 1;
            if b == b'"' {
                break;
            }
            let ch = if b == b'\\' {
                self.decode_escape()?
            } else if b < 0x80 {
                b as char
            } else {
                self.i -= 1;
                self.decode_utf8()?
            };
            if count_prompt {
                tok.push(ch);
                if self.capture {
                    if let Some(text) = self.scan.prompt_text.as_mut() {
                        text.push(ch);
                    }
                }
            } else if keep_literal {
                literal.push(ch);
            } else if count_b64 {
                match ch {
                    'A'..='Z' | 'a'..='z' | '0'..='9' | '+' | '/' => b64_chars += 1,
                    '=' => {}
                    _ => {}
                }
            }
        }

        if count_prompt {
            self.scan.text_tokens += tok.count;
        }
        if count_b64 {
            self.audio_bytes += decoded_b64_len(b64_chars);
        }
        if key == Key::Type {
            match literal.as_str() {
                "image_url" | "input_image" => self.scan.images += 1,
                "video_url" | "input_video" => self.scan.videos += 1,
                _ => {}
            }
        }
        if key == Key::ToolChoice && literal == "required" {
            self.scan.tool_choice_required = true;
        }
        // `Name`/`Format` are distinct `Key` variants, so this match lets the
        // `Name` arm move `literal` instead of cloning it.
        match key {
            Key::Name
                if self.tools_depth > 0 && self.scan.tool_name.is_none() && !literal.is_empty() =>
            {
                self.scan.tool_name = Some(literal);
            }
            Key::Format if self.audio_depth > 0 => {
                let lower = literal.to_ascii_lowercase();
                if lower.contains("wav") || lower.contains("pcm") {
                    self.audio_wav = true;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn decode_escape(&mut self) -> Result<char, ScanError> {
        let b = self.peek()?;
        self.i += 1;
        Ok(match b {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => self.decode_unicode()?,
            _ => return Err(ScanError),
        })
    }

    fn read_hex4(&mut self) -> Result<u32, ScanError> {
        if self.i + 4 > self.s.len() {
            return Err(ScanError);
        }
        let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| ScanError)?;
        self.i += 4;
        u32::from_str_radix(hex, 16).map_err(|_| ScanError)
    }

    fn decode_unicode(&mut self) -> Result<char, ScanError> {
        let first = self.read_hex4()?;
        if (0xD800..=0xDBFF).contains(&first) {
            // A high surrogate must be immediately followed by a `\u` low
            // surrogate; combine the pair into one supplementary code point.
            if self.s.get(self.i) != Some(&b'\\') || self.s.get(self.i + 1) != Some(&b'u') {
                return Err(ScanError);
            }
            self.i += 2;
            let second = self.read_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(ScanError);
            }
            let code = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
            char::from_u32(code).ok_or(ScanError)
        } else if (0xDC00..=0xDFFF).contains(&first) {
            Err(ScanError)
        } else {
            char::from_u32(first).ok_or(ScanError)
        }
    }

    fn decode_utf8(&mut self) -> Result<char, ScanError> {
        let rest = &self.s[self.i..];
        let width = utf8_width(rest.first().copied().ok_or(ScanError)?)?;
        if rest.len() < width {
            return Err(ScanError);
        }
        let text = std::str::from_utf8(&rest[..width]).map_err(|_| ScanError)?;
        let ch = text.chars().next().ok_or(ScanError)?;
        self.i += width;
        Ok(ch)
    }
}

/// Byte length of a UTF-8 codepoint given its leading byte.
fn utf8_width(first: u8) -> Result<usize, ScanError> {
    if first & 0b1110_0000 == 0b1100_0000 {
        Ok(2)
    } else if first & 0b1111_0000 == 0b1110_0000 {
        Ok(3)
    } else if first & 0b1111_1000 == 0b1111_0000 {
        Ok(4)
    } else {
        Err(ScanError)
    }
}

/// Decoded byte length of a base64 string of `chars` characters (used to size
/// audio data embedded as a base64 string, without actually decoding it).
fn decoded_b64_len(chars: u64) -> u64 {
    let mut out = (chars / 4) * 3;
    match chars % 4 {
        2 => out += 1,
        3 => out += 2,
        _ => {}
    }
    out
}

/// Prompt token total charged to usage, including multimodal heuristics.
pub(crate) struct UsageStats {
    pub prompt_tokens: u64,
    pub text_tokens: u64,
    pub image_tokens: Option<u64>,
    pub video_tokens: Option<u64>,
    pub audio_tokens: Option<u64>,
    pub audio_seconds: Option<f64>,
}

pub(crate) fn usage_stats(scan: &Scan, text_tokens: u64, config: &MockServerConfig) -> UsageStats {
    let image_tokens = (scan.images > 0).then_some(scan.images.saturating_mul(config.image_tokens));
    let video_tokens = (scan.videos > 0).then_some(scan.videos.saturating_mul(config.video_tokens));
    let audio_tokens = (scan.audio_parts > 0).then_some(
        (scan.audio_seconds * config.audio_tokens_per_second)
            .ceil()
            .max(0.0) as u64,
    );
    let prompt_tokens = text_tokens
        + image_tokens.unwrap_or(0)
        + video_tokens.unwrap_or(0)
        + audio_tokens.unwrap_or(0);
    UsageStats {
        prompt_tokens,
        text_tokens,
        image_tokens,
        video_tokens,
        audio_tokens,
        audio_seconds: (scan.audio_parts > 0).then_some(scan.audio_seconds),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts words, spaces, and punctuation the way the Python mock tokenizer does.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn counts_mock_tokenizer_tokens() {
        let counted = scan(
            br#"{"messages":[{"role":"user","content":"hi there"}]}"#,
            false,
        )
        .unwrap();
        assert_eq!(counted.text_tokens, 3);
        assert!(counted.prompt_text.is_none());
        let punct = scan(br#"{"prompt":"a,b"}"#, false).unwrap();
        assert_eq!(punct.text_tokens, 3);
    }

    /// Reads stream and max_tokens without building a JSON value.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn reads_stream_and_max_tokens() {
        let scan = scan(
            br#"{"stream":true,"max_tokens":4,"max_completion_tokens":2,"stream_options":{"include_usage":true}}"#,
            false,
        )
        .unwrap();
        assert!(scan.stream);
        assert_eq!(scan.max_tokens, Some(4));
        assert_eq!(scan.chat_cap(), Some(2));
        assert!(scan.include_usage);
    }

    /// Reads the fixed-output signal (ignore_eos) used by synthetic profiles.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn reads_ignore_eos() {
        let fixed = scan(br#"{"ignore_eos":true}"#, false).unwrap();
        assert!(fixed.fixed_output());
        let capped = scan(br#"{"ignore_eos":false}"#, false).unwrap();
        assert!(!capped.fixed_output());
    }

    /// Escaped surrogate pairs decode to one supplementary code point.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn decodes_escaped_surrogate_pairs() {
        // Build the escape without putting a `\u` sequence in this source file.
        let slash = char::from(0x5c);
        let body = format!("{{\"prompt\":\"{slash}ud83d{slash}ude00\"}}");
        let parsed = scan(body.as_bytes(), true).unwrap();
        assert_eq!(parsed.prompt_text.as_deref(), Some("😀"));
        let lone = format!("{{\"prompt\":\"{slash}ud83d\"}}");
        assert!(scan(lone.as_bytes(), true).is_err());
    }

    /// Charges one image and leaves the prompt string unallocated.
    ///
    /// ## WRITTEN BY AI ##
    #[test]
    fn charges_one_image_without_storing_prompt() {
        let body = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"http://x"}}]}]}"#;
        let scan = scan(body, false).unwrap();
        assert!(scan.prompt_text.is_none());
        assert_eq!(scan.text_tokens, 1);
        assert_eq!(scan.images, 1);
        let config = MockServerConfig::default();
        let usage = usage_stats(&scan, scan.text_tokens, &config);
        assert_eq!(usage.prompt_tokens, 1 + 576);
        assert_eq!(usage.image_tokens, Some(576));
    }
}
