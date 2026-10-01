//! WebDataset-style tar shards. Samples are files, not a table, so this
//! loader never consults columnar field binding.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use guidellm_config::FileDataArgs;
use serde_json::Value;

use crate::files::check_split;
use crate::DataError;

pub(crate) fn read_tar_prompts(file: &FileDataArgs) -> Result<Vec<String>, DataError> {
    let path = Path::new(&file.path);
    if !path.is_file()
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("tar"))
    {
        return Err(DataError::Message(format!(
            "unsupported data for tar_file, expected a local .tar file, got {}",
            path.display()
        )));
    }
    check_split(&file.load_kwargs)?;
    let opened = std::fs::File::open(path)
        .map_err(|e| DataError::Message(format!("read {}: {e}", path.display())))?;
    let mut archive = tar::Archive::new(opened);
    let mut samples: BTreeMap<String, SampleParts> = BTreeMap::new();
    for entry in archive
        .entries()
        .map_err(|e| DataError::Message(format!("tar {}: {e}", path.display())))?
    {
        let mut entry =
            entry.map_err(|e| DataError::Message(format!("tar {}: {e}", path.display())))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let name = entry
            .path()
            .map_err(|e| DataError::Message(format!("tar {}: {e}", path.display())))?
            .to_string_lossy()
            .into_owned();
        let Some((key, ext)) = sample_key(&name) else {
            continue;
        };
        let mut bytes = Vec::new();
        entry
            .read_to_end(&mut bytes)
            .map_err(|e| DataError::Message(format!("tar {}: {e}", path.display())))?;
        let parts = samples.entry(key).or_default();
        match ext.as_str() {
            "txt" | "text" => parts.text = Some(String::from_utf8_lossy(&bytes).into_owned()),
            "json" => parts.json = Some(bytes),
            _ => {}
        }
    }
    if samples.is_empty() {
        return Err(DataError::Message(format!(
            "tar {}: no text samples",
            path.display()
        )));
    }
    let mut prompts = Vec::new();
    for (key, parts) in samples {
        match parts.prompt() {
            Some(prompt) => prompts.push(prompt),
            None => {
                return Err(DataError::Message(format!(
                    "tar {}: sample '{key}' has no .txt member or JSON prompt/text field",
                    path.display()
                )));
            }
        }
    }
    Ok(prompts)
}

#[derive(Default)]
struct SampleParts {
    text: Option<String>,
    json: Option<Vec<u8>>,
}

impl SampleParts {
    fn prompt(self) -> Option<String> {
        if let Some(text) = self.text {
            if !text.is_empty() {
                return Some(text);
            }
        }
        let bytes = self.json?;
        let value: Value = serde_json::from_slice(&bytes).ok()?;
        let object = value.as_object()?;
        object
            .get("prompt")
            .or_else(|| object.get("text"))
            .and_then(Value::as_str)
            .map(str::to_string)
    }
}

fn sample_key(name: &str) -> Option<(String, String)> {
    let name = name.trim_start_matches("./");
    if name.is_empty() || name.ends_with('/') || name.contains("..") {
        return None;
    }
    let path = Path::new(name);
    let file = path.file_name()?.to_str()?;
    let (stem, ext) = file.rsplit_once('.')?;
    if stem.is_empty() || ext.is_empty() {
        return None;
    }
    let parent = path.parent().unwrap_or(Path::new(""));
    let key = parent.join(stem).to_string_lossy().into_owned();
    Some((key, ext.to_ascii_lowercase()))
}
