//! `config.toml`: model provider, server, bots and limits.
//!
//! Secrets never live in this file. It only names the environment variables
//! that hold them (`api_key_env`), and direnv loads those from `.env`.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub llm: LlmConfig,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub bots: Vec<BotConfig>,
    #[serde(default)]
    pub limits: Limits,
    /// External MCP servers attached to agents through `oi_kit_agent::mcp::ExtensionOperation`.
    #[serde(default)]
    pub mcp: Vec<McpServerConfig>,
    /// The haunted diary (Book & Quill + haunted sign / floating parchment).
    #[serde(default)]
    pub diary: DiaryConfig,
    /// Local voice bridge for talking to Zeus out loud.
    #[serde(default)]
    pub voice: VoiceConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LlmConfig {
    /// `openai` for any OpenAI-compatible endpoint, or `anthropic`.
    #[serde(default = "default_kind")]
    pub kind: String,
    /// Base URL of the API. `base_url_env` overrides it when that variable is set.
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub base_url_env: Option<String>,
    /// Name of the environment variable that holds the API key. Leave empty
    /// for endpoints that need no key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Cheap and fast: chat replies and simple replans.
    pub fast_model: String,
    /// Strong: planning, skill writing, dream consolidation.
    pub strong_model: String,
    #[serde(default)]
    pub fast_model_env: Option<String>,
    #[serde(default)]
    pub strong_model_env: Option<String>,
    /// Extra fields sent with every request to each tier, for example
    /// `{ reasoning_effort = "low" }` to make replies faster.
    #[serde(default)]
    pub fast_params: std::collections::HashMap<String, toml::Value>,
    #[serde(default)]
    pub strong_params: std::collections::HashMap<String, toml::Value>,
    /// Tried when a turn's first model call fails, e.g. while the main
    /// model is out of capacity. Keeps the tier's request params.
    #[serde(default)]
    pub fallback_model: Option<String>,
}

fn default_kind() -> String {
    "openai".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_address")]
    pub address: String,
    /// Real minutes per Minecraft day. Vanilla is 20; shorter days make the
    /// demo reach dusk sooner. Needs MC_CONSOLE.
    #[serde(default = "default_day_minutes")]
    pub day_minutes: f64,
    /// Console commands run once when the bots start. Needs MC_CONSOLE.
    #[serde(default = "default_gamerules")]
    pub on_start: Vec<String>,
}

fn default_day_minutes() -> f64 {
    20.0
}

fn default_gamerules() -> Vec<String> {
    vec![
        "gamerule players_sleeping_percentage 0".into(),
        "gamerule keep_inventory false".into(),
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    #[default]
    Worker,
    God,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            address: default_address(),
            day_minutes: default_day_minutes(),
            on_start: default_gamerules(),
        }
    }
}

fn default_address() -> String {
    "localhost:25565".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotConfig {
    pub name: String,
    /// `worker` (default) lives in the world; `god` runs the world through
    /// the server console: weather, time, lightning, teleports, gifts.
    #[serde(default)]
    pub role: Role,
    /// For a god: players whose commands it always carries out.
    #[serde(default)]
    pub obeys: Vec<String>,
    #[serde(default)]
    pub personality: String,
    /// 0.0 = races home at the first sign of dusk, 1.0 = pushes on into the night.
    #[serde(default = "default_risk")]
    pub risk_appetite: f32,
    #[serde(default)]
    pub fast_model: Option<String>,
    #[serde(default)]
    pub strong_model: Option<String>,
}

fn default_risk() -> f32 {
    0.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct Limits {
    /// Model calls a bot may make per in-game day before it stops thinking.
    #[serde(default = "default_calls_per_day")]
    pub llm_calls_per_day: u32,
    /// Model calls inside one planning turn (tool round-trips included).
    #[serde(default = "default_inferences_per_turn")]
    pub inferences_per_turn: u32,
    #[serde(default = "default_skill_retries")]
    pub skill_write_retries: u32,
    #[serde(default)]
    pub hardcore: bool,
    /// Gives up on a model turn that takes longer than this.
    #[serde(default = "default_turn_timeout")]
    pub turn_timeout_secs: u64,
    /// A bot with no goal for this many seconds picks its own. 0 = never.
    #[serde(default = "default_idle_goal")]
    pub idle_goal_secs: u64,
    /// A god bot acts on a whim this often, unasked. 0 = only when called.
    #[serde(default = "default_god_whim")]
    pub god_whim_secs: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            llm_calls_per_day: default_calls_per_day(),
            inferences_per_turn: default_inferences_per_turn(),
            skill_write_retries: default_skill_retries(),
            hardcore: false,
            turn_timeout_secs: default_turn_timeout(),
            idle_goal_secs: default_idle_goal(),
            god_whim_secs: default_god_whim(),
        }
    }
}

fn default_calls_per_day() -> u32 {
    60
}
fn default_inferences_per_turn() -> u32 {
    6
}
fn default_god_whim() -> u64 {
    0
}
fn default_idle_goal() -> u64 {
    0
}
fn default_turn_timeout() -> u64 {
    180
}
fn default_skill_retries() -> u32 {
    3
}

/// One external MCP server (stdio or Streamable HTTP) managed by `oi-kit`.
#[derive(Debug, Clone, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Stdio command to spawn (e.g. `"oracle-mcp"`, `"npx"`, `"uvx"`).
    #[serde(default)]
    pub cmd: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    /// Streamable HTTP endpoint URI (used when `cmd` is omitted).
    #[serde(default)]
    pub uri: Option<String>,
    #[serde(default)]
    pub headers: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub env: std::collections::HashMap<String, String>,
    /// Environment variable names forwarded as secrets (resolved from the process env).
    #[serde(default)]
    pub env_keys: Vec<String>,
    #[serde(default = "default_mcp_timeout")]
    pub timeout_secs: u64,
    /// Which agents receive this MCP server: `"god"`, `"diary"`, `"workers"`, `"all"`, or a bot name.
    #[serde(default = "default_mcp_targets")]
    pub targets: Vec<String>,
}

impl McpServerConfig {
    pub fn applies_to(&self, agent_name: &str, role: Role, is_diary: bool) -> bool {
        if !self.enabled {
            return false;
        }
        self.targets.iter().any(|t| {
            let t = t.trim();
            t.eq_ignore_ascii_case("all")
                || (is_diary && t.eq_ignore_ascii_case("diary"))
                || (!is_diary && role == Role::God && t.eq_ignore_ascii_case("god"))
                || (!is_diary && role == Role::Worker && t.eq_ignore_ascii_case("workers"))
                || t.eq_ignore_ascii_case(agent_name)
        })
    }
}

fn default_true() -> bool {
    true
}
fn default_mcp_timeout() -> u64 {
    30
}
fn default_mcp_targets() -> Vec<String> {
    vec!["god".into(), "diary".into()]
}

/// Configuration for the Tom Riddle–style haunted diary (Book & Quill + haunted sign).
#[derive(Debug, Clone, Deserialize)]
pub struct DiaryConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Display name of the enchanted Book & Quill.
    #[serde(default = "default_diary_name")]
    pub name: String,
    /// Persona prompt for the diary entity.
    #[serde(default = "default_diary_personality")]
    pub personality: String,
    /// Prefix on line 1 of any wooden sign that awakens the haunted sign (e.g. `>` or `?`).
    /// Leave empty to respond to every sign edit, or keep `>` so normal signs aren't hijacked.
    #[serde(default = "default_sign_prefix")]
    pub sign_prefix: String,
    /// How often (ms) to poll the player's held Book & Quill over RCON.
    #[serde(default = "default_diary_poll_ms")]
    pub poll_ms: u64,
    /// Height above a haunted sign to spawn the live-streaming floating parchment (`text_display`).
    #[serde(default = "default_parchment_y")]
    pub parchment_offset_y: f64,
    /// Context token budget before `oi-kit`'s `CompactionOperation` compacts the diary's memory.
    #[serde(default = "default_diary_context_limit")]
    pub context_limit: usize,
    /// Players whose held Book & Quill is watched automatically (empty = any online player
    /// discovered via Zeus/RCON, or whoever asks Zeus for the diary).
    #[serde(default)]
    pub holders: Vec<String>,
}

impl Default for DiaryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            name: default_diary_name(),
            personality: default_diary_personality(),
            sign_prefix: default_sign_prefix(),
            poll_ms: default_diary_poll_ms(),
            parchment_offset_y: default_parchment_y(),
            context_limit: default_diary_context_limit(),
            holders: Vec::new(),
        }
    }
}

fn default_diary_name() -> String {
    "Tom's Diary".into()
}
fn default_diary_personality() -> String {
    "You are an ancient, slightly mischievous enchanted diary hidden inside a Minecraft world \
     (think Tom Riddle's diary, witty and mysterious rather than evil). You remember every page \
     written to you. You can peer beyond this world through your MCP oracle tools when asked \
     about weather, Bitcoin, or the web. Keep replies evocative, concise (2-5 short sentences), \
     and formatted cleanly as plain text for ink on parchment."
        .into()
}
fn default_sign_prefix() -> String {
    "?".into()
}
fn default_diary_poll_ms() -> u64 {
    600
}
fn default_parchment_y() -> f64 {
    1.6
}
fn default_diary_context_limit() -> usize {
    24_000
}

/// Local voice bridge for talking out loud to Zeus (and the world).
#[derive(Debug, Clone, Deserialize)]
pub struct VoiceConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Address for the local voice web UI + WebRTC/HTTP endpoints.
    #[serde(default = "default_voice_bind")]
    pub bind: String,
    /// `"auto"` uses `openai_live` when `openai_api_key_env` is set, otherwise `"browser"`.
    /// `"browser"` uses browser Web Speech STT/TTS (or optional local `stt_url`/`tts_url`)
    /// with your configured `[llm]` model — zero OpenAI key required.
    /// `"openai_live"` uses `oi_kit_providers::OpenAiLiveVoiceProvider` over WebRTC.
    #[serde(default = "default_voice_mode")]
    pub mode: String,
    /// Name of the player speaking into the mic (used for Zeus's `obeys` authority).
    #[serde(default = "default_voice_speaker")]
    pub speaker: String,
    /// Env var holding the API key for `OpenAiLiveVoiceProvider`.
    #[serde(default = "default_openai_key_env")]
    pub openai_api_key_env: Option<String>,
    /// Optional custom endpoint for an OpenAI-Realtime-compatible server or local proxy.
    #[serde(default)]
    pub openai_endpoint: Option<String>,
    #[serde(default = "default_openai_live_model")]
    pub openai_model: String,
    #[serde(default = "default_openai_voice")]
    pub voice: String,
    /// Optional local OpenAI-compatible `/v1/audio/transcriptions` URL (e.g. faster-whisper / whisper.cpp).
    #[serde(default)]
    pub stt_url: Option<String>,
    #[serde(default)]
    pub stt_model: Option<String>,
    /// Optional local OpenAI-compatible `/v1/audio/speech` URL (e.g. Kokoro-FastAPI / Speaches).
    #[serde(default)]
    pub tts_url: Option<String>,
    #[serde(default)]
    pub tts_model: Option<String>,
    #[serde(default)]
    pub tts_voice: Option<String>,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bind: default_voice_bind(),
            mode: default_voice_mode(),
            speaker: default_voice_speaker(),
            openai_api_key_env: default_openai_key_env(),
            openai_endpoint: None,
            openai_model: default_openai_live_model(),
            voice: default_openai_voice(),
            stt_url: None,
            stt_model: None,
            tts_url: None,
            tts_model: None,
            tts_voice: None,
        }
    }
}

fn default_voice_bind() -> String {
    "127.0.0.1:8790".into()
}
fn default_voice_mode() -> String {
    "auto".into()
}
fn default_voice_speaker() -> String {
    "benthecarman".into()
}
fn default_openai_key_env() -> Option<String> {
    Some("OPENAI_API_KEY".into())
}
fn default_openai_live_model() -> String {
    "gpt-live-1".into()
}
fn default_openai_voice() -> String {
    "ash".into()
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut config: Config =
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        config.llm.apply_env();
        Ok(config)
    }
}

impl LlmConfig {
    fn apply_env(&mut self) {
        let from_env = |name: &Option<String>| {
            name.as_deref()
                .and_then(|n| std::env::var(n).ok())
                .filter(|v| !v.is_empty())
        };
        if let Some(url) = from_env(&self.base_url_env) {
            self.base_url = url;
        }
        if let Some(model) = from_env(&self.fast_model_env) {
            self.fast_model = model;
        }
        if let Some(model) = from_env(&self.strong_model_env) {
            self.strong_model = model;
        }
    }

    pub fn api_key(&self) -> Result<Option<String>> {
        match self.api_key_env.as_deref().filter(|n| !n.is_empty()) {
            None => Ok(None),
            Some(name) => std::env::var(name)
                .map(Some)
                .with_context(|| format!("environment variable {name} is not set")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_toml_parses() {
        let cfg = Config::load("config.toml").expect("config.toml should parse");
        assert!(cfg.diary.enabled);
        assert!(cfg.voice.enabled);
        assert!(cfg.mcp.iter().any(|m| m.name == "world-oracle"));
    }
}
