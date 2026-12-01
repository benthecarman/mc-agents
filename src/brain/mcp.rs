//! External MCP server integration built on `oi_kit_agent::mcp`.
//!
//! `McpHub` owns one shared `ExtensionManager<ExtensionConfig>` for the whole
//! process so MCP servers (stdio or Streamable HTTP) are started once and
//! reused across turns via `oi-kit` leases. Any `StateMachine` (Zeus, a worker
//! bot, or the Haunted Diary) gets MCP tools simply by dropping an
//! `ExtensionOperation` backed by `McpExtensionSource` into its step list.

use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use anyhow::{bail, Result};
use async_trait::async_trait;
use oi_kit_agent::{
    action_required_manager::ActionRequiredManager,
    extension::{Envs, ExtensionConfig},
    machine::MachineSession,
    mcp::{
        CallRequest, ClientContext, ExtensionHost, ExtensionLease, ExtensionManager,
        ExtensionOperation, ExtensionSet, ExtensionSource,
    },
};
use rmcp::model::CallToolRequestParams;
use tokio_util::sync::CancellationToken;

use crate::{
    config::{McpServerConfig, Role},
    log::{self, Kind},
};

/// Resolves sibling binaries (like `oracle-mcp`) and environment secrets for
/// `oi_kit_agent::mcp::ExtensionManager`.
struct McAgentsExtensionHost;

#[async_trait]
impl ExtensionHost<ExtensionConfig> for McAgentsExtensionHost {
    fn get_secret(&self, key: &str) -> Result<String> {
        std::env::var(key).map_err(|_| anyhow::anyhow!("MCP secret env var '{key}' is not set"))
    }

    fn resolve_command(&self, cmd: &str) -> PathBuf {
        // If the command is a bare name that exists next to our own binary
        // (e.g. `oracle-mcp` built in `target/release/` or `target/debug/`),
        // prefer that so `cargo run` works without tweaking PATH.
        if !cmd.contains(std::path::MAIN_SEPARATOR) {
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    let sibling = dir.join(cmd);
                    if sibling.is_file() {
                        return sibling;
                    }
                }
            }
        }
        PathBuf::from(cmd)
    }
}

/// Converts a `config.toml` `[[mcp]]` entry into an `oi-kit` `ExtensionConfig`.
pub fn to_extension_config(cfg: &McpServerConfig) -> Result<ExtensionConfig> {
    if let Some(cmd) = cfg.cmd.as_deref().filter(|s| !s.trim().is_empty()) {
        return Ok(ExtensionConfig::Stdio {
            name: cfg.name.clone(),
            description: cfg.description.clone(),
            cmd: cmd.to_string(),
            args: cfg.args.clone(),
            envs: Envs::new(cfg.env.clone()),
            env_keys: cfg.env_keys.clone(),
            timeout: Some(cfg.timeout_secs),
            cwd: None,
            bundled: None,
            available_tools: Vec::new(),
        });
    }
    if let Some(uri) = cfg.uri.as_deref().filter(|s| !s.trim().is_empty()) {
        return Ok(ExtensionConfig::StreamableHttp {
            name: cfg.name.clone(),
            description: cfg.description.clone(),
            uri: uri.to_string(),
            envs: Envs::new(cfg.env.clone()),
            env_keys: cfg.env_keys.clone(),
            headers: cfg.headers.clone(),
            timeout: Some(cfg.timeout_secs),
            socket: None,
            client_id: None,
            client_secret_key: None,
            scopes: Vec::new(),
            bundled: None,
            available_tools: Vec::new(),
        });
    }
    bail!("MCP server '{}' must set either `cmd` (stdio) or `uri` (streamable HTTP)", cfg.name)
}

/// Process-wide MCP runtime wrapping `oi_kit_agent::mcp::ExtensionManager`.
#[derive(Clone)]
pub struct McpHub {
    manager: Arc<ExtensionManager<ExtensionConfig>>,
    configs: Arc<Vec<McpServerConfig>>,
}

static GLOBAL_HUB: OnceLock<Arc<McpHub>> = OnceLock::new();

/// Initializes the process-wide `McpHub` once at startup.
pub fn init(configs: Vec<McpServerConfig>) -> Arc<McpHub> {
    GLOBAL_HUB.get_or_init(|| McpHub::new(configs)).clone()
}

/// Returns the `ExtensionSource` for an agent from the global `McpHub`, if any
/// configured MCP servers target it.
pub fn source_for(
    scope_id: &str,
    agent_name: &str,
    role: Role,
    is_diary: bool,
) -> Option<Arc<McpExtensionSource>> {
    GLOBAL_HUB
        .get()?
        .source_for_target(scope_id, agent_name, role, is_diary)
}

/// Calls a tool directly on the shared `oi-kit` `ExtensionManager` (used by
/// live-updating MCP ticker signs like `?btc` and `?weather <city>`).
pub async fn call_tool(tool_name: &str, args: serde_json::Value) -> Result<String> {
    let hub = GLOBAL_HUB
        .get()
        .ok_or_else(|| anyhow::anyhow!("MCP hub is not initialized"))?;
    let mut all = Vec::new();
    for cfg in hub.configs.iter().filter(|c| c.enabled) {
        if let Ok(ext) = to_extension_config(cfg) {
            all.push(ext);
        }
    }
    let set = ExtensionSet::new("shared-mcp", None, all)
        .map_err(|e| anyhow::anyhow!("building MCP extension set: {e}"))?;
    let lease = hub.manager.resolve(&set).await;
    let params = match args {
        serde_json::Value::Object(map) => {
            CallToolRequestParams::new(tool_name.to_string()).with_arguments(map)
        }
        _ => CallToolRequestParams::new(tool_name.to_string()),
    };
    let call = lease
        .call(params, CallRequest::default(), CancellationToken::new())
        .await
        .map_err(|e| anyhow::anyhow!("MCP tool '{tool_name}' failed: {}", e.message))?;
    let result = call
        .result
        .await
        .map_err(|e| anyhow::anyhow!("MCP tool '{tool_name}' error: {}", e.message))?;
    let text = result
        .content
        .iter()
        .filter_map(|c| c.as_text().map(|t| t.text.clone()))
        .collect::<Vec<_>>()
        .join("\n");
    if result.is_error == Some(true) {
        bail!("{text}");
    }
    Ok(text)
}

impl McpHub {
    pub fn new(configs: Vec<McpServerConfig>) -> Arc<Self> {
        let host: Arc<dyn ExtensionHost<ExtensionConfig>> = Arc::new(McAgentsExtensionHost);
        let action_required = Arc::new(ActionRequiredManager::new());
        let client = ClientContext::new("mc-agents", env!("CARGO_PKG_VERSION"));
        let manager = Arc::new(ExtensionManager::new(host, action_required, client));
        Arc::new(Self {
            manager,
            configs: Arc::new(configs),
        })
    }

    /// Returns an `ExtensionSource` for an agent if any configured MCP servers
    /// target it, or `None` when none apply.
    pub fn source_for_target(
        &self,
        scope_id: &str,
        agent_name: &str,
        role: Role,
        is_diary: bool,
    ) -> Option<Arc<McpExtensionSource>> {
        let mut extensions = Vec::new();
        for cfg in self.configs.iter() {
            if !cfg.applies_to(agent_name, role, is_diary) {
                continue;
            }
            match to_extension_config(cfg) {
                Ok(ext) => extensions.push(ext),
                Err(e) => log::log("mcp", Kind::Fail, format!("skipping '{}': {e:#}", cfg.name)),
            }
        }
        if extensions.is_empty() {
            return None;
        }
        Some(Arc::new(McpExtensionSource {
            manager: self.manager.clone(),
            scope_id: scope_id.to_string(),
            extensions,
        }))
    }

    /// Pre-warms and logs every enabled MCP server at startup so connection
    /// problems show up immediately rather than mid-demo.
    pub async fn warmup(&self) {
        let mut all = Vec::new();
        for cfg in self.configs.iter().filter(|c| c.enabled) {
            match to_extension_config(cfg) {
                Ok(ext) => all.push(ext),
                Err(e) => log::log("mcp", Kind::Fail, format!("bad MCP config '{}': {e:#}", cfg.name)),
            }
        }
        if all.is_empty() {
            return;
        }
        let Ok(set) = ExtensionSet::new("shared-mcp", None, all) else {
            return;
        };
        let lease = self.manager.resolve(&set).await;
        let tools = lease.tools().await;
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        if names.is_empty() {
            log::log("mcp", Kind::Fail, "MCP servers configured, but no tools loaded (check `cargo build --bin oracle-mcp` or server logs)");
        } else {
            log::log(
                "mcp",
                Kind::Info,
                format!("MCP ready ({} tools): {}", names.len(), names.join(", ")),
            );
        }
    }
}

/// Adapts our `McpHub` selection to `oi-kit`'s `ExtensionSource` trait so
/// `ExtensionOperation` can advertise and dispatch MCP tools in any session.
pub struct McpExtensionSource {
    manager: Arc<ExtensionManager<ExtensionConfig>>,
    scope_id: String,
    extensions: Vec<ExtensionConfig>,
}

impl McpExtensionSource {
    /// Builds an `oi-kit` `ExtensionOperation` step for any `StateMachine`.
    pub fn operation<S: MachineSession + Sync + 'static>(
        self: &Arc<Self>,
    ) -> ExtensionOperation<S, ExtensionConfig> {
        ExtensionOperation::new(self.clone())
    }

    pub fn extension_names(&self) -> Vec<String> {
        self.extensions.iter().map(ExtensionConfig::name).collect()
    }
}

#[async_trait]
impl<S: MachineSession + Sync + 'static> ExtensionSource<S, ExtensionConfig> for McpExtensionSource {
    async fn advertise(&self, _session: &S) -> Result<ExtensionLease<ExtensionConfig>> {
        // Share one scope ("shared-mcp") when using the same extension configs
        // so stdio child processes stay warm and aren't respawned per bot.
        let set = ExtensionSet::new("shared-mcp", None, self.extensions.clone())
            .map_err(|e| anyhow::anyhow!("building MCP extension set for {}: {e}", self.scope_id))?;
        Ok(self.manager.resolve(&set).await)
    }
}
