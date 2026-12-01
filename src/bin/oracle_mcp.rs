//! `oracle-mcp`: a zero-auth stdio MCP server bundled with `mc-agents`.
//!
//! Speaks standard Model Context Protocol over stdin/stdout via `rmcp`, so
//! `oi_kit_agent::mcp::ExtensionOperation` can spawn and call it with zero API
//! keys or external package downloads during a live demo.
//!
//! Tools:
//! - `get_weather`: live weather for any city (Open-Meteo, no key) + suggested Minecraft weather
//! - `get_bitcoin_stats`: live Bitcoin block height, mempool fees & USD price (mempool.space, no key)
//! - `fetch_webpage`: fetch a public HTTP(S) URL and return readable plain text

use std::sync::Arc;

use anyhow::Result;
use rmcp::{
    handler::server::ServerHandler,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
        ErrorData as McpError, Implementation, ListToolsResult, PaginatedRequestParams,
        ServerCapabilities, ServerConfig, Tool,
    },
    service::{RequestContext, RoleServer, ServiceExt},
    transport::io::stdio,
};
use serde_json::{json, Value};

#[derive(Clone)]
struct OracleServer {
    http: reqwest::Client,
}

impl OracleServer {
    fn new() -> Self {
        let http = reqwest::Client::builder()
            .user_agent("mc-agents-oracle-mcp/0.1")
            .timeout(std::time::Duration::from_secs(12))
            .build()
            .expect("http client");
        Self { http }
    }

    fn tools_list() -> Vec<Tool> {
        let schema = |val: Value| -> Arc<rmcp::model::JsonObject> {
            match val {
                Value::Object(map) => Arc::new(map),
                _ => unreachable!(),
            }
        };
        vec![
            Tool::new(
                "get_weather",
                "Fetch live real-world weather for any city or location (temperature, conditions, wind, and matching Minecraft weather: clear/rain/thunder). No API key required.",
                schema(json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or place name, e.g. 'Austin, TX', 'San Francisco', 'Tokyo'"
                        }
                    },
                    "required": ["location"]
                })),
            ),
            Tool::new(
                "get_bitcoin_stats",
                "Fetch live Bitcoin network stats from mempool.space: current block height, recommended mempool fee rates (sat/vB), and current BTC/USD price.",
                schema(json!({
                    "type": "object",
                    "properties": {}
                })),
            ),
            Tool::new(
                "fetch_webpage",
                "Fetch a public http:// or https:// webpage and return a concise plain-text extract (up to ~3500 chars).",
                schema(json!({
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Public HTTP or HTTPS URL to fetch"
                        }
                    },
                    "required": ["url"]
                })),
            ),
        ]
    }

    async fn get_weather(&self, location: &str) -> std::result::Result<String, String> {
        let location = location.trim();
        if location.is_empty() {
            return Err("location must not be empty".into());
        }
        let geo: Value = self
            .http
            .get("https://geocoding-api.open-meteo.com/v1/search")
            .query(&[("name", location), ("count", "1"), ("format", "json")])
            .send()
            .await
            .map_err(|e| format!("geocoding request failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("geocoding HTTP error: {e}"))?
            .json()
            .await
            .map_err(|e| format!("bad geocoding JSON: {e}"))?;

        let place = geo["results"]
            .as_array()
            .and_then(|arr| arr.first())
            .ok_or_else(|| format!("could not find location '{location}'"))?;
        let lat = place["latitude"].as_f64().ok_or("missing latitude")?;
        let lon = place["longitude"].as_f64().ok_or("missing longitude")?;
        let name = place["name"].as_str().unwrap_or(location);
        let admin = place["admin1"].as_str().unwrap_or("");
        let country = place["country"].as_str().unwrap_or("");

        let weather: Value = self
            .http
            .get("https://api.open-meteo.com/v1/forecast")
            .query(&[
                ("latitude", lat.to_string()),
                ("longitude", lon.to_string()),
                (
                    "current",
                    "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,is_day".into(),
                ),
                ("temperature_unit", "fahrenheit".into()),
                ("wind_speed_unit", "mph".into()),
            ])
            .send()
            .await
            .map_err(|e| format!("weather request failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("weather HTTP error: {e}"))?
            .json()
            .await
            .map_err(|e| format!("bad weather JSON: {e}"))?;

        let cur = &weather["current"];
        let temp_f = cur["temperature_2m"].as_f64().unwrap_or(0.0);
        let temp_c = (temp_f - 32.0) * 5.0 / 9.0;
        let feels_f = cur["apparent_temperature"].as_f64().unwrap_or(temp_f);
        let wind_mph = cur["wind_speed_10m"].as_f64().unwrap_or(0.0);
        let code = cur["weather_code"].as_i64().unwrap_or(0);
        let is_day = cur["is_day"].as_i64().unwrap_or(1) == 1;
        let (desc, mc_weather) = wmo_description(code);

        let full_name = [name, admin, country]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ");

        Ok(json!({
            "location": full_name,
            "temperature_f": (temp_f * 10.0).round() / 10.0,
            "temperature_c": (temp_c * 10.0).round() / 10.0,
            "feels_like_f": (feels_f * 10.0).round() / 10.0,
            "wind_mph": (wind_mph * 10.0).round() / 10.0,
            "conditions": desc,
            "is_day": is_day,
            "minecraft_weather": mc_weather,
            "minecraft_time": if is_day { "day" } else { "night" },
        })
        .to_string())
    }

    async fn get_bitcoin_stats(&self) -> std::result::Result<String, String> {
        let height_fut = self
            .http
            .get("https://mempool.space/api/blocks/tip/height")
            .send();
        let fees_fut = self
            .http
            .get("https://mempool.space/api/v1/fees/recommended")
            .send();
        let prices_fut = self
            .http
            .get("https://mempool.space/api/v1/prices")
            .send();

        let (height_res, fees_res, prices_res) = tokio::join!(height_fut, fees_fut, prices_fut);

        let block_height = match height_res {
            Ok(r) => r.text().await.ok().and_then(|s| s.trim().parse::<u64>().ok()),
            Err(_) => None,
        };
        let fees: Option<Value> = match fees_res {
            Ok(r) => r.json().await.ok(),
            Err(_) => None,
        };
        let prices: Option<Value> = match prices_res {
            Ok(r) => r.json().await.ok(),
            Err(_) => None,
        };

        if block_height.is_none() && fees.is_none() && prices.is_none() {
            return Err("could not reach mempool.space".into());
        }

        Ok(json!({
            "source": "mempool.space",
            "block_height": block_height,
            "price_usd": prices.as_ref().and_then(|p| p["USD"].as_f64()),
            "fees_sat_vb": fees.as_ref().map(|f| json!({
                "fastest": f["fastestFee"],
                "half_hour": f["halfHourFee"],
                "hour": f["hourFee"],
                "economy": f["economyFee"],
            })),
        })
        .to_string())
    }

    async fn fetch_webpage(&self, url: &str) -> std::result::Result<String, String> {
        let url = url.trim();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("url must start with http:// or https://".into());
        }
        let body = self
            .http
            .get(url)
            .send()
            .await
            .map_err(|e| format!("fetch failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("HTTP error: {e}"))?
            .text()
            .await
            .map_err(|e| format!("reading body failed: {e}"))?;

        let plain = strip_html(&body);
        let trimmed: String = plain.chars().take(3500).collect();
        Ok(trimmed)
    }
}

fn wmo_description(code: i64) -> (&'static str, &'static str) {
    match code {
        0 => ("clear sky", "clear"),
        1 => ("mainly clear", "clear"),
        2 => ("partly cloudy", "clear"),
        3 => ("overcast", "clear"),
        45 | 48 => ("foggy", "clear"),
        51 | 53 | 55 => ("drizzle", "rain"),
        56 | 57 => ("freezing drizzle", "rain"),
        61 | 63 | 65 => ("rain", "rain"),
        66 | 67 => ("freezing rain", "rain"),
        71 | 73 | 75 | 77 => ("snow", "rain"),
        80..=82 => ("rain showers", "rain"),
        85 | 86 => ("snow showers", "rain"),
        95 | 96 | 99 => ("thunderstorm", "thunder"),
        _ => ("unknown", "clear"),
    }
}

/// Light HTML-to-text stripper so fetched pages fit cleanly into model context.
fn strip_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len().min(4096));
    let mut in_tag = false;
    let mut skip_block: Option<&'static str> = None;
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if let Some(end_tag) = skip_block {
            if lower[i..].starts_with(end_tag) {
                i += end_tag.len();
                skip_block = None;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_tag && lower[i..].starts_with("<script") {
            skip_block = Some("</script>");
            i += 7;
            continue;
        }
        if !in_tag && lower[i..].starts_with("<style") {
            skip_block = Some("</style>");
            i += 6;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        i += ch.len_utf8();
        match ch {
            '<' => {
                in_tag = true;
                if !out.ends_with(' ') && !out.ends_with('\n') {
                    out.push(' ');
                }
            }
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
        if out.len() > 16_000 {
            break;
        }
    }
    // Collapse runs of whitespace.
    let mut clean = String::with_capacity(out.len());
    let mut last_ws = true;
    for ch in out.chars() {
        if ch.is_whitespace() {
            if !last_ws {
                clean.push(' ');
                last_ws = true;
            }
        } else {
            clean.push(ch);
            last_ws = false;
        }
    }
    clean.trim().to_string()
}

impl ServerHandler for OracleServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("world-oracle", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "World Oracle MCP server: live real-world weather (with Minecraft weather mapping), \
                 live Bitcoin block height/fees/price from mempool.space, and public webpage reading.",
            )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(Self::tools_list()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let args = Value::Object(request.arguments.unwrap_or_default());
        let outcome = match request.name.as_ref() {
            "get_weather" => {
                let loc = args["location"].as_str().unwrap_or_default();
                self.get_weather(loc).await
            }
            "get_bitcoin_stats" => self.get_bitcoin_stats().await,
            "fetch_webpage" => {
                let url = args["url"].as_str().unwrap_or_default();
                self.fetch_webpage(url).await
            }
            other => Err(format!("unknown oracle tool '{other}'")),
        };
        let result = match outcome {
            Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
            Err(err) => CallToolResult::error(vec![ContentBlock::text(format!("ERROR: {err}"))]),
        };
        Ok(result.into())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let server = OracleServer::new();
    let running = server.serve(stdio()).await?;
    running.waiting().await?;
    Ok(())
}
