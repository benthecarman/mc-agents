//! Voice of God: talk out loud to Zeus from a local web UI (and over Tailscale HTTPS).
//!
//! Supports three paths under `[voice]` in `config.toml`:
//!
//! 1. **Local Live Voice (zero OpenAI key, works in every browser):**
//!    When `stt_url` and `tts_url` are set (e.g. our bundled `voice-server/server.py`
//!    running Faster-Whisper + Kokoro-82M ONNX), the web UI runs real-time Web Audio
//!    Voice Activity Detection (VAD) and Push-to-Talk, transcribes locally via
//!    `/api/stt`, routes the decree into Zeus's `oi-kit` `StateMachine` (+ MCP tools),
//!    flashes transcripts on Minecraft's action bar, and speaks Zeus's reply with
//!    neural audio via `/api/tts`.
//! 2. **Browser Speech fallback:**
//!    If `stt_url`/`tts_url` are omitted and no `OPENAI_API_KEY` is set, falls back
//!    to the browser's Web Speech API + SpeechSynthesis.
//! 3. **`openai_live` (native `oi-kit-providers` WebRTC):**
//!    Negotiates WebRTC directly with `OpenAiLiveVoiceProvider` when `OPENAI_API_KEY`
//!    (or a Realtime-compatible `openai_endpoint`) is configured.

use std::sync::Arc;

use anyhow::Result;
use oi_kit_providers::{
    live_voice_provider::{
        DelegationUpdate, LiveVoiceProvider, ProviderConnectionEvent, WebRtcOffer,
    },
    openai_live_voice_provider::OpenAiLiveVoiceProvider,
};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

use crate::{
    agent::god,
    brain::truncate,
    config::{Config, VoiceConfig},
    console::Console,
    log::{self, Kind},
};

#[derive(Clone)]
struct VoiceState {
    cfg: VoiceConfig,
    console: Option<Arc<Console>>,
    http: reqwest::Client,
    openai_live: Option<Arc<OpenAiLiveVoiceProvider>>,
}

/// Starts the local Voice of God HTTP/WebRTC server if `config.voice.enabled`.
pub fn start(config: Config) {
    if !config.voice.enabled {
        return;
    }
    let console = Console::from_env().ok().map(Arc::new);
    let openai_live = build_openai_live(&config.voice);
    let has_local_stt = config
        .voice
        .stt_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let has_local_tts = config
        .voice
        .tts_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let effective_mode = if openai_live.is_some() {
        "openai_live (oi-kit WebRTC)"
    } else if has_local_stt && has_local_tts {
        "local live voice (Faster-Whisper + Kokoro + oi-kit)"
    } else {
        "browser speech (any LLM, no OpenAI key)"
    };
    let bind = config.voice.bind.clone();
    let state = VoiceState {
        cfg: config.voice,
        console,
        http: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .expect("voice http client"),
        openai_live,
    };

    tokio::spawn(async move {
        let listener = match TcpListener::bind(&bind).await {
            Ok(l) => l,
            Err(e) => {
                log::log("voice", Kind::Fail, format!("failed to bind {bind}: {e:#}"));
                return;
            }
        };
        log::log(
            "voice",
            Kind::Info,
            format!("Voice of God ready at http://{bind} [{effective_mode}]"),
        );
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                continue;
            };
            let state = state.clone();
            tokio::spawn(async move {
                if let Err(e) = handle_connection(stream, state).await {
                    tracing::debug!("voice http connection error: {e:#}");
                }
            });
        }
    });
}

fn build_openai_live(cfg: &VoiceConfig) -> Option<Arc<OpenAiLiveVoiceProvider>> {
    if cfg.mode.eq_ignore_ascii_case("browser") || cfg.mode.eq_ignore_ascii_case("local") {
        return None;
    }
    let key_env = cfg.openai_api_key_env.as_deref().unwrap_or("OPENAI_API_KEY");
    let key = std::env::var(key_env).ok().filter(|k| !k.trim().is_empty())?;
    let instructions = "You are Zeus, god of a Minecraft world. Respond briefly, theatrically, \
        and concisely (1-2 short sentences). Whenever the user asks to change weather, time, \
        smite, teleport, spawn/kill mobs, start a challenge, give items or the diary, or look \
        up real-world weather/Bitcoin/web info, delegate the action so the Minecraft agent \
        executes it.";
    let failure_msg = "Tell the mortal the heavens could not deliver that decree.";
    let mut provider = match OpenAiLiveVoiceProvider::new(
        key,
        cfg.voice.clone(),
        instructions.to_string(),
        failure_msg.to_string(),
    ) {
        Ok(p) => p.with_model(cfg.openai_model.clone()),
        Err(e) => {
            log::log(
                "voice",
                Kind::Fail,
                format!("OpenAiLiveVoiceProvider init failed: {e:#}"),
            );
            return None;
        }
    };
    if let Some(endpoint) = cfg.openai_endpoint.as_deref().filter(|s| !s.trim().is_empty()) {
        match provider.with_endpoint(endpoint) {
            Ok(p) => provider = p,
            Err(e) => {
                log::log("voice", Kind::Fail, format!("invalid voice.openai_endpoint: {e:#}"));
                return None;
            }
        }
    }
    Some(Arc::new(provider))
}

async fn actionbar(console: &Option<Arc<Console>>, color: &str, text: &str) {
    let Some(console) = console else { return };
    let msg = json!({
        "text": truncate(text, 90),
        "color": color,
        "italic": color == "aqua",
    });
    let _ = console.run(&format!("title @a actionbar {msg}")).await;
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency HTTP/1.1 handler
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

async fn read_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            anyhow::bail!("HTTP header too large");
        }
    }
    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_text.lines();
    let first = lines.next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 16 * 1024 * 1024 {
        anyhow::bail!("request body too large");
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    Ok(Some(HttpRequest { method, path, body }))
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await?;
    Ok(())
}

async fn handle_connection(mut stream: TcpStream, state: VoiceState) -> Result<()> {
    let Some(req) = read_request(&mut stream).await? else {
        return Ok(());
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            write_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                VOICE_HTML.as_bytes(),
            )
            .await
        }
        ("GET", "/favicon.svg") | ("GET", "/favicon.ico") => {
            write_response(
                &mut stream,
                "200 OK",
                "image/svg+xml",
                FAVICON_SVG.as_bytes(),
            )
            .await
        }
        ("GET", "/api/config") => {
            let has_local_stt = state.cfg.stt_url.as_deref().is_some_and(|s| !s.is_empty());
            let has_local_tts = state.cfg.tts_url.as_deref().is_some_and(|s| !s.is_empty());
            let mode = if state.openai_live.is_some() {
                "openai_live"
            } else if has_local_stt {
                "local_live"
            } else {
                "browser"
            };
            let payload = json!({
                "mode": mode,
                "speaker": state.cfg.speaker,
                "has_local_stt": has_local_stt,
                "has_local_tts": has_local_tts,
                "tts_voice": state.cfg.tts_voice.as_deref().unwrap_or("am_onyx"),
            })
            .to_string();
            write_response(&mut stream, "200 OK", "application/json", payload.as_bytes()).await
        }
        ("POST", "/api/stt") => {
            let Some(stt_url) = state.cfg.stt_url.as_deref().filter(|s| !s.is_empty()) else {
                let err = json!({"error": "voice.stt_url is not configured"}).to_string();
                return write_response(&mut stream, "404 Not Found", "application/json", err.as_bytes()).await;
            };
            match state
                .http
                .post(stt_url)
                .header("Content-Type", "application/octet-stream")
                .body(req.body)
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    let bytes = resp.bytes().await.unwrap_or_default();
                    write_response(&mut stream, "200 OK", "application/json", &bytes).await
                }
                Ok(resp) => {
                    let detail = resp.text().await.unwrap_or_default();
                    let err = json!({"error": format!("local STT error: {detail}")}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
                Err(e) => {
                    let err = json!({"error": format!("local STT unreachable: {e}")}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
            }
        }
        ("POST", "/api/speak") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let text = body["text"].as_str().unwrap_or("").trim().to_string();
            let speaker = body["speaker"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&state.cfg.speaker)
                .to_string();
            if text.is_empty() {
                let err = json!({"error": "empty transcript"}).to_string();
                return write_response(&mut stream, "400 Bad Request", "application/json", err.as_bytes()).await;
            }
            actionbar(&state.console, "aqua", &format!("🎙 {speaker}: \"{text}\"")).await;
            match god::ask_god(speaker, text).await {
                Ok(reply) => {
                    actionbar(&state.console, "gold", &format!("⚡ Zeus: {reply}")).await;
                    let out = json!({"reply": reply}).to_string();
                    write_response(&mut stream, "200 OK", "application/json", out.as_bytes()).await
                }
                Err(e) => {
                    let err = json!({"error": format!("{e:#}")}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
            }
        }
        ("POST", "/api/tts") => {
            let Some(tts_url) = state.cfg.tts_url.as_deref().filter(|s| !s.is_empty()) else {
                let err = json!({"error": "voice.tts_url is not configured"}).to_string();
                return write_response(&mut stream, "404 Not Found", "application/json", err.as_bytes()).await;
            };
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let input = body["text"].as_str().unwrap_or("");
            let voice = body["voice"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or(state.cfg.tts_voice.as_deref())
                .unwrap_or("am_onyx");
            let payload = json!({
                "model": state.cfg.tts_model.as_deref().unwrap_or("kokoro"),
                "voice": voice,
                "input": input,
                "response_format": "wav",
            });
            match state.http.post(tts_url).json(&payload).send().await {
                Ok(resp) if resp.status().is_success() => {
                    let ctype = resp
                        .headers()
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("audio/wav")
                        .to_string();
                    let audio = resp.bytes().await.unwrap_or_default();
                    write_response(&mut stream, "200 OK", &ctype, &audio).await
                }
                Ok(resp) => {
                    let err = json!({"error": format!("local TTS HTTP {}", resp.status())}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
                Err(e) => {
                    let err = json!({"error": format!("local TTS failed: {e}")}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
            }
        }
        ("POST", "/api/webrtc/offer") => {
            let Some(provider) = state.openai_live.clone() else {
                let err = json!({"error": "openai_live mode is not active (set OPENAI_API_KEY)"}).to_string();
                return write_response(&mut stream, "400 Bad Request", "application/json", err.as_bytes()).await;
            };
            let sdp = String::from_utf8_lossy(&req.body).into_owned();
            let Some(offer) = WebRtcOffer::new(sdp) else {
                let err = json!({"error": "invalid WebRTC SDP offer"}).to_string();
                return write_response(&mut stream, "400 Bad Request", "application/json", err.as_bytes()).await;
            };
            match provider.start(offer, Vec::new(), None).await {
                Ok((answer, mut conn)) => {
                    let console = state.console.clone();
                    let speaker = state.cfg.speaker.clone();
                    tokio::spawn(async move {
                        let mut last_user_text = String::new();
                        loop {
                            match conn.next_event().await {
                                ProviderConnectionEvent::TranscriptDelta { role, text, .. } => {
                                    if role == rmcp::model::Role::User {
                                        last_user_text.push_str(&text);
                                        actionbar(
                                            &console,
                                            "aqua",
                                            &format!("🎙 {speaker}: {last_user_text}"),
                                        )
                                        .await;
                                    } else {
                                        actionbar(&console, "gold", &format!("⚡ Zeus: {text}")).await;
                                    }
                                }
                                ProviderConnectionEvent::DelegationRequested {
                                    delegation_id,
                                    ..
                                } => {
                                    let spoken = std::mem::take(&mut last_user_text);
                                    let decree = if spoken.trim().is_empty() {
                                        "Check the world and respond to your master.".to_string()
                                    } else {
                                        spoken
                                    };
                                    let reply = match god::ask_god(speaker.clone(), decree).await {
                                        Ok(r) => r,
                                        Err(e) => format!("Failed: {e:#}"),
                                    };
                                    actionbar(&console, "gold", &format!("⚡ Zeus: {reply}")).await;
                                    let _ = conn
                                        .send_delegation_update(DelegationUpdate {
                                            provider_delegation_id: delegation_id,
                                            text: reply,
                                        })
                                        .await;
                                }
                                ProviderConnectionEvent::Closed
                                | ProviderConnectionEvent::Failed => break,
                                ProviderConnectionEvent::ReceiverLagged => {}
                            }
                        }
                        let _ = conn.stop().await;
                    });
                    let sdp_answer = answer.into_sdp();
                    write_response(&mut stream, "200 OK", "application/sdp", sdp_answer.as_bytes()).await
                }
                Err(e) => {
                    let err = json!({"error": format!("OpenAiLiveVoiceProvider failed: {e:#}")}).to_string();
                    write_response(&mut stream, "502 Bad Gateway", "application/json", err.as_bytes()).await
                }
            }
        }
        _ => write_response(&mut stream, "404 Not Found", "text/plain", b"not found").await,
    }
}

const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#241e46"/>
      <stop offset="100%" stop-color="#0d0e19"/>
    </linearGradient>
    <linearGradient id="bolt" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ffe07d"/>
      <stop offset="100%" stop-color="#e08b22"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="15" fill="url(#bg)"/>
  <rect x="2" y="2" width="60" height="60" rx="13" fill="none" stroke="#f6c959" stroke-opacity="0.45" stroke-width="2.5"/>
  <path d="M36 9 L16 36 H30 L26 55 L48 27 H34 Z" fill="url(#bolt)"/>
</svg>"##;

const VOICE_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<title>Voice of Olympus — mc-agents × oi-kit</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top, #1f1b38 0%, #0b0c14 70%);
    color: #f4f1ea; min-height: 100vh; display: flex; flex-direction: column;
    align-items: center; justify-content: center; padding: 24px; box-sizing: border-box;
  }
  .card {
    width: 100%; max-width: 580px; background: rgba(18, 20, 32, 0.9);
    border: 1px solid rgba(244, 196, 84, 0.28); border-radius: 18px;
    padding: 28px; box-shadow: 0 24px 60px rgba(0,0,0,0.55);
  }
  h1 { margin: 0 0 6px; font-size: 1.55rem; letter-spacing: 0.02em; color: #f6c959; }
  .sub { margin: 0 0 16px; color: #9aa0b8; font-size: 0.9rem; line-height: 1.4; }
  .meta { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
  .badge {
    display: inline-block; padding: 5px 11px; border-radius: 999px; font-size: 0.76rem;
    background: rgba(246, 201, 89, 0.14); color: #f6c959;
  }
  select {
    background: #10121e; color: #f4f1ea; border: 1px solid #2e334a; border-radius: 8px;
    padding: 5px 10px; font-size: 0.82rem;
  }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .mic, .ptt {
    padding: 16px 12px; border-radius: 14px; border: 0; cursor: pointer;
    font-size: 1rem; font-weight: 600; transition: transform 0.1s, box-shadow 0.2s;
    user-select: none; -webkit-user-select: none;
  }
  .mic { background: linear-gradient(135deg, #f6c959, #d9822b); color: #141118; }
  .mic:hover { transform: translateY(-1px); box-shadow: 0 10px 24px rgba(246, 201, 89, 0.25); }
  .mic.live { background: linear-gradient(135deg, #ef5350, #b71c1c); color: #fff; }
  .ptt { background: #1c2238; color: #f4f1ea; border: 1px solid #353d5e; }
  .ptt.recording { background: linear-gradient(135deg, #42a5f5, #1565c0); color: #fff; border-color: transparent; }
  .meter-wrap {
    margin-top: 14px; height: 8px; border-radius: 999px; background: #10121e;
    overflow: hidden; border: 1px solid #23283d;
  }
  .meter {
    height: 100%; width: 0%; background: linear-gradient(90deg, #4fc3f7, #f6c959, #ef5350);
    transition: width 60ms linear;
  }
  .status { margin-top: 8px; font-size: 0.82rem; color: #9aa0b8; min-height: 1.2em; }
  .row { display: flex; gap: 8px; margin-top: 14px; }
  input {
    flex: 1; padding: 11px 13px; border-radius: 10px; border: 1px solid #2e334a;
    background: #10121e; color: #f4f1ea; font-size: 0.94rem;
  }
  button.send {
    padding: 11px 16px; border-radius: 10px; border: 1px solid #3a405c;
    background: #1b2036; color: #f4f1ea; cursor: pointer; font-weight: 600;
  }
  #log {
    margin-top: 16px; max-height: 290px; overflow-y: auto; display: flex;
    flex-direction: column; gap: 10px; font-size: 0.92rem;
  }
  .msg { padding: 10px 13px; border-radius: 10px; line-height: 1.4; }
  .you { background: rgba(79, 195, 247, 0.12); border-left: 3px solid #4fc3f7; }
  .zeus { background: rgba(246, 201, 89, 0.12); border-left: 3px solid #f6c959; }
  .sys { color: #8c92ab; font-size: 0.82rem; }
</style>
</head>
<body>
<div class="card">
  <h1>⚡ Voice of Olympus</h1>
  <p class="sub">Hands-free local Live Voice → Zeus (<code>oi-kit</code> + MCP oracle tools) → live on your Minecraft action bar.</p>
  <div class="meta">
    <div id="badge" class="badge">Connecting…</div>
    <select id="voiceSel" title="Zeus Voice">
      <option value="am_onyx">Voice: Onyx (Zeus Deep)</option>
      <option value="bm_george">Voice: George (British Oracle)</option>
      <option value="am_adam">Voice: Adam (Narrator)</option>
      <option value="bm_lewis">Voice: Lewis (Scholar)</option>
      <option value="af_heart">Voice: Heart (Athena)</option>
    </select>
  </div>
  <div class="btns">
    <button id="mic" class="mic">🎙 Go Live (Hands-Free)</button>
    <button id="ptt" class="ptt">🎤 Hold to Talk (Space)</button>
  </div>
  <div class="meter-wrap"><div id="meter" class="meter"></div></div>
  <div id="status" class="status">Ready. Click Go Live or hold Space to speak.</div>
  <div class="row">
    <input id="text" placeholder="Or type: &quot;Match Austin weather and give me the diary&quot;" />
    <button id="send" class="send">Send</button>
  </div>
  <div id="log"></div>
</div>
<script>
const logEl = document.getElementById('log');
const micBtn = document.getElementById('mic');
const pttBtn = document.getElementById('ptt');
const badgeEl = document.getElementById('badge');
const statusEl = document.getElementById('status');
const meterEl = document.getElementById('meter');
const voiceSel = document.getElementById('voiceSel');
const textEl = document.getElementById('text');
const sendBtn = document.getElementById('send');

let cfg = { mode: 'local_live', speaker: 'benthecarman', has_local_stt: true, has_local_tts: true, tts_voice: 'am_onyx' };
let audioStream = null;
let audioCtx = null;
let analyser = null;
let vadActive = false;
let busy = false;
let speakingAudio = null;
let recorder = null;
let chunks = [];
let pttRecording = false;
let pc = null;

function setStatus(s) { statusEl.textContent = s; }
function addLog(cls, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  logEl.prepend(d);
}

async function init() {
  const r = await fetch('/api/config');
  cfg = await r.json();
  if (cfg.tts_voice) voiceSel.value = cfg.tts_voice;
  if (cfg.mode === 'openai_live') {
    badgeEl.textContent = 'oi-kit OpenAiLiveVoiceProvider (WebRTC)';
    pttBtn.style.display = 'none';
  } else if (cfg.has_local_stt) {
    badgeEl.textContent = 'Local Live Voice · Whisper + Kokoro + oi-kit (No OpenAI)';
  } else {
    badgeEl.textContent = 'Browser Speech · oi-kit (No OpenAI)';
  }
}

async function ensureMic() {
  if (audioStream) return audioStream;
  audioStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
  });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = audioCtx.createMediaStreamSource(audioStream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  src.connect(analyser);
  return audioStream;
}

function currentRms() {
  if (!analyser) return 0;
  const buf = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / buf.length);
}

function pickMime() {
  for (const m of ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4']) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  }
  return '';
}

async function playZeusVoice(text) {
  if (!text) return;
  if (cfg.has_local_tts) {
    try {
      setStatus('🔊 Synthesizing Zeus (Kokoro)…');
      const r = await fetch('/api/tts', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ text, voice: voiceSel.value })
      });
      if (r.ok) {
        const blob = await r.blob();
        const url = URL.createObjectURL(blob);
        return await new Promise((resolve) => {
          const a = new Audio(url);
          speakingAudio = a;
          setStatus('⚡ Zeus is speaking…');
          a.onended = () => { URL.revokeObjectURL(url); speakingAudio = null; resolve(); };
          a.onerror = () => { URL.revokeObjectURL(url); speakingAudio = null; resolve(); };
          a.play().catch(() => { speakingAudio = null; resolve(); });
        });
      }
    } catch (_) {}
  }
  if ('speechSynthesis' in window) {
    return await new Promise((resolve) => {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.pitch = 0.78; u.rate = 0.96;
      u.onend = resolve; u.onerror = resolve;
      window.speechSynthesis.speak(u);
    });
  }
}

async function sendDecree(text) {
  if (!text || !text.trim()) return;
  busy = true;
  addLog('you', '🎙 ' + cfg.speaker + ': ' + text);
  setStatus('⚡ Zeus is thinking (oi-kit + MCP)…');
  try {
    const r = await fetch('/api/speak', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text, speaker: cfg.speaker })
    });
    const data = await r.json();
    if (data.reply) {
      addLog('zeus', '⚡ Zeus: ' + data.reply);
      await playZeusVoice(data.reply);
    } else {
      addLog('sys', 'Error: ' + (data.error || 'unknown error'));
    }
  } catch (e) {
    addLog('sys', 'Request failed: ' + e);
  } finally {
    busy = false;
    setStatus(vadActive ? '🟢 Live — speak anytime…' : 'Ready.');
  }
}

async function processAudioBlob(blob) {
  if (!blob || blob.size < 400) return;
  busy = true;
  setStatus('📝 Transcribing locally (Faster-Whisper)…');
  try {
    const r = await fetch('/api/stt', { method: 'POST', body: blob });
    const data = await r.json();
    const transcript = (data.text || '').trim();
    if (!transcript) {
      busy = false;
      setStatus(vadActive ? '🟢 Live — speak anytime…' : 'Heard silence — try again.');
      return;
    }
    await sendDecree(transcript);
  } catch (e) {
    addLog('sys', 'STT failed: ' + e);
    busy = false;
    setStatus(vadActive ? '🟢 Live — speak anytime…' : 'Ready.');
  }
}

// Hands-free Voice Activity Detection loop
async function startHandsFree() {
  await ensureMic();
  vadActive = true;
  micBtn.classList.add('live');
  micBtn.textContent = '⏹ Stop Live Voice';
  setStatus('🟢 Live — speak anytime…');

  const THRESH = 0.022;
  const SILENCE_MS = 800;
  const MIN_SPEECH_MS = 350;
  const MAX_SPEECH_MS = 12000;

  let isSpeaking = false;
  let speechStart = 0;
  let lastLoud = 0;
  let vadRec = null;
  let vadChunks = [];

  function stopVadRec(send) {
    const rec = vadRec;
    vadRec = null;
    isSpeaking = false;
    if (!rec || rec.state === 'inactive') return;
    rec.onstop = () => {
      const blob = new Blob(vadChunks, { type: rec.mimeType || 'audio/webm' });
      vadChunks = [];
      if (send) processAudioBlob(blob);
    };
    rec.stop();
  }

  function tick() {
    if (!vadActive) {
      meterEl.style.width = '0%';
      stopVadRec(false);
      return;
    }
    const rms = currentRms();
    meterEl.style.width = Math.min(100, Math.round(rms * 500)) + '%';
    const now = performance.now();

    if (!busy && !speakingAudio && !pttRecording) {
      if (rms > THRESH) {
        lastLoud = now;
        if (!isSpeaking) {
          isSpeaking = true;
          speechStart = now;
          vadChunks = [];
          const mime = pickMime();
          vadRec = mime ? new MediaRecorder(audioStream, { mimeType: mime }) : new MediaRecorder(audioStream);
          vadRec.ondataavailable = (e) => { if (e.data.size > 0) vadChunks.push(e.data); };
          vadRec.start(100);
          setStatus('🔴 Hearing you…');
        }
      } else if (isSpeaking && (now - lastLoud > SILENCE_MS || now - speechStart > MAX_SPEECH_MS)) {
        const dur = now - speechStart;
        stopVadRec(dur >= MIN_SPEECH_MS);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function stopHandsFree() {
  vadActive = false;
  micBtn.classList.remove('live');
  micBtn.textContent = '🎙 Go Live (Hands-Free)';
  setStatus('Stopped.');
}

// Push-to-Talk (button hold or Spacebar hold)
async function pttStart() {
  if (pttRecording || busy) return;
  if (!cfg.has_local_stt) { toggleBrowserSpeech(); return; }
  await ensureMic();
  pttRecording = true;
  pttBtn.classList.add('recording');
  pttBtn.textContent = '🔴 Listening… release to send';
  setStatus('🔴 Recording (Push-to-Talk)…');
  chunks = [];
  const mime = pickMime();
  recorder = mime ? new MediaRecorder(audioStream, { mimeType: mime }) : new MediaRecorder(audioStream);
  recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  recorder.start(100);
}

function pttEnd() {
  if (!pttRecording || !recorder) return;
  pttRecording = false;
  pttBtn.classList.remove('recording');
  pttBtn.textContent = '🎤 Hold to Talk (Space)';
  const rec = recorder;
  recorder = null;
  rec.onstop = () => {
    const blob = new Blob(chunks, { type: rec.mimeType || 'audio/webm' });
    chunks = [];
    processAudioBlob(blob);
  };
  if (rec.state !== 'inactive') rec.stop();
}

async function toggleOpenAiLive() {
  if (pc) {
    pc.close(); pc = null;
    micBtn.classList.remove('live');
    micBtn.textContent = '🎙 Start Live WebRTC';
    addLog('sys', 'WebRTC voice session ended.');
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  pc = new RTCPeerConnection();
  stream.getTracks().forEach(t => pc.addTrack(t, stream));
  const audioEl = document.createElement('audio');
  audioEl.autoplay = true;
  pc.ontrack = e => { audioEl.srcObject = e.streams[0]; };
  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  const resp = await fetch('/api/webrtc/offer', {
    method: 'POST',
    headers: {'Content-Type': 'application/sdp'},
    body: offer.sdp
  });
  if (!resp.ok) {
    addLog('sys', 'WebRTC failed: ' + await resp.text());
    pc.close(); pc = null;
    return;
  }
  await pc.setRemoteDescription({ type: 'answer', sdp: await resp.text() });
  micBtn.classList.add('live');
  micBtn.textContent = '⏹ Stop Live WebRTC';
  addLog('sys', 'Connected to Zeus via oi-kit OpenAiLiveVoiceProvider!');
}

let recognition = null, brListening = false;
function toggleBrowserSpeech() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { addLog('sys', 'Browser SpeechRecognition unavailable.'); return; }
  if (brListening && recognition) { brListening = false; recognition.stop(); micBtn.classList.remove('live'); micBtn.textContent = '🎙 Go Live'; return; }
  recognition = new SR();
  recognition.continuous = true;
  recognition.lang = 'en-US';
  recognition.onresult = (e) => {
    for (let i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) sendDecree(e.results[i][0].transcript.trim());
    }
  };
  recognition.onend = () => { if (brListening) { try { recognition.start(); } catch (_) {} } };
  brListening = true;
  recognition.start();
  micBtn.classList.add('live');
  micBtn.textContent = '⏹ Listening…';
}

micBtn.onclick = async () => {
  try {
    if (cfg.mode === 'openai_live') await toggleOpenAiLive();
    else if (cfg.has_local_stt) { if (vadActive) stopHandsFree(); else await startHandsFree(); }
    else toggleBrowserSpeech();
  } catch (e) {
    addLog('sys', 'Mic error: ' + e);
    setStatus('Mic permission denied or unavailable.');
  }
};

pttBtn.onmousedown = () => pttStart();
pttBtn.onmouseup = () => pttEnd();
pttBtn.onmouseleave = () => { if (pttRecording) pttEnd(); };
pttBtn.ontouchstart = (e) => { e.preventDefault(); pttStart(); };
pttBtn.ontouchend = (e) => { e.preventDefault(); pttEnd(); };

window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.repeat && document.activeElement !== textEl) {
    e.preventDefault();
    pttStart();
  }
});
window.addEventListener('keyup', (e) => {
  if (e.code === 'Space' && pttRecording) {
    e.preventDefault();
    pttEnd();
  }
});

sendBtn.onclick = () => { sendDecree(textEl.value); textEl.value = ''; };
textEl.onkeydown = (e) => { if (e.key === 'Enter') { sendBtn.click(); } };
init();
</script>
</body>
</html>
"#;
