//! The Haunted Diary: Tom Riddle–style in-world text generation powered by a
//! persistent `oi-kit` `StateMachine`.
//!
//! Two interfaces share the same persistent `oi-kit` session (with
//! `CompactionOperation`, `ExitOnErrorOperation`, `ExtensionOperation` for MCP,
//! and `MaxTurnsOperation`):
//!
//! 1. **Book & Quill** (`"Tom's Diary"`): Write a line in your held Book & Quill
//!    and click **Done**. Over RCON, the diary detects your new ink, plays ink
//!    particles + sound, thinks with MCP tools, and writes its reply right back
//!    onto the pages of your book.
//! 2. **Haunted Sign → Live-Streaming Parchment**: Edit any wooden sign with
//!    `config.diary.sign_prefix` (default `?`) on line 1. Azalea catches
//!    `ClientboundBlockEntityData` instantly, erases your text with squid-ink
//!    particles, and streams `oi-kit`'s response live onto a floating
//!    `minecraft:text_display` parchment above the sign (and updates the sign
//!    itself when complete).

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use anyhow::Result;
use async_trait::async_trait;
use azalea::core::position::BlockPos;
use oi_kit_agent::{
    compaction::{CompactionEffect, CompactionOperation},
    events::AgentEvent,
    exit_on_error::ExitOnErrorOperation,
    inference::{InferenceEffect, InferenceRequestPreparer, InferenceRunner, PreparedInferenceRequest},
    machine::{EffectHandler, MachineSession, SessionLoader, StateMachine, Step},
    max_turns::MaxTurnsOperation,
    operation::{ConversationEffect, Emitter, InferenceInput, MachineEffect},
};
use oi_kit_context_management::{ProviderModel, TokenEstimator, DEFAULT_COMPACTION_THRESHOLD};
use oi_kit_provider_types::conversation::{
    message::Message, token_usage::ProviderUsage, Conversation,
};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    brain::{describe_event, mcp, strip_safety_tags, truncate, Llm, Tier},
    config::{Config, DiaryConfig, Role},
    console::Console,
    log::{self, Kind},
};

/// Minecraft Book & Quill visual page fits ~14 lines of ~19 chars (~210 chars comfortably).
const BOOK_PAGE_CHARS: usize = 210;
const MAX_DIARY_PAGES: usize = 40;

#[derive(Debug, Clone)]
enum SignInput {
    Edited { pos: BlockPos, lines: [String; 4] },
    Triggered { pos: BlockPos },
}

struct DiaryBus {
    sign_tx: mpsc::UnboundedSender<SignInput>,
    watched_players: Mutex<HashSet<String>>,
    /// Deduplicates sign packets received by multiple bots in the same swarm.
    recent_signs: Mutex<HashMap<(i32, i32, i32), (String, Instant)>>,
    /// Tracks text we ourselves just wrote to signs so we never re-trigger on it.
    self_written_signs: Mutex<HashMap<(i32, i32, i32), Instant>>,
    /// Deduplicates button/lever trigger packets received across bots.
    recent_triggers: Mutex<HashMap<(i32, i32, i32), Instant>>,
}

static DIARY_BUS: OnceLock<Arc<DiaryBus>> = OnceLock::new();

/// Registers a player name so the Book & Quill watcher monitors their held diary.
pub fn watch_player(name: &str) {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(bus) = DIARY_BUS.get() {
        bus.watched_players
            .lock()
            .unwrap()
            .insert(trimmed.to_string());
    }
}

/// Called from `runtime.rs` whenever any bot receives a `ClientboundBlockEntityData`
/// packet for a sign or hanging sign.
pub fn on_sign_update(pos: BlockPos, lines: [String; 4]) {
    let Some(bus) = DIARY_BUS.get() else {
        return;
    };
    let key = (pos.x, pos.y, pos.z);
    if let Some(written_at) = bus.self_written_signs.lock().unwrap().get(&key) {
        if written_at.elapsed() < Duration::from_secs(4) {
            return;
        }
    }
    let joined = lines
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if joined.is_empty() {
        return;
    }
    {
        let mut recent = bus.recent_signs.lock().unwrap();
        if let Some((prev, at)) = recent.get(&key) {
            if prev == &joined && at.elapsed() < Duration::from_secs(2) {
                return;
            }
        }
        recent.insert(key, (joined, Instant::now()));
    }
    let _ = bus.sign_tx.send(SignInput::Edited { pos, lines });
}

/// Called from `runtime.rs` whenever a button, lever, or pressure plate flips to
/// `powered = true` — re-fires any remembered `?` sign within 2 blocks!
pub fn on_trigger_block(pos: BlockPos) {
    let Some(bus) = DIARY_BUS.get() else {
        return;
    };
    let key = (pos.x, pos.y, pos.z);
    {
        let mut recent = bus.recent_triggers.lock().unwrap();
        if let Some(at) = recent.get(&key) {
            if at.elapsed() < Duration::from_secs(2) {
                return;
            }
        }
        recent.insert(key, Instant::now());
    }
    let _ = bus.sign_tx.send(SignInput::Triggered { pos });
}

/// Extracts the 4 front-text message lines from a vanilla 1.21 sign block-entity NBT tag.
pub fn extract_sign_lines(tag: &simdnbt::owned::Nbt) -> Option<[String; 4]> {
    let simdnbt::owned::Nbt::Some(root) = tag else {
        return None;
    };
    let front = root.compound("front_text")?;
    let messages = front.list("messages")?;
    let mut lines = [String::new(), String::new(), String::new(), String::new()];
    if let Some(strings) = messages.strings() {
        for (i, s) in strings.iter().take(4).enumerate() {
            lines[i] = parse_text_component(&s.to_str());
        }
        return Some(lines);
    }
    if let Some(compounds) = messages.compounds() {
        for (i, c) in compounds.iter().take(4).enumerate() {
            if let Some(text) = c.string("text") {
                lines[i] = text.to_str().into_owned();
            }
        }
        return Some(lines);
    }
    None
}

/// Vanilla sign lines can be plain strings or JSON text components like `{"text":"hello"}`.
fn parse_text_component(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "\"\"" {
        return String::new();
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        match val {
            serde_json::Value::String(s) => return s,
            serde_json::Value::Object(map) => {
                if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                    return t.to_string();
                }
            }
            _ => {}
        }
    }
    trimmed.trim_matches('"').to_string()
}

/// Starts the Haunted Diary background tasks (Sign listener + RCON Book & Quill watcher).
pub fn start(config: Config) {
    if !config.diary.enabled {
        return;
    }
    let llm = match Llm::from_config(&config.llm) {
        Ok(llm) => llm
            .with_timeout(Duration::from_secs(config.limits.turn_timeout_secs))
            .with_extensions(mcp::source_for("diary", "diary", Role::God, true)),
        Err(e) => {
            log::log("diary", Kind::Fail, format!("diary failed to init LLM: {e:#}"));
            return;
        }
    };
    let console = match Console::from_env() {
        Ok(c) => Arc::new(c),
        Err(_) => {
            log::log("diary", Kind::Info, "MC_CONSOLE not set: Haunted Diary disabled");
            return;
        }
    };
    let (sign_tx, sign_rx) = mpsc::unbounded_channel();
    let mut initial_watchers = HashSet::new();
    for h in &config.diary.holders {
        if !h.trim().is_empty() {
            initial_watchers.insert(h.trim().to_string());
        }
    }
    if !config.voice.speaker.trim().is_empty() {
        initial_watchers.insert(config.voice.speaker.trim().to_string());
    }
    for bot in &config.bots {
        for master in &bot.obeys {
            if !master.trim().is_empty() {
                initial_watchers.insert(master.trim().to_string());
            }
        }
    }
    let bus = Arc::new(DiaryBus {
        sign_tx,
        watched_players: Mutex::new(initial_watchers),
        recent_signs: Mutex::new(HashMap::new()),
        self_written_signs: Mutex::new(HashMap::new()),
        recent_triggers: Mutex::new(HashMap::new()),
    });
    let _ = DIARY_BUS.set(bus.clone());

    let brain = Arc::new(DiaryBrain::new(llm, config.diary.clone(), config.limits.inferences_per_turn));
    log::log(
        "diary",
        Kind::Info,
        format!(
            "Haunted Diary awake (book: \"{}\", sign prefix: \"{}\", RCON book watcher: {})",
            config.diary.name,
            config.diary.sign_prefix,
            matches!(*console, Console::Rcon { .. })
        ),
    );

    let speaker = config.voice.speaker.clone();
    // Task 1: Native Wooden Signs (Live MCP Tickers + Repeatable Bot Job Signs + Punchy 4-Line Oracle).
    tokio::spawn(run_sign_loop(
        sign_rx,
        brain.clone(),
        console.clone(),
        config.diary.clone(),
        speaker,
        bus.clone(),
    ));

    // Task 2: Literal Book & Quill watcher (requires RCON so we can read NBT back).
    if matches!(*console, Console::Rcon { .. }) {
        tokio::spawn(run_book_loop(brain, console, config.diary, bus));
    } else {
        log::log(
            "diary",
            Kind::Info,
            "Book & Quill watcher needs RCON (enable-rcon=true + MC_CONSOLE=rcon:localhost:25575); Haunted Signs still work over FIFO!",
        );
    }
}

// ---------------------------------------------------------------------------
// Option B: Native Wooden Signs (Live MCP Tickers + Repeatable Job Signs + Oracle)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum TickerKind {
    Bitcoin,
    Weather(String),
    Bots,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SignCommand {
    Ticker(TickerKind),
    God { command: String },
    Job { target: String, task: String },
    Oracle { question: String },
}

fn classify_sign(question: &str, workers: &[String]) -> SignCommand {
    let trimmed = question.trim();
    let lower = trimmed.to_lowercase();
    if lower == "btc" || lower == "bitcoin" || lower == "mempool" {
        return SignCommand::Ticker(TickerKind::Bitcoin);
    }
    if lower == "bots" || lower == "status" || lower == "team" {
        return SignCommand::Ticker(TickerKind::Bots);
    }
    if let Some(city) = lower
        .strip_prefix("weather ")
        .map(|_| trimmed[8..].trim())
        .filter(|s| !s.is_empty())
    {
        return SignCommand::Ticker(TickerKind::Weather(city.to_string()));
    }
    if let Some((first, rest)) = trimmed.split_once(char::is_whitespace) {
        let first_clean = first.trim_end_matches([',', ':']).trim_start_matches('@');
        let rest = rest.trim();
        if !rest.is_empty() {
            if first_clean.eq_ignore_ascii_case("zeus") {
                return SignCommand::God {
                    command: rest.to_string(),
                };
            }
            if first_clean.eq_ignore_ascii_case("all")
                || workers.iter().any(|w| w.eq_ignore_ascii_case(first_clean))
            {
                return SignCommand::Job {
                    target: first_clean.to_string(),
                    task: rest.to_string(),
                };
            }
        }
    }
    SignCommand::Oracle {
        question: trimmed.to_string(),
    }
}

fn short_ampm_time() -> String {
    chrono::Local::now().format("%-I:%M %p").to_string()
}

fn format_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

async fn render_ticker(kind: &TickerKind) -> Result<([String; 4], &'static str)> {
    let ts = short_ampm_time();
    match kind {
        TickerKind::Bitcoin => {
            let raw = mcp::call_tool("world-oracle__get_bitcoin_stats", json!({})).await?;
            let v: serde_json::Value = serde_json::from_str(&raw)?;
            let price = v["price_usd"]
                .as_f64()
                .map(|p| format!("${}", format_commas(p.round() as u64)))
                .unwrap_or_else(|| "?".into());
            let height = v["block_height"]
                .as_u64()
                .map(format_commas)
                .unwrap_or_else(|| "?".into());
            let fee = v["fees_sat_vb"]["fastest"]
                .as_u64()
                .map(|f| format!("{f} sat/vB"))
                .unwrap_or_else(|| "?".into());
            Ok((
                [
                    format!("BTC {price}"),
                    format!("Blk {height}"),
                    format!("Fee {fee}"),
                    ts,
                ],
                "gold",
            ))
        }
        TickerKind::Weather(city) => {
            let raw = mcp::call_tool("world-oracle__get_weather", json!({"location": city})).await?;
            let v: serde_json::Value = serde_json::from_str(&raw)?;
            let loc = v["location"].as_str().unwrap_or(city);
            let short_loc: String = loc.split(',').next().unwrap_or(loc).chars().take(15).collect();
            let temp = v["temperature_f"]
                .as_f64()
                .map(|t| format!("{}F", t.round() as i64))
                .unwrap_or_else(|| "?F".into());
            let cond = v["conditions"].as_str().unwrap_or("clear");
            let wind = v["wind_mph"]
                .as_f64()
                .map(|w| format!("Wind {} mph", w.round() as i64))
                .unwrap_or_else(|| "Wind ?".into());
            Ok((
                [
                    short_loc,
                    format!("{temp} {cond}").chars().take(15).collect(),
                    wind.chars().take(15).collect(),
                    ts,
                ],
                "aqua",
            ))
        }
        TickerKind::Bots => {
            let snap = crate::status::snapshot();
            let total = crate::agent::worker_names().len().max(snap.len());
            let active: Vec<(&String, &crate::status::Status)> = snap
                .iter()
                .filter(|(_, s)| !s.doing.trim().is_empty())
                .collect();
            let line3 = active
                .first()
                .map(|(n, s)| format!("{n}: {}", s.doing).chars().take(15).collect())
                .unwrap_or_else(|| "All idle".into());
            Ok((
                [
                    format!("Bots: {total} on"),
                    format!("Busy: {}", active.len()),
                    line3,
                    ts,
                ],
                "green",
            ))
        }
    }
}

async fn sign_still_exists(console: &Console, pos: BlockPos) -> bool {
    if !matches!(console, Console::Rcon { .. }) {
        return true;
    }
    match console
        .run(&format!("data get block {} {} {} front_text", pos.x, pos.y, pos.z))
        .await
    {
        Ok(reply) => reply.contains("front_text") || reply.contains("messages"),
        Err(_) => true,
    }
}

async fn etch_sign_lines(
    console: &Console,
    bus: &DiaryBus,
    pos: BlockPos,
    lines: [String; 4],
    color: &str,
) {
    let mut shown = [String::new(), String::new(), String::new(), String::new()];
    for i in 0..4 {
        shown[i] = lines[i].clone();
        if lines[i].is_empty() && i < 3 {
            continue;
        }
        mark_self_written(bus, pos);
        let _ = set_sign_lines(console, pos, shown.clone(), color).await;
        if i < 3 {
            tokio::time::sleep(Duration::from_millis(140)).await;
        }
    }
}

async fn run_sign_loop(
    mut rx: mpsc::UnboundedReceiver<SignInput>,
    brain: Arc<DiaryBrain>,
    console: Arc<Console>,
    cfg: DiaryConfig,
    speaker: String,
    bus: Arc<DiaryBus>,
) {
    // Active per-sign background tasks (live tickers or bot job status trackers).
    // Editing or re-triggering the same sign cancels its previous task cleanly.
    let mut active_tasks: HashMap<(i32, i32, i32), tokio::task::AbortHandle> = HashMap::new();
    // Remembers the original `? ...` command per sign position so right-clicking
    // Done/Esc or pressing an adjacent button re-fires it with zero retyping.
    let mut remembered_signs: HashMap<(i32, i32, i32), String> = HashMap::new();

    while let Some(input) = rx.recv().await {
        let (pos, question) = match input {
            SignInput::Edited { pos, lines } => {
                let raw_text = lines
                    .iter()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                let key = (pos.x, pos.y, pos.z);
                if cfg.sign_prefix.is_empty() {
                    if raw_text.is_empty() {
                        continue;
                    }
                    remembered_signs.insert(key, raw_text.clone());
                    (pos, raw_text)
                } else if let Some(rest) = raw_text.strip_prefix(&cfg.sign_prefix) {
                    let q = rest.trim().to_string();
                    if q.is_empty() {
                        continue;
                    }
                    remembered_signs.insert(key, q.clone());
                    (pos, q)
                } else if let Some(saved) = remembered_signs.get(&key).cloned() {
                    // Player opened a remembered sign and clicked Done/Esc without retyping!
                    (pos, saved)
                } else {
                    continue;
                }
            }
            SignInput::Triggered { pos: btn } => {
                // 1. Check in-memory remembered signs within Manhattan distance <= 2.
                let found = remembered_signs
                    .iter()
                    .filter_map(|(&(x, y, z), q)| {
                        let dist = (x - btn.x).abs() + (y - btn.y).abs() + (z - btn.z).abs();
                        (dist <= 2).then_some((dist, BlockPos::new(x, y, z), q.clone()))
                    })
                    .min_by_key(|(dist, _, _)| *dist);
                if let Some((_, sign_pos, saved)) = found {
                    (sign_pos, saved)
                } else if let Some((sign_pos, saved)) =
                    find_nearby_sign_command(&console, btn, &cfg.sign_prefix).await
                {
                    // 2. Fallback: read persisted `? ...` command from an adjacent sign's
                    //    hidden `back_text` (or `front_text`), so pre-built button walls
                    //    work immediately and survive restarts!
                    remembered_signs.insert((sign_pos.x, sign_pos.y, sign_pos.z), saved.clone());
                    (sign_pos, saved)
                } else {
                    continue;
                }
            }
        };

        let key = (pos.x, pos.y, pos.z);
        // Persist the command on the hidden back of wall signs so button re-fires survive restarts.
        let _ = save_sign_back_command(&console, pos, &cfg.sign_prefix, &question).await;
        if let Some(prev_task) = active_tasks.remove(&key) {
            prev_task.abort();
        }

        let workers = crate::agent::worker_names();
        let cmd = classify_sign(&question, &workers);
        log::log(
            "diary",
            Kind::Event,
            format!("sign at {} {} {} -> {:?}: \"{}\"", pos.x, pos.y, pos.z, cmd, truncate(&question, 120)),
        );

        // Quick squid-ink puff while processing.
        let _ = console
            .run(&format!(
                "particle minecraft:squid_ink {} {} {} 0.25 0.25 0.25 0.02 12",
                pos.x as f64 + 0.5,
                pos.y as f64 + 0.6,
                pos.z as f64 + 0.5
            ))
            .await;

        match cmd {
            SignCommand::Ticker(kind) => {
                mark_self_written(&bus, pos);
                let _ = set_sign_lines(
                    &console,
                    pos,
                    ["".into(), "Loading MCP...".into(), "".into(), "".into()],
                    "gray",
                )
                .await;
                let console = console.clone();
                let bus = bus.clone();
                let interval = match kind {
                    TickerKind::Bots => Duration::from_secs(15),
                    _ => Duration::from_secs(45),
                };
                let handle = tokio::spawn(async move {
                    loop {
                        match render_ticker(&kind).await {
                            Ok((lines, color)) => {
                                mark_self_written(&bus, pos);
                                let _ = set_sign_lines(&console, pos, lines, color).await;
                            }
                            Err(e) => {
                                mark_self_written(&bus, pos);
                                let _ = set_sign_lines(
                                    &console,
                                    pos,
                                    wrap_sign_lines(&format!("MCP err: {e}")),
                                    "red",
                                )
                                .await;
                            }
                        }
                        tokio::time::sleep(interval).await;
                        if !sign_still_exists(&console, pos).await {
                            break;
                        }
                    }
                })
                .abort_handle();
                active_tasks.insert(key, handle);
            }
            SignCommand::God { command } => {
                mark_self_written(&bus, pos);
                let _ = set_sign_lines(
                    &console,
                    pos,
                    ["[Zeus]".into(), "Listening...".into(), "".into(), "".into()],
                    "yellow",
                )
                .await;
                let reply = match crate::agent::god::ask_god(speaker.clone(), command).await {
                    Ok(r) => r,
                    Err(e) => format!("Err: {e}"),
                };
                etch_sign_lines(&console, &bus, pos, wrap_sign_lines(&reply), "yellow").await;
                let _ = console
                    .run(&format!(
                        "playsound minecraft:block.amethyst_block.chime master @a {} {} {} 0.7 1.2",
                        pos.x, pos.y, pos.z
                    ))
                    .await;
            }
            SignCommand::Job { target, task } => {
                let assigned = crate::agent::dispatch_sign_task(&target, &speaker, &task, pos);
                if assigned.is_empty() {
                    mark_self_written(&bus, pos);
                    let _ = set_sign_lines(
                        &console,
                        pos,
                        ["Unknown bot".into(), target.chars().take(15).collect(), "".into(), "".into()],
                        "red",
                    )
                    .await;
                    continue;
                }
                let header = if assigned.len() == 1 {
                    format!("[{}]", assigned[0])
                } else {
                    format!("[{} bots]", assigned.len())
                };
                let task_short: String = task.chars().take(15).collect();
                let coords = format!("@ {} {} {}", pos.x, pos.y, pos.z);
                mark_self_written(&bus, pos);
                let _ = set_sign_lines(
                    &console,
                    pos,
                    [header.clone(), task_short.clone(), coords.clone(), "Working...".into()],
                    "yellow",
                )
                .await;
                let _ = console
                    .run(&format!(
                        "playsound minecraft:block.note_block.pling master @a {} {} {} 0.8 1.4",
                        pos.x, pos.y, pos.z
                    ))
                    .await;

                // Track the bot's live status on line 4 until it goes idle -> green "Done!".
                if assigned.len() == 1 {
                    let bot_name = assigned[0].clone();
                    let console = console.clone();
                    let bus = bus.clone();
                    let handle = tokio::spawn(async move {
                        let mut saw_busy = false;
                        for _ in 0..120 {
                            tokio::time::sleep(Duration::from_secs(3)).await;
                            if !sign_still_exists(&console, pos).await {
                                break;
                            }
                            let doing = crate::status::get(&bot_name)
                                .map(|s| s.doing)
                                .unwrap_or_default();
                            if !doing.trim().is_empty() {
                                saw_busy = true;
                                mark_self_written(&bus, pos);
                                let _ = set_sign_lines(
                                    &console,
                                    pos,
                                    [
                                        header.clone(),
                                        task_short.clone(),
                                        coords.clone(),
                                        doing.chars().take(15).collect(),
                                    ],
                                    "yellow",
                                )
                                .await;
                            } else if saw_busy {
                                mark_self_written(&bus, pos);
                                let _ = set_sign_lines(
                                    &console,
                                    pos,
                                    [header, task_short, coords, "Done!".into()],
                                    "lime",
                                )
                                .await;
                                let _ = console
                                    .run(&format!(
                                        "playsound minecraft:entity.experience_orb.pickup master @a {} {} {} 0.7 1.2",
                                        pos.x, pos.y, pos.z
                                    ))
                                    .await;
                                break;
                            }
                        }
                    })
                    .abort_handle();
                    active_tasks.insert(key, handle);
                }
            }
            SignCommand::Oracle { question } => {
                mark_self_written(&bus, pos);
                let _ = set_sign_lines(
                    &console,
                    pos,
                    ["".into(), "~ thinking ~".into(), "...".into(), "".into()],
                    "purple",
                )
                .await;

                let prompt = format!(
                    "[Short wooden sign query — reply in 1 to 4 ultra-short lines, MAX 15 characters per line, plain text only, no markdown, no coordinates, fit the entire answer inside 56 characters]\n{question}"
                );
                let reply = match brain.ask(prompt, |_| {}).await {
                    Ok(text) => text,
                    Err(e) => {
                        log::log("diary", Kind::Fail, format!("sign turn failed: {e:#}"));
                        "Ink ran dry.\nAsk again.".into()
                    }
                };
                let lines = parse_four_sign_lines(&reply);
                etch_sign_lines(&console, &bus, pos, lines, "yellow").await;
                let _ = console
                    .run(&format!(
                        "playsound minecraft:block.amethyst_block.chime master @a {} {} {} 0.75 1.2",
                        pos.x, pos.y, pos.z
                    ))
                    .await;
                log::log("diary", Kind::Memory, format!("sign replied: {}", truncate(&reply, 120)));
            }
        }
    }
}

/// Respects explicit newlines if the model returned <=4 short lines; otherwise word-wraps cleanly.
fn parse_four_sign_lines(text: &str) -> [String; 4] {
    let raw_lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if !raw_lines.is_empty()
        && raw_lines.len() <= 4
        && raw_lines.iter().all(|l| l.chars().count() <= 16)
    {
        let mut out = [String::new(), String::new(), String::new(), String::new()];
        for (i, line) in raw_lines.into_iter().take(4).enumerate() {
            out[i] = line.chars().take(15).collect();
        }
        return out;
    }
    wrap_sign_lines(text)
}

fn mark_self_written(bus: &DiaryBus, pos: BlockPos) {
    bus.self_written_signs
        .lock()
        .unwrap()
        .insert((pos.x, pos.y, pos.z), Instant::now());
}

async fn set_sign_lines(
    console: &Console,
    pos: BlockPos,
    lines: [String; 4],
    color: &str,
) -> Result<()> {
    let msgs: Vec<String> = lines.iter().map(|l| text_component_snbt(l)).collect();
    let cmd = format!(
        "data merge block {} {} {} {{front_text:{{messages:[{}],color:\"{color}\",has_glowing_text:1b}}}}",
        pos.x,
        pos.y,
        pos.z,
        msgs.join(",")
    );
    let _ = console.run(&cmd).await?;
    Ok(())
}

/// Stores the original `? <command>` in the sign's `back_text` so wall-sign buttons
/// keep working even after a restart.
async fn save_sign_back_command(
    console: &Console,
    pos: BlockPos,
    prefix: &str,
    question: &str,
) -> Result<()> {
    let full = format!("{prefix}{question}");
    let chunks: Vec<String> = full
        .chars()
        .collect::<Vec<_>>()
        .chunks(64)
        .take(4)
        .map(|c| c.iter().collect())
        .collect();
    let mut lines = [String::new(), String::new(), String::new(), String::new()];
    for (i, c) in chunks.into_iter().enumerate() {
        lines[i] = c;
    }
    let msgs: Vec<String> = lines.iter().map(|l| text_component_snbt(l)).collect();
    let cmd = format!(
        "data merge block {} {} {} {{back_text:{{messages:[{}]}}}}{{}}",
        pos.x,
        pos.y,
        pos.z,
        msgs.join(",")
    )
    .replace("}{}", "");
    let _ = console.run(&cmd).await?;
    Ok(())
}

/// Checks blocks adjacent to a pressed button/lever over RCON for a sign carrying a
/// persisted `? <command>` in its `back_text` (preferred) or `front_text`.
async fn find_nearby_sign_command(
    console: &Console,
    btn: BlockPos,
    prefix: &str,
) -> Option<(BlockPos, String)> {
    if !matches!(console, Console::Rcon { .. }) {
        return None;
    }
    // Check directly above, below, and cardinally adjacent first (distance 1).
    let offsets = [
        (0, 1, 0),
        (0, -1, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];
    for (dx, dy, dz) in offsets {
        let p = BlockPos::new(btn.x + dx, btn.y + dy, btn.z + dz);
        let Ok(raw) = console
            .run(&format!("data get block {} {} {} back_text", p.x, p.y, p.z))
            .await
        else {
            continue;
        };
        if !raw.contains("messages:") {
            continue;
        }
        let joined = extract_snbt_sign_messages(&raw);
        let candidate = if prefix.is_empty() {
            joined
        } else if let Some(rest) = joined.strip_prefix(prefix) {
            rest.trim().to_string()
        } else {
            String::new()
        };
        if !candidate.is_empty() {
            return Some((p, candidate));
        }
    }
    None
}

/// Extracts and concatenates text strings from an RCON `data get block ... back_text` reply.
fn extract_snbt_sign_messages(snbt: &str) -> String {
    let Some(pos) = snbt.find("messages:") else {
        return String::new();
    };
    let rest = &snbt[pos + "messages:".len()..];
    let Some(open) = rest.find('[') else {
        return String::new();
    };
    let bytes = rest.as_bytes();
    let mut i = open + 1;
    let mut depth = 1usize;
    let mut parts = Vec::new();
    while i < bytes.len() && depth > 0 {
        match bytes[i] {
            b'[' => {
                depth += 1;
                i += 1;
            }
            b']' => {
                depth -= 1;
                i += 1;
            }
            b'"' | b'\'' => {
                let prefix = rest[..i].trim_end();
                let is_text = prefix.ends_with("text:")
                    || prefix.ends_with('[')
                    || prefix.ends_with(',');
                let (decoded, next) = read_snbt_string(rest, i);
                i = next;
                if is_text && !decoded.trim().is_empty() {
                    parts.push(decoded);
                }
            }
            _ => i += 1,
        }
    }
    parts.join("").trim().to_string()
}

/// Formats text as a valid Minecraft 1.21 SNBT text component (`{text:"..."}`).
fn text_component_snbt(text: &str) -> String {
    // json!(text) handles escaping quotes, backslashes, and newlines cleanly.
    let quoted = json!(text).to_string();
    format!("{{text:{quoted}}}")
}

// ---------------------------------------------------------------------------
// Option A: Literal Book & Quill (*Tom Riddle's Diary*) over RCON
// ---------------------------------------------------------------------------

async fn run_book_loop(
    brain: Arc<DiaryBrain>,
    console: Arc<Console>,
    cfg: DiaryConfig,
    bus: Arc<DiaryBus>,
) {
    let mut last_seen: HashMap<String, Vec<String>> = HashMap::new();
    let poll = Duration::from_millis(cfg.poll_ms.max(250));

    loop {
        tokio::time::sleep(poll).await;
        let players: Vec<String> = bus.watched_players.lock().unwrap().iter().cloned().collect();
        for player in players {
            let Ok(raw) = console.run(&format!("data get entity {player} SelectedItem")).await else {
                continue;
            };
            if !raw.contains("writable_book") || !raw.contains(&cfg.name) {
                continue;
            }
            let pages = parse_snbt_book_pages(&raw);
            if pages.is_empty() {
                continue;
            }
            let prev = last_seen.get(&player).cloned();
            if prev.as_deref() == Some(pages.as_slice()) {
                continue;
            }
            // First time seeing this diary: record baseline unless it already has a user prompt
            // beyond the initial welcome line.
            if prev.is_none() {
                let joined = pages.join("\n").trim().to_string();
                if joined.is_empty() || joined.starts_with("Write on this page") {
                    last_seen.insert(player.clone(), pages);
                    continue;
                }
            }
            let user_message = extract_new_diary_writing(prev.as_deref().unwrap_or(&[]), &pages);
            last_seen.insert(player.clone(), pages.clone());
            if user_message.is_empty() {
                continue;
            }

            log::log(
                "diary",
                Kind::Event,
                format!("book <{player}>: \"{}\"", truncate(&user_message, 140)),
            );

            // Magical "ink absorbed" feedback immediately.
            let _ = console
                .run(&format!(
                    "playsound minecraft:item.book.page_turn player {player} ~ ~ ~ 0.9 0.8"
                ))
                .await;
            let _ = console
                .run(&format!(
                    "execute at {player} run particle minecraft:enchant ~ ~1.2 ~ 0.45 0.5 0.45 0.4 25"
                ))
                .await;
            let _ = console
                .run(&format!(
                    "title {player} actionbar {{text:{},italic:true,color:\"dark_purple\"}}",
                    json!(format!("The ink absorbs into {}...", cfg.name))
                ))
                .await;

            let prompt = format!(
                "[Written in the enchanted Book & Quill '{}' by {player}]\n{user_message}",
                cfg.name
            );
            let reply = match brain.ask(prompt, |_| {}).await {
                Ok(text) => text,
                Err(e) => {
                    log::log("diary", Kind::Fail, format!("book turn failed: {e:#}"));
                    "The pages shiver, but the ink refuses to form...".into()
                }
            };

            // Tom Riddle style: clear previous messages off the pages so the book always
            // opens fresh to only the diary's latest reply (full history stays in oi-kit).
            let entry = format!("~ {}\n\n", reply.trim());
            let updated_pages: Vec<String> = paginate_book_text(&entry)
                .into_iter()
                .take(MAX_DIARY_PAGES)
                .collect();

            if let Err(e) = replace_held_diary(&console, &player, &cfg.name, &updated_pages).await {
                log::log("diary", Kind::Fail, format!("could not write back to {player}'s diary: {e:#}"));
                continue;
            }
            last_seen.insert(player.clone(), updated_pages);
            let _ = console
                .run(&format!(
                    "playsound minecraft:block.amethyst_block.chime player {player} ~ ~ ~ 0.85 1.15"
                ))
                .await;
            let _ = console
                .run(&format!(
                    "title {player} actionbar {{text:{},italic:true,color:\"gold\"}}",
                    json!(format!("Something wrote back in {}.", cfg.name))
                ))
                .await;
            log::log("diary", Kind::Memory, format!("book replied to {player}: {}", truncate(&reply, 160)));
        }
    }
}

async fn replace_held_diary(
    console: &Console,
    player: &str,
    diary_name: &str,
    pages: &[String],
) -> Result<()> {
    let snbt_pages: Vec<String> = pages
        .iter()
        .map(|p| format!("{{raw:{}}}", json!(p)))
        .collect();
    let cmd = format!(
        "item replace entity {player} weapon.mainhand with minecraft:writable_book[\
         minecraft:custom_name={{text:{},color:\"dark_purple\",italic:false}},\
         minecraft:writable_book_content={{pages:[{}]}}\
         ]",
        json!(diary_name),
        snbt_pages.join(",")
    );
    let _ = console.run(&cmd).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Persistent `oi-kit` StateMachine for the Haunted Diary
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DiarySession {
    id: String,
    conversation: Conversation,
    reported_tokens: Option<i64>,
}

impl MachineSession for DiarySession {
    fn id(&self) -> &str {
        &self.id
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }

    fn reported_context_tokens(&self) -> Option<i64> {
        self.reported_tokens
    }
}

enum DiaryEffect {
    Conversation(ConversationEffect),
    Usage(ProviderUsage),
}

impl From<Message> for DiaryEffect {
    fn from(message: Message) -> Self {
        DiaryEffect::Conversation(ConversationEffect::AppendMessage(message))
    }
}

impl From<ConversationEffect> for DiaryEffect {
    fn from(effect: ConversationEffect) -> Self {
        DiaryEffect::Conversation(effect)
    }
}

impl InferenceEffect for DiaryEffect {
    fn record_usage(usage: ProviderUsage) -> Self {
        DiaryEffect::Usage(usage)
    }
}

impl CompactionEffect for DiaryEffect {}

impl MachineEffect for DiaryEffect {
    fn ensure_message_ids(&mut self) {
        if let DiaryEffect::Conversation(c) = self {
            c.ensure_message_ids();
        }
    }
}

struct DiaryStore {
    session: Mutex<DiarySession>,
}

#[async_trait]
impl SessionLoader<DiarySession> for DiaryStore {
    async fn load(&self, _session_id: &str) -> Result<DiarySession> {
        Ok(self.session.lock().unwrap().clone())
    }
}

#[async_trait]
impl EffectHandler<DiarySession, DiaryEffect> for DiaryStore {
    async fn apply_effects(
        &self,
        _session: &DiarySession,
        effects: &mut [DiaryEffect],
        _emit: &Emitter,
    ) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        for effect in effects {
            match effect {
                DiaryEffect::Usage(u) => {
                    if let Some(tokens) = u.usage.total_tokens.or(u.usage.input_tokens) {
                        session.reported_tokens = Some(tokens);
                    }
                }
                DiaryEffect::Conversation(conv_eff) => match conv_eff {
                    ConversationEffect::AppendMessage(m) => {
                        session.conversation.push(m.clone());
                    }
                    ConversationEffect::ReplaceConversation(c) => {
                        session.conversation = c.clone();
                        session.reported_tokens = None;
                        log::log("diary", Kind::Memory, "oi-kit compacted the diary's conversation");
                    }
                    ConversationEffect::SetMessageVisibility {
                        message_id,
                        user_visible,
                        agent_visible,
                    } => {
                        for m in session.conversation.messages_mut() {
                            if m.id.as_deref() == Some(message_id.as_str()) {
                                m.metadata.user_visible = *user_visible;
                                m.metadata.agent_visible = *agent_visible;
                            }
                        }
                    }
                    ConversationEffect::SetMessageOperationNote {
                        message_id,
                        operation,
                        key,
                        value,
                    } => {
                        for m in session.conversation.messages_mut() {
                            if m.id.as_deref() == Some(message_id.as_str()) {
                                m.metadata
                                    .set_operation_note(operation, key, value.clone());
                            }
                        }
                    }
                    ConversationEffect::PatchToolRequestMeta { .. } => {}
                },
            }
        }
        Ok(())
    }
}

struct DiaryRequestPreparer(String);

#[async_trait]
impl InferenceRequestPreparer<DiarySession> for DiaryRequestPreparer {
    async fn prepare(
        &self,
        _session: &DiarySession,
        _conversation: &Conversation,
        input: InferenceInput,
    ) -> Result<PreparedInferenceRequest> {
        let mut system = self.0.clone();
        for (_, part) in input.prompt_parts {
            system.push_str("\n\n");
            system.push_str(&part);
        }
        let mut additional_messages = Vec::new();
        if !input.moim_parts.is_empty() {
            let note = input.moim_parts.join("\n");
            additional_messages.push(Message::user().with_text(note).with_visibility(false, true));
        }
        Ok(PreparedInferenceRequest {
            system_prompt: system,
            tools: input.tools,
            additional_messages,
        })
    }
}

/// Fast character-based `TokenEstimator` for `CompactionOperation`.
struct CharTokenEstimator;

#[async_trait]
impl TokenEstimator for CharTokenEstimator {
    async fn count_chat_tokens(&self, system: &str, messages: &[Message]) -> usize {
        let msg_chars: usize = messages.iter().map(|m| m.as_concat_text().len() + 16).sum();
        (system.len() + msg_chars) / 4
    }

    async fn count_text_tokens(&self, text: &str) -> usize {
        text.len() / 4
    }
}

struct DiaryBrain {
    llm: Llm,
    cfg: DiaryConfig,
    max_turns: u32,
    store: Arc<DiaryStore>,
    /// Serializes turns on the persistent diary conversation.
    turn_lock: tokio::sync::Mutex<()>,
}

impl DiaryBrain {
    fn new(llm: Llm, cfg: DiaryConfig, max_turns: u32) -> Self {
        let store = Arc::new(DiaryStore {
            session: Mutex::new(DiarySession {
                id: "haunted-diary".into(),
                conversation: Conversation::empty(),
                reported_tokens: None,
            }),
        });
        Self {
            llm,
            cfg,
            max_turns: max_turns.max(4),
            store,
            turn_lock: tokio::sync::Mutex::new(()),
        }
    }

    async fn ask<F>(&self, prompt: String, on_stream: F) -> Result<String>
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        let _guard = self.turn_lock.lock().await;
        {
            let mut session = self.store.session.lock().unwrap();
            session
                .conversation
                .push(Message::user().with_text(prompt).with_generated_id_if_missing());
        }

        let model = self.llm.model_config(Tier::Fast);
        let cancel = CancellationToken::new();

        let compaction = CompactionOperation::new(
            Arc::new(ProviderModel::new(self.llm.provider(), model.clone())),
            Arc::new(CharTokenEstimator),
            self.cfg.context_limit.max(4096),
            DEFAULT_COMPACTION_THRESHOLD,
        );
        let inference = InferenceRunner::<DiarySession, DiaryEffect>::new(
            self.llm.provider(),
            model,
        )
        .with_request_preparer(Arc::new(DiaryRequestPreparer(self.cfg.personality.clone())));

        let mut steps: Vec<Step<'_, DiarySession, DiaryEffect>> = vec![
            Step::Operation(Arc::new(compaction)),
            Step::Operation(Arc::new(ExitOnErrorOperation)),
        ];
        if let Some(ext) = self.llm.extensions() {
            steps.push(Step::Operation(Arc::new(ext.operation())));
        }
        steps.push(Step::Operation(Arc::new(MaxTurnsOperation::new(self.max_turns))));
        steps.push(Step::Inference(Arc::new(inference)));

        let machine = StateMachine::new(steps, cancel.clone());
        let (tx, mut rx) = mpsc::unbounded_channel();
        let emit = Emitter::new(tx, cancel);
        let timeout = self.llm.timeout();

        let store = self.store.clone();
        let run = async move {
            let emit = emit;
            match tokio::time::timeout(timeout, machine.run(&*store, "haunted-diary", &emit)).await {
                Ok(res) => res,
                Err(_) => Err(anyhow::anyhow!("diary turn timed out")),
            }
        };

        let drain = async move {
            let mut streamed = String::new();
            while let Some(event) = rx.recv().await {
                if let Some(line) = describe_event(&event) {
                    log::log("diary", Kind::Llm, truncate(&line, 220));
                }
                if let AgentEvent::Message(msg) = &event {
                    if msg.role == rmcp::model::Role::Assistant {
                        let chunk = strip_safety_tags(&msg.as_concat_text());
                        if !chunk.is_empty() {
                            if chunk.starts_with(&streamed) {
                                streamed = chunk;
                            } else {
                                streamed.push_str(&chunk);
                            }
                            on_stream(streamed.trim());
                        }
                    }
                }
            }
        };

        let (res, ()) = tokio::join!(run, drain);
        let session = res?;
        let text = session
            .conversation
            .messages()
            .iter()
            .rev()
            .find(|m| m.role == rmcp::model::Role::Assistant && !m.as_concat_text().trim().is_empty())
            .map(|m| strip_safety_tags(&m.as_concat_text()))
            .unwrap_or_default();
        Ok(text)
    }
}

// ---------------------------------------------------------------------------
// Parsing & formatting helpers (unit-tested below)
// ---------------------------------------------------------------------------

/// Parses `pages:[{raw:"..."}, ...]` (or `pages:["...", ...]`) out of an RCON
/// `data get entity <player> SelectedItem` SNBT string.
pub fn parse_snbt_book_pages(snbt: &str) -> Vec<String> {
    let Some(pages_pos) = snbt.find("pages:") else {
        return Vec::new();
    };
    let rest = &snbt[pages_pos + "pages:".len()..];
    let Some(open) = rest.find('[') else {
        return Vec::new();
    };
    let bytes = rest.as_bytes();
    let mut i = open + 1;
    let mut pages = Vec::new();
    let mut depth = 1usize;

    while i < bytes.len() && depth > 0 {
        match bytes[i] {
            b'[' => {
                depth += 1;
                i += 1;
            }
            b']' => {
                depth -= 1;
                i += 1;
            }
            b'"' | b'\'' => {
                // Check if this string is the value of a `raw:` field or a bare list entry.
                let prefix = rest[..i].trim_end();
                let is_raw = prefix.ends_with("raw:")
                    || prefix.ends_with('[')
                    || prefix.ends_with(',');
                let (decoded, next) = read_snbt_string(rest, i);
                i = next;
                if is_raw {
                    pages.push(decoded);
                }
            }
            _ => i += 1,
        }
    }
    pages
}

fn read_snbt_string(s: &str, start: usize) -> (String, usize) {
    let quote = s.as_bytes()[start];
    let mut out = String::new();
    let mut chars = s[start + 1..].char_indices();
    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else if ch as u32 == quote as u32 {
            return (out, start + 1 + idx + ch.len_utf8());
        } else {
            out.push(ch);
        }
    }
    (out, s.len())
}

/// Extracts what the player just wrote by comparing the new pages against `prev`.
pub fn extract_new_diary_writing(prev: &[String], current: &[String]) -> String {
    let mut additions = Vec::new();
    for (idx, page) in current.iter().enumerate() {
        let old = prev.get(idx).map(String::as_str).unwrap_or("");
        if page == old {
            continue;
        }
        let cleaned = if let Some(rest) = page.strip_prefix(old) {
            rest.trim()
        } else if let Some(rest) = page.strip_prefix("Write on this page and click Done...") {
            rest.trim()
        } else {
            page.trim()
        };
        if !cleaned.is_empty() {
            additions.push(cleaned.to_string());
        }
    }
    additions.join("\n").trim().to_string()
}

/// Splits diary prose into visually comfortable Minecraft book pages.
pub fn paginate_book_text(text: &str) -> Vec<String> {
    let mut pages = Vec::new();
    let mut current = String::new();
    for word in text.split_inclusive(|c: char| c.is_whitespace()) {
        if current.chars().count() + word.chars().count() > BOOK_PAGE_CHARS && !current.is_empty() {
            pages.push(std::mem::take(&mut current).trim_end().to_string());
        }
        current.push_str(word);
    }
    if !current.trim().is_empty() {
        pages.push(current);
    }
    if pages.is_empty() {
        pages.push(String::new());
    }
    pages
}

/// Wraps a reply onto 4 wooden sign lines (~15 chars per line).
pub fn wrap_sign_lines(text: &str) -> [String; 4] {
    let mut lines = [String::new(), String::new(), String::new(), String::new()];
    let mut row = 0usize;
    for word in text.split_whitespace() {
        if row >= 4 {
            break;
        }
        let needed = if lines[row].is_empty() {
            word.chars().count()
        } else {
            lines[row].chars().count() + 1 + word.chars().count()
        };
        if needed <= 15 {
            if !lines[row].is_empty() {
                lines[row].push(' ');
            }
            lines[row].push_str(word);
        } else if lines[row].is_empty() {
            lines[row] = word.chars().take(15).collect();
            row += 1;
        } else {
            row += 1;
            if row < 4 {
                lines[row] = word.chars().take(15).collect();
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_1_21_writable_book_snbt() {
        let snbt = r#"benthecarman has the following entity data: {components: {"minecraft:custom_name": '"Tom\'s Diary"', "minecraft:writable_book_content": {pages: [{raw: "Hello diary!\nWho are you?"}, {raw: "Page \"two\""}]}}, count: 1, id: "minecraft:writable_book"}"#;
        let pages = parse_snbt_book_pages(snbt);
        assert_eq!(pages, vec!["Hello diary!\nWho are you?", "Page \"two\""]);
    }

    #[test]
    fn extracts_only_newly_written_text() {
        let prev = vec!["~ Hello, Ben.\n\n".to_string()];
        let curr = vec!["~ Hello, Ben.\n\nWhat is the price of bitcoin?".to_string()];
        assert_eq!(
            extract_new_diary_writing(&prev, &curr),
            "What is the price of bitcoin?"
        );
    }

    #[test]
    fn wraps_text_into_four_sign_lines() {
        let lines = wrap_sign_lines("Bitcoin is at block 900000 and Austin is sunny");
        assert!(lines.iter().all(|l| l.chars().count() <= 15));
        assert!(!lines[0].is_empty());
    }

    #[test]
    fn classifies_ticker_job_god_and_oracle_signs() {
        let workers = vec!["Haley".to_string(), "Jasper".to_string()];
        assert_eq!(classify_sign("btc", &workers), SignCommand::Ticker(TickerKind::Bitcoin));
        assert_eq!(
            classify_sign("weather Austin, TX", &workers),
            SignCommand::Ticker(TickerKind::Weather("Austin, TX".into()))
        );
        assert_eq!(classify_sign("bots", &workers), SignCommand::Ticker(TickerKind::Bots));
        assert_eq!(
            classify_sign("Haley chop 8 logs", &workers),
            SignCommand::Job {
                target: "Haley".into(),
                task: "chop 8 logs".into()
            }
        );
        assert_eq!(
            classify_sign("Zeus make it rain", &workers),
            SignCommand::God {
                command: "make it rain".into()
            }
        );
        assert_eq!(
            classify_sign("How deep is bedrock?", &workers),
            SignCommand::Oracle {
                question: "How deep is bedrock?".into()
            }
        );
    }
}
