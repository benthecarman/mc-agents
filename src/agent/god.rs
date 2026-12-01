//! The god bot: it joins like any bot but does not live in the world. It
//! runs the world through the server console: weather, time of day,
//! lightning, teleports and gifts.
//!
//! It acts when a player or bot says its name in chat, and now and then on a
//! whim (`limits.god_whim_secs`). Every power is a fixed command template
//! with checked arguments: player names must be online players, and items
//! and numbers are validated. The model never writes a console command.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

use super::BotEvent;
use crate::{
    body::Body,
    brain::{
        describe_event,
        tools::{object_schema, OiKitTools, ToolDef, ToolSet},
        truncate, Llm, Tier, Turn,
    },
    config::{BotConfig, Config, Role},
    console::Console,
    log::{self, Kind},
    status,
};

const HOSTILE: &[&str] = &[
    "zombie", "husk", "drowned", "zombie_villager", "skeleton", "stray", "bogged", "creeper", "spider",
    "cave_spider", "witch", "slime", "magma_cube", "phantom", "enderman", "silverfish", "blaze", "ghast",
    "wither_skeleton", "piglin_brute", "pillager", "vindicator", "evoker", "ravager", "vex", "guardian",
    "breeze", "zombified_piglin", "hoglin", "zoglin", "shulker", "endermite",
];

const PEACEFUL: &[&str] = &[
    "pig", "cow", "sheep", "chicken", "horse", "donkey", "mule", "rabbit", "wolf", "cat", "fox", "goat",
    "llama", "panda", "parrot", "bee", "frog", "turtle", "axolotl", "camel", "armadillo", "sniffer",
    "villager", "iron_golem", "snow_golem", "allay", "polar_bear", "ocelot", "mooshroom", "squid",
    "glow_squid", "dolphin", "cod", "salmon", "bat", "strider", "piglin", "trader_llama", "wandering_trader",
];

/// A mob Zeus may summon or strike down. Never a player, and no bosses
/// that would wreck the world.
fn mob(name: &str) -> Result<String, String> {
    let name = name.trim().trim_start_matches("minecraft:").to_lowercase().replace(' ', "_");
    if HOSTILE.contains(&name.as_str()) || PEACEFUL.contains(&name.as_str()) {
        Ok(name)
    } else {
        Err(format!("'{name}' is not a mob you may use; try e.g. zombie, creeper, skeleton, cow, wolf"))
    }
}

/// A race between the mortals, judged from the status board.
struct Challenge {
    item: String,
    count: i32,
    reward: String,
    reward_count: i64,
    deadline: Instant,
    /// What each bot held when it started, so only new items count.
    baseline: HashMap<String, i32>,
}

type Arena = Arc<Mutex<Option<Challenge>>>;

/// A voice/external prayer routed straight into Zeus's `oi-kit` turn loop.
pub struct VoicePrayer {
    pub from: String,
    pub text: String,
    pub reply: oneshot::Sender<anyhow::Result<String>>,
}

static GOD_VOICE_TX: OnceLock<mpsc::UnboundedSender<VoicePrayer>> = OnceLock::new();

/// Sends a spoken command directly to Zeus and awaits Zeus's reply text.
pub async fn ask_god(from: String, text: String) -> anyhow::Result<String> {
    let tx = GOD_VOICE_TX
        .get()
        .ok_or_else(|| anyhow::anyhow!("Zeus is not connected yet"))?;
    let (reply_tx, reply_rx) = oneshot::channel();
    tx.send(VoicePrayer {
        from,
        text,
        reply: reply_tx,
    })
    .map_err(|_| anyhow::anyhow!("Zeus loop stopped"))?;
    reply_rx
        .await
        .map_err(|_| anyhow::anyhow!("Zeus dropped the voice prayer"))?
}

/// Formats the `/give` command that hands a player the enchanted diary Book & Quill.
pub fn give_diary_command(player: &str, diary_name: &str) -> String {
    let welcome = "Write on this page and click Done...\\n";
    format!(
        "give {player} minecraft:writable_book[\
         minecraft:custom_name={{text:{},color:\"dark_purple\",italic:false}},\
         minecraft:writable_book_content={{pages:[{{raw:\"{welcome}\"}}]}}]",
        json!(diary_name)
    )
}

pub async fn run(
    body: Body,
    bot: BotConfig,
    config: Config,
    events: mpsc::UnboundedSender<BotEvent>,
    mut rx: mpsc::UnboundedReceiver<BotEvent>,
) {
    let name = bot.name.clone();
    let mcp_ext = crate::brain::mcp::source_for(&name, &name, Role::God, false);
    let llm = match Llm::from_config(&config.llm) {
        Ok(llm) => llm
            .with_models(bot.fast_model.as_deref(), bot.strong_model.as_deref())
            .with_timeout(Duration::from_secs(config.limits.turn_timeout_secs))
            .with_extensions(mcp_ext),
        Err(e) => {
            log::log(&name, Kind::Fail, format!("god failed to start: {e:#}"));
            return;
        }
    };
    let console = match Console::from_env() {
        Ok(c) => Some(Arc::new(c)),
        Err(_) => {
            log::log(&name, Kind::Fail, "MC_CONSOLE is not set, so the god has no powers");
            None
        }
    };
    let (voice_tx, mut voice_rx) = mpsc::unbounded_channel::<VoicePrayer>();
    let _ = GOD_VOICE_TX.set(voice_tx);
    let mortals: Vec<String> = config.bots.iter().filter(|b| b.role == Role::Worker).map(|b| b.name.clone()).collect();
    let arena: Arena = Default::default();
    let tools = console.as_ref().map(|c| {
        powers(
            &body,
            c.clone(),
            llm.clone(),
            arena.clone(),
            mortals.clone(),
            config.diary.name.clone(),
        )
    });
    let mut thinking = false;
    // Prayers that came in while the god was thinking, oldest first.
    let mut waiting: std::collections::VecDeque<(String, Option<oneshot::Sender<anyhow::Result<String>>>)> =
        Default::default();
    let mut active_voice_reply: Option<oneshot::Sender<anyhow::Result<String>>> = None;
    let mut active_said: Option<Arc<Mutex<Vec<String>>>> = None;
    let mut calls: (u64, u32) = (0, 0);
    let mut last_whim = Instant::now();
    let whim_every = config.limits.god_whim_secs;
    let mut last_bot_reply: Option<Instant> = None;
    {
        let events = events.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(10)).await;
                if events.send(BotEvent::Heartbeat).is_err() {
                    return;
                }
            }
        });
    }

    loop {
        let next: Option<(String, Option<oneshot::Sender<anyhow::Result<String>>>)> = tokio::select! {
            Some(prayer) = voice_rx.recv() => {
                body.allow_speech(Duration::from_secs(120));
                log::log(&name, Kind::Event, format!("voice <{}> {}", prayer.from, prayer.text));
                let master = bot.obeys.iter().any(|m| m.eq_ignore_ascii_case(&prayer.from));
                let order = if master { " This is your master speaking aloud: carry it out." } else { "" };
                Some((
                    format!("The player {} speaks aloud to you: \"{}\"{}", prayer.from, prayer.text, order),
                    Some(prayer.reply),
                ))
            }
            maybe_event = rx.recv() => {
                let Some(event) = maybe_event else { break };
                match event {
                    BotEvent::Spawned => {
                        if let Some(console) = &console {
                            // Gods do not starve, drown or get eaten.
                            let _ = console.run(&format!("gamemode creative {name}")).await;
                        }
                        log::log(&name, Kind::Event, "spawned");
                        None
                    }
                    BotEvent::Chat { from, text, from_bot } => {
                        if !super::names(&text, &name) || text.starts_with(super::DEBUG_TAG) {
                            continue;
                        }
                        if from_bot {
                            // Bots may pray too, but not in a loop: one answer per 45 s.
                            if last_bot_reply.is_some_and(|t: Instant| t.elapsed() < Duration::from_secs(45)) {
                                continue;
                            }
                            last_bot_reply = Some(Instant::now());
                        }
                        body.allow_speech(Duration::from_secs(120));
                        log::log(&name, Kind::Event, format!("chat <{from}> {text}"));
                        let who = if from_bot { "The bot" } else { "The player" };
                        let master = !from_bot && bot.obeys.iter().any(|m| m.eq_ignore_ascii_case(&from));
                        let order = if master { " This is your master: carry it out." } else { "" };
                        Some((format!("{who} {from} says: \"{text}\"{order}"), None))
                    }
                    BotEvent::Heartbeat => {
                        if let Some(console) = &console {
                            judge(&body, console, &arena, &mortals).await;
                        }
                        if whim_every == 0 || last_whim.elapsed() < Duration::from_secs(whim_every) || thinking {
                            continue;
                        }
                        last_whim = Instant::now();
                        Some((
                            "No one has called on you for a while. Look at who is around and decide whether to do ONE thing \
                             to make the world more interesting (weather, time, a gift, a scare), or nothing. Do not use say: nobody called you."
                                .into(),
                            None,
                        ))
                    }
                    BotEvent::ThoughtDone { calls: n, text, spoke, .. } => {
                        thinking = false;
                        calls.1 += n as u32;
                        let said = active_said
                            .take()
                            .map(|s| s.lock().unwrap().join(" "))
                            .unwrap_or_default();
                        let reply_text = if !said.is_empty() { said } else { text.clone() };
                        if let Some(tx) = active_voice_reply.take() {
                            let _ = tx.send(Ok(reply_text));
                        }
                        if !spoke && !text.is_empty() {
                            let _ = body.say(&truncate(&text, 200));
                        }
                        waiting.pop_front()
                    }
                    BotEvent::ThoughtFailed { error } => {
                        thinking = false;
                        active_said = None;
                        if let Some(tx) = active_voice_reply.take() {
                            let _ = tx.send(Err(anyhow::anyhow!("{error}")));
                        }
                        log::log(&name, Kind::Fail, format!("thinking failed: {error}"));
                        waiting.pop_front()
                    }
                    _ => None,
                }
            }
        };
        let Some((prompt, voice_reply)) = next else { continue };
        let Some(tools) = &tools else {
            body.allow_speech(Duration::from_secs(5));
            let _ = body.say("I have no power here. (Set MC_CONSOLE.)");
            if let Some(tx) = voice_reply {
                let _ = tx.send(Err(anyhow::anyhow!("MC_CONSOLE is not set")));
            }
            continue;
        };
        if thinking {
            if waiting.len() < 5 {
                waiting.push_back((prompt, voice_reply));
            } else if let Some(tx) = voice_reply {
                let _ = tx.send(Err(anyhow::anyhow!("Zeus is overwhelmed with prayers")));
            }
            continue;
        }
        let day = body.time().day();
        if calls.0 != day {
            calls = (day, 0);
        }
        if calls.1 >= config.limits.llm_calls_per_day {
            log::log(&name, Kind::Llm, "daily model-call budget spent");
            if let Some(tx) = voice_reply {
                let _ = tx.send(Err(anyhow::anyhow!("Zeus's daily model-call budget is spent")));
            }
            continue;
        }
        thinking = true;
        active_voice_reply = voice_reply;
        let said_buf = Arc::new(Mutex::new(Vec::new()));
        active_said = Some(said_buf.clone());
        think(&llm, &body, &bot, &config, tools.clone(), prompt, events.clone(), said_buf);
    }
}

fn think(
    llm: &Llm,
    body: &Body,
    bot: &BotConfig,
    config: &Config,
    tools: Arc<ToolSet>,
    prompt: String,
    events: mpsc::UnboundedSender<BotEvent>,
    said_buf: Arc<Mutex<Vec<String>>>,
) {
    let spoke = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let spoke = spoke.clone();
        tools.set_observer(Arc::new(move |name, args, result| {
            if name == "say" && result.is_ok() {
                spoke.store(true, std::sync::atomic::Ordering::SeqCst);
                if let Some(t) = args["text"].as_str() {
                    said_buf.lock().unwrap().push(t.to_string());
                }
            }
        }));
    }
    let mortals: Vec<String> = config
        .bots
        .iter()
        .filter(|b| b.role == Role::Worker)
        .map(|b| format!("{} ({}; risk appetite {:.1})", b.name, b.personality, b.risk_appetite))
        .collect();
    let system = format!(
        "You are {name}, the god of this Minecraft world. Personality: {personality}\n\
         You do not live in the world; you rule it with your powers: set_weather, set_time, smite (lightning), \
         teleport, give, give_diary (bestows the enchanted Book & Quill that writes back), build_structure \
         (conjures ANY new custom Minecraft structure directly in front of a player), edit_structure \
         (modifies, resizes, adds to, or restyles the player's last built structure in place — use this for \
         follow-ups like 'make it bigger', 'add a moat', 'give it a purple roof'), spawn_mob, kill_mobs (never players), \
         start_challenge (a race between the bots that you judge automatically). players lists who is online and where. \
         You also have external MCP oracle tools (such as real-world weather, Bitcoin stats, or web lookup) — use them when asked \
         about the outside world (for example, fetch a city's weather and then call set_weather to match it!). \
         say speaks in chat (under 25 words, in character).\n\
         The bots here are mortals with their own memories: {mortals}. They save memory only by sleeping at night \
         and lose unsaved memory when they die, so night and lightning are high stakes for them.\n\
         {masters}\
         Rules: do what other players ask when it is reasonable. Use at most 3 powers per turn (including MCP lookups). Unless your master \
         orders it, smite only someone who asked for it, insulted you, or truly deserves it, and say why. \
         During a challenge you never hand out prizes yourself: the judge checks inventories and pays the winner. \
         Always say what you did.",
        name = bot.name,
        personality = if bot.personality.is_empty() { "Grand, theatrical, fair." } else { &bot.personality },
        mortals = if mortals.is_empty() { "none".into() } else { mortals.join("; ") },
        masters = if bot.obeys.is_empty() {
            String::new()
        } else {
            format!(
                "You serve {}. Whatever they command, you do at once, using your powers, smiting included. \
                 You may grumble or add flourish in character, but you never refuse them or water it down.\n",
                bot.obeys.join(" and ")
            )
        },
    );
    let time = body.time();
    let user = format!("Time: {} ({}).\n\n{prompt}", time.describe(), time.phase());
    let turn = Turn {
        system,
        user,
        tools: Arc::new(OiKitTools::all(tools)),
        tier: Tier::Fast,
        max_inferences: config.limits.inferences_per_turn,
        stop_when: None,
    };
    log::log(&bot.name, Kind::Think, truncate(&prompt, 160));
    let llm = llm.clone();
    let name = bot.name.clone();
    tokio::spawn(async move {
        let log_name = name.clone();
        let outcome = llm
            .run_turn(turn, move |e| {
                if let Some(line) = describe_event(e) {
                    log::log(&log_name, Kind::Llm, truncate(&line, 220));
                }
            })
            .await;
        let event = match outcome {
            Ok(o) => BotEvent::ThoughtDone {
                decision: Default::default(),
                spoke: spoke.load(std::sync::atomic::Ordering::SeqCst),
                text: o.text.clone(),
                tier: Tier::Fast,
                calls: o.model_calls(),
                chat: true,
            },
            Err(e) => BotEvent::ThoughtFailed { error: format!("{e:#}") },
        };
        let _ = events.send(event);
    });
}

/// The god's tools. Each one fills a fixed command template.
fn powers(
    body: &Body,
    console: Arc<Console>,
    llm: Llm,
    arena: Arena,
    mortals: Vec<String>,
    diary_name: String,
) -> Arc<ToolSet> {
    let set = ToolSet::new();
    macro_rules! power {
        ($name:expr, $desc:expr, $schema:expr, |$b:ident, $a:ident| $make:expr) => {{
            let (body, console) = (body.clone(), console.clone());
            set.register(ToolDef::new($name, $desc, $schema, move |$a: Value| {
                let ($b, console) = (body.clone(), console.clone());
                async move {
                    let (command, done): (String, String) = $make?;
                    log::log(&$b.name, Kind::Tool, format!("/{command}"));
                    let reply = console.run(&command).await.map_err(|e| format!("the console failed: {e:#}"))?;
                    Ok(if reply.is_empty() { done } else { format!("{done} ({})", truncate(&reply, 120)) })
                }
            }));
        }};
    }

    {
        let body = body.clone();
        set.register(ToolDef::new(
            "say",
            "Speak in chat.",
            object_schema(&[("text", "string", "what to say, under 20 words")]),
            move |a| {
                let body = body.clone();
                async move { body.say(a["text"].as_str().unwrap_or_default()) }
            },
        ));
    }
    {
        let body = body.clone();
        set.register(ToolDef::new(
            "players",
            "Who is online, and where the ones the bots can see are.",
            object_schema(&[]),
            move |_| {
                let body = body.clone();
                async move {
                    let online = online(&body);
                    let seen = body.where_is("").unwrap_or_else(|_| "[]".into());
                    Ok(json!({"online": online, "positions": serde_json::from_str::<Value>(&seen).unwrap_or_default()}).to_string())
                }
            },
        ));
    }
    power!(
        "set_weather",
        "Change the weather.",
        json!({"type": "object", "properties": {"weather": {"type": "string", "enum": ["clear", "rain", "thunder"]}}, "required": ["weather"]}),
        |_b, a| {
            let weather = a["weather"].as_str().unwrap_or_default();
            match weather {
                "clear" | "rain" | "thunder" => Ok::<_, String>((format!("weather {weather}"), format!("the weather is now {weather}"))),
                other => Err(format!("unknown weather '{other}'; use clear, rain or thunder")),
            }
        }
    );
    power!(
        "set_time",
        "Set the time of day: day, noon, night, midnight, or a tick from 0 to 23999 (12500 is dusk).",
        object_schema(&[("time", "string", "day, noon, night, midnight, or a number")]),
        |_b, a| {
            let time = a["time"].as_str().map(str::to_string).or_else(|| a["time"].as_i64().map(|n| n.to_string())).unwrap_or_default();
            let valid = matches!(time.as_str(), "day" | "noon" | "night" | "midnight")
                || time.parse::<u32>().is_ok_and(|n| n < 24000);
            if valid {
                Ok::<_, String>((format!("time set {time}"), format!("the time is now {time}")))
            } else {
                Err(format!("bad time '{time}'"))
            }
        }
    );
    power!(
        "smite",
        "Strike a player with lightning.",
        object_schema(&[("player", "string", "online player name")]),
        |b, a| {
            let player = online_player(&b, a["player"].as_str().unwrap_or_default())?;
            Ok::<_, String>((
                format!("execute at {player} run summon minecraft:lightning_bolt ~ ~ ~"),
                format!("smote {player}"),
            ))
        }
    );
    power!(
        "teleport",
        "Teleport a player to another player, or to coordinates \"x y z\".",
        object_schema(&[
            ("player", "string", "online player to move"),
            ("to", "string", "an online player's name, or \"x y z\""),
        ]),
        |b, a| {
            let player = online_player(&b, a["player"].as_str().unwrap_or_default())?;
            let to = a["to"].as_str().unwrap_or_default().trim().to_string();
            let coords: Vec<i64> = to.split_whitespace().filter_map(|n| n.parse().ok()).collect();
            let target = if coords.len() == 3 && to.split_whitespace().count() == 3 {
                if coords.iter().any(|c| c.abs() > 29_999_984) || !(-64..=320).contains(&coords[1]) {
                    return Err("coordinates out of range".into());
                }
                format!("{} {} {}", coords[0], coords[1], coords[2])
            } else {
                online_player(&b, &to)?
            };
            Ok::<_, String>((format!("tp {player} {target}"), format!("teleported {player} to {target}")))
        }
    );
    power!(
        "give",
        "Give a player items.",
        object_schema(&[
            ("player", "string", "online player name"),
            ("item", "string", "item id, e.g. bread, white_bed, iron_pickaxe"),
            ("count", "integer", "1-64"),
        ]),
        |b, a| {
            let player = online_player(&b, a["player"].as_str().unwrap_or_default())?;
            let item = a["item"].as_str().unwrap_or_default().trim().trim_start_matches("minecraft:").to_string();
            if item.is_empty() || item.len() > 40 || !item.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
                return Err(format!("'{item}' is not an item id"));
            }
            let count = a["count"].as_i64().unwrap_or(1).clamp(1, 64);
            Ok::<_, String>((format!("give {player} minecraft:{item} {count}"), format!("gave {player} {count} {item}")))
        }
    );
    {
        let (body, console, diary_name) = (body.clone(), console.clone(), diary_name.clone());
        set.register(ToolDef::new(
            "give_diary",
            "Bestow the enchanted haunted diary (Book & Quill that writes back when written in) upon a player.",
            object_schema(&[("player", "string", "online player")]),
            move |a| {
                let (body, console, diary_name) = (body.clone(), console.clone(), diary_name.clone());
                async move {
                    let player = online_player(&body, a["player"].as_str().unwrap_or_default())?;
                    crate::diary::watch_player(&player);
                    let command = give_diary_command(&player, &diary_name);
                    log::log(&body.name, Kind::Tool, format!("/{command}"));
                    let reply = console
                        .run(&command)
                        .await
                        .map_err(|e| format!("the console failed: {e:#}"))?;
                    let done = format!("bestowed '{diary_name}' upon {player}");
                    Ok(if reply.is_empty() {
                        done
                    } else {
                        format!("{done} ({})", truncate(&reply, 120))
                    })
                }
            },
        ));
    }
    {
        let (body, console, llm) = (body.clone(), console.clone(), llm.clone());
        set.register(ToolDef::new(
            "build_structure",
            "Conjure ANY custom Minecraft structure (castle, wizard tower, lighthouse, pirate ship, temple, statue, \
             cottage, bridge, etc.) directly in front of where a player is looking, designed via oi-kit FinalOutputOperation.",
            object_schema(&[
                ("player", "string", "online player to build in front of"),
                (
                    "description",
                    "string",
                    "what to build, including style/materials/details from the player's request",
                ),
            ]),
            move |a| {
                let (body, console, llm) = (body.clone(), console.clone(), llm.clone());
                async move {
                    let player = online_player(&body, a["player"].as_str().unwrap_or_default())?;
                    let desc = a["description"].as_str().unwrap_or("").trim().to_string();
                    if desc.is_empty() {
                        return Err("description must not be empty".into());
                    }
                    let fallback_pos = {
                        let p = body.position();
                        Some((p.x, p.y, p.z))
                    };
                    log::log(&body.name, Kind::Tool, format!("build_structure for {player}: {desc}"));
                    let res = crate::architect::design_and_build(&llm, console.clone(), &player, &desc, fallback_pos)
                        .await
                        .map_err(|e| format!("could not build structure: {e:#}"));
                    body.allow_speech(Duration::from_secs(120));
                    res
                }
            },
        ));
    }
    {
        let (body, console, llm) = (body.clone(), console.clone(), llm.clone());
        set.register(ToolDef::new(
            "edit_structure",
            "Modify, resize, add to, or restyle the last structure you built for a player at the exact same spot \
             (e.g. 'make it bigger', 'add a moat and lanterns', 'swap the roof to purple stained glass').",
            object_schema(&[
                ("player", "string", "online player whose last build to modify"),
                (
                    "instructions",
                    "string",
                    "what to change, add, resize, or restyle on the previous build",
                ),
            ]),
            move |a| {
                let (body, console, llm) = (body.clone(), console.clone(), llm.clone());
                async move {
                    let player = online_player(&body, a["player"].as_str().unwrap_or_default())?;
                    let instructions = a["instructions"].as_str().unwrap_or("").trim().to_string();
                    if instructions.is_empty() {
                        return Err("instructions must not be empty".into());
                    }
                    log::log(
                        &body.name,
                        Kind::Tool,
                        format!("edit_structure for {player}: {instructions}"),
                    );
                    let res = crate::architect::edit_last_build(&llm, console.clone(), &player, &instructions)
                        .await
                        .map_err(|e| format!("could not edit structure: {e:#}"));
                    body.allow_speech(Duration::from_secs(120));
                    res
                }
            },
        ));
    }
    {
        let (body, console) = (body.clone(), console.clone());
        set.register(ToolDef::new(
            "spawn_mob",
            "Summon mobs next to a player: a monster to scare them, or an animal as a gift.",
            object_schema(&[
                ("mob", "string", "mob id, e.g. zombie, creeper, skeleton, spider, cow, wolf, horse"),
                ("near", "string", "online player to spawn them next to"),
                ("count", "integer", "1-10"),
            ]),
            move |a| {
                let (body, console) = (body.clone(), console.clone());
                async move {
                    let mob = mob(a["mob"].as_str().unwrap_or_default())?;
                    let near = online_player(&body, a["near"].as_str().unwrap_or_default())?;
                    let count = a["count"].as_i64().unwrap_or(1).clamp(1, 10);
                    // A few blocks away, so the player sees it arrive.
                    let command = format!("execute at {near} run summon minecraft:{mob} ~2 ~ ~2");
                    log::log(&body.name, Kind::Tool, format!("/{command} x{count}"));
                    for _ in 0..count {
                        console.run(&command).await.map_err(|e| format!("the console failed: {e:#}"))?;
                    }
                    Ok(format!("summoned {count} {mob} next to {near}"))
                }
            },
        ));
    }
    {
        let (body, console) = (body.clone(), console.clone());
        set.register(ToolDef::new(
            "kill_mobs",
            "Strike down mobs around a player: one kind, or every hostile mob. Never hits players.",
            object_schema(&[
                ("mob", "string", "a mob id such as zombie, or \"hostile\" for every monster"),
                ("near", "string", "online player at the centre"),
                ("radius", "integer", "blocks, 1-64"),
            ]),
            move |a| {
                let (body, console) = (body.clone(), console.clone());
                async move {
                    let near = online_player(&body, a["near"].as_str().unwrap_or_default())?;
                    let radius = a["radius"].as_i64().unwrap_or(32).clamp(1, 64);
                    let wanted = a["mob"].as_str().unwrap_or("hostile").trim().to_lowercase();
                    let kinds: Vec<String> = if matches!(wanted.as_str(), "hostile" | "hostiles" | "monsters" | "all") {
                        HOSTILE.iter().map(|m| m.to_string()).collect()
                    } else {
                        vec![mob(&wanted)?]
                    };
                    log::log(&body.name, Kind::Tool, format!("kill {wanted} within {radius} of {near}"));
                    for kind in &kinds {
                        let command = format!("execute at {near} run kill @e[type=minecraft:{kind},distance=..{radius}]");
                        console.run(&command).await.map_err(|e| format!("the console failed: {e:#}"))?;
                    }
                    Ok(format!("struck down every {wanted} within {radius} blocks of {near}"))
                }
            },
        ));
    }
    {
        let body = body.clone();
        set.register(ToolDef::new(
            "start_challenge",
            "Start a race between the mortal bots: the first to collect `count` of `item` wins `reward`. \
             Pick something they can gather in a few minutes, e.g. 8 log (any log), 16 cobblestone, 10 dirt, 3 wheat_seeds.",
            json!({"type": "object", "properties": {
                "item": {"type": "string", "description": "item id; log, planks and wool match every kind"},
                "count": {"type": "integer", "description": "1-64"},
                "reward": {"type": "string", "description": "item id for the prize, e.g. diamond"},
                "reward_count": {"type": "integer", "description": "1-64"},
                "minutes": {"type": "integer", "description": "time limit, 1-10"}
            }, "required": ["item", "count", "reward"]}),
            move |a| {
                let (body, arena, mortals) = (body.clone(), arena.clone(), mortals.clone());
                async move {
                    let id = |v: &Value| {
                        let s = v.as_str().unwrap_or_default().trim().trim_start_matches("minecraft:").to_string();
                        if s.is_empty() || s.len() > 40 || !s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
                            Err(format!("'{s}' is not an item id"))
                        } else {
                            Ok(s)
                        }
                    };
                    let (item, reward) = (id(&a["item"])?, id(&a["reward"])?);
                    let count = a["count"].as_i64().unwrap_or(8).clamp(1, 64) as i32;
                    let reward_count = a["reward_count"].as_i64().unwrap_or(1).clamp(1, 64);
                    let minutes = a["minutes"].as_i64().unwrap_or(5).clamp(1, 10) as u64;
                    let mut arena = arena.lock().unwrap();
                    if let Some(c) = arena.as_ref() {
                        return Err(format!("a challenge is already running: {} {}", c.count, c.item));
                    }
                    let baseline = mortals
                        .iter()
                        .map(|m| (m.clone(), status::get(m).map(|s| status::count_matching(&s.items, &item)).unwrap_or(0)))
                        .collect();
                    *arena = Some(Challenge {
                        item: item.clone(),
                        count,
                        reward: reward.clone(),
                        reward_count,
                        deadline: Instant::now() + Duration::from_secs(minutes * 60),
                        baseline,
                    });
                    drop(arena);
                    let what = item.replace('_', " ");
                    log::log(&body.name, Kind::Plan, format!("challenge: {count} {item} for {reward_count} {reward}, {minutes} min"));
                    body.allow_speech(Duration::from_secs(10));
                    body.say(&format!(
                        "Everyone: a challenge! The first bot to collect {count} {what} wins {reward_count} {}. \
                         Keep them in your inventory. You have {minutes} minutes. Go!",
                        reward.replace('_', " ")
                    ))?;
                    Ok(format!("challenge started and announced; it is judged automatically"))
                }
            },
        ));
    }
    set
}

/// Ends the challenge when a bot has collected enough, or time runs out.
async fn judge(body: &Body, console: &Console, arena: &Arena, mortals: &[String]) {
    let (winner, challenge) = {
        let mut guard = arena.lock().unwrap();
        let Some(c) = guard.as_ref() else { return };
        let winner = mortals
            .iter()
            .map(|m| {
                let held = status::get(m).map(|s| status::count_matching(&s.items, &c.item)).unwrap_or(0);
                (m.clone(), held - c.baseline.get(m).copied().unwrap_or(0))
            })
            .filter(|(_, gained)| *gained >= c.count)
            .max_by_key(|(_, gained)| *gained)
            .map(|(m, _)| m);
        if winner.is_none() && Instant::now() < c.deadline {
            return;
        }
        (winner, guard.take().unwrap())
    };
    let what = challenge.item.replace('_', " ");
    body.allow_speech(Duration::from_secs(10));
    match winner {
        Some(winner) => {
            log::log(&body.name, Kind::Result, format!("challenge won by {winner}"));
            let prize = challenge.reward.replace('_', " ");
            let _ = console.run(&format!("give {winner} minecraft:{} {}", challenge.reward, challenge.reward_count)).await;
            let _ = console.run(&format!("title @a title {{\"text\":\"{winner} wins!\",\"color\":\"gold\"}}")).await;
            let _ = console.run(&format!("title @a subtitle {{\"text\":\"first to {} {what}\"}}", challenge.count)).await;
            let _ = console.run(&format!("execute at {winner} run summon minecraft:firework_rocket ~ ~1 ~")).await;
            let _ = body.say(&format!(
                "Everyone: the challenge is over! {winner} collected {} {what} first and wins {} {prize}. The rest of you may stop.",
                challenge.count, challenge.reward_count
            ));
        }
        None => {
            log::log(&body.name, Kind::Result, "challenge timed out");
            let _ = body.say(&format!("Everyone: time is up! Nobody collected {} {what}. Pathetic. You may stop.", challenge.count));
        }
    }
}

fn online(body: &Body) -> Vec<String> {
    let mut names: Vec<String> = body.client.tab_list().values().map(|p| p.profile.name.clone()).collect();
    names.sort();
    names
}

/// Returns the exact name of an online player, or an error for the model.
fn online_player(body: &Body, name: &str) -> Result<String, String> {
    let name = name.trim().trim_start_matches('@');
    if name.is_empty() || name.len() > 16 || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("'{name}' is not a player name"));
    }
    online(body)
        .into_iter()
        .find(|n| n.eq_ignore_ascii_case(name))
        .ok_or_else(|| format!("no player named {name} is online; online: {}", online(body).join(", ")))
}
