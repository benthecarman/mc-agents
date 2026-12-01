//! Divine Architect: generates arbitrary Minecraft structures from natural
//! language prompts using `oi-kit`'s `FinalOutputOperation` (JSON-Schema
//! validated structured output) and materializes them live in front of a player.
//!
//! Pipeline:
//! ```text
//! ExitOnErrorOperation -> FinalOutputOperation (3D blueprint schema) -> MaxTurnsOperation -> InferenceRunner
//! ```

use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use oi_kit_agent::{
    events::AgentEvent,
    exit_on_error::ExitOnErrorOperation,
    final_output::{FinalOutputOperation, FinalOutputSchemaSource, FinalOutputTool},
    inference::{InferenceEffect, InferenceRequestPreparer, InferenceRunner, PreparedInferenceRequest},
    machine::{EffectHandler, MachineSession, SessionLoader, StateMachine, Step},
    max_turns::MaxTurnsOperation,
    operation::{ConversationEffect, Emitter, InferenceInput, MachineEffect},
};
use oi_kit_provider_types::conversation::{
    message::Message, token_usage::ProviderUsage, Conversation,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    brain::{describe_event, truncate, Llm, Tier},
    console::Console,
    log::{self, Kind},
};

const MAX_OPS: usize = 160;
const MIN_XZ: i32 = -16;
const MAX_XZ: i32 = 16;
const MIN_Y: i32 = -8;
const MAX_Y: i32 = 28;
const MAX_RADIUS: i32 = 10;

const FORBIDDEN_BLOCKS: &[&str] = &[
    "tnt",
    "lava",
    "fire",
    "soul_fire",
    "bedrock",
    "barrier",
    "command_block",
    "chain_command_block",
    "repeating_command_block",
    "structure_block",
    "structure_void",
    "jigsaw",
    "end_portal",
    "end_portal_frame",
    "end_gateway",
    "nether_portal",
    "spawner",
    "trial_spawner",
    "wither_rose",
    "respawn_anchor",
];

#[derive(Debug, Clone, Deserialize)]
pub struct Blueprint {
    pub name: String,
    pub summary: String,
    /// When editing an existing build: true clears the prior structure (y >= 0)
    /// before rebuilding; false applies ops directly on top of it.
    #[serde(default)]
    pub replace: bool,
    pub ops: Vec<BuildOp>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BuildOp {
    pub op: String,
    pub block: String,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default)]
    pub z: i32,
    #[serde(default)]
    pub x1: i32,
    #[serde(default)]
    pub y1: i32,
    #[serde(default)]
    pub z1: i32,
    #[serde(default)]
    pub x2: i32,
    #[serde(default)]
    pub y2: i32,
    #[serde(default)]
    pub z2: i32,
    #[serde(default)]
    pub cx: i32,
    #[serde(default)]
    pub cy: i32,
    #[serde(default)]
    pub cz: i32,
    #[serde(default)]
    pub radius: i32,
    #[serde(default)]
    pub hollow: bool,
    #[serde(default)]
    pub width: i32,
    #[serde(default)]
    pub height: i32,
    #[serde(default)]
    pub axis: String,
}

fn blueprint_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Short evocative name of the structure, e.g. 'Wizard Tower' or 'Pirate Galleon'"
            },
            "summary": {
                "type": "string",
                "description": "One-sentence description of what was built"
            },
            "replace": {
                "type": "boolean",
                "description": "For follow-up edits only: set true when resizing, reshaping, or rebuilding the whole structure (clears the prior build at y>=0 first); set false when only adding or patching details onto the existing structure."
            },
            "ops": {
                "type": "array",
                "minItems": 4,
                "maxItems": 140,
                "description": "Ordered bottom-to-top list of 3D construction operations relative to anchor (0, 0, 0) where y=0 is ground level.",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": ["fill", "hollow", "outline", "set", "cylinder", "sphere", "arch"],
                            "description": "fill/hollow/outline use x1,y1,z1,x2,y2,z2; set uses x,y,z; cylinder uses cx,cz,y1,y2,radius,hollow; sphere uses cx,cy,cz,radius,hollow; arch uses x,y,z,width,height,axis ('x' or 'z')."
                        },
                        "block": {
                            "type": "string",
                            "description": "Valid Minecraft 1.21 block id without minecraft: prefix (optional blockstate like oak_stairs[facing=north] or lantern[hanging=true]), e.g. stone_bricks, deepslate_bricks, spruce_planks, oak_log, glass, gold_block, amethyst_block, air, lantern, water."
                        },
                        "x": { "type": "integer" },
                        "y": { "type": "integer" },
                        "z": { "type": "integer" },
                        "x1": { "type": "integer" },
                        "y1": { "type": "integer" },
                        "z1": { "type": "integer" },
                        "x2": { "type": "integer" },
                        "y2": { "type": "integer" },
                        "z2": { "type": "integer" },
                        "cx": { "type": "integer" },
                        "cy": { "type": "integer" },
                        "cz": { "type": "integer" },
                        "radius": { "type": "integer" },
                        "hollow": { "type": "boolean" },
                        "width": { "type": "integer" },
                        "height": { "type": "integer" },
                        "axis": { "type": "string" }
                    },
                    "required": ["op", "block"]
                }
            }
        },
        "required": ["name", "summary", "ops"]
    })
}

/// Validates and normalizes a Minecraft block spec (id + optional `[state=val,...]`).
pub fn sanitize_block(raw: &str) -> Result<String> {
    let s = raw.trim().trim_start_matches("minecraft:");
    if s.is_empty() || s.len() > 96 {
        bail!("invalid block '{raw}'");
    }
    let (id, state) = match s.split_once('[') {
        Some((id, rest)) => {
            if !rest.ends_with(']') {
                bail!("malformed blockstate '{raw}'");
            }
            (id, Some(rest.trim_end_matches(']')))
        }
        None => (s, None),
    };
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        bail!("invalid block id '{id}'");
    }
    if FORBIDDEN_BLOCKS.contains(&id) {
        bail!("block '{id}' is forbidden");
    }
    if let Some(st) = state {
        if !st
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '=' | ','))
        {
            bail!("invalid blockstate '{st}'");
        }
        Ok(format!("minecraft:{id}[{st}]"))
    } else {
        Ok(format!("minecraft:{id}"))
    }
}

/// Computes a 3D unit look vector from Minecraft yaw & pitch degrees.
/// Yaw: 0=South(+Z), 90=West(-X), 180=North(-Z), -90/270=East(+X).
/// Pitch: 0=horizontal, +90=straight down(-Y), -90=straight up(+Y).
pub fn look_vector(yaw_deg: f64, pitch_deg: f64) -> (f64, f64, f64) {
    let yr = yaw_deg.to_radians();
    let pr = pitch_deg.to_radians();
    (-yr.sin() * pr.cos(), -pr.sin(), yr.cos() * pr.cos())
}

/// Computes an anchor `(x, y, z)` `distance` blocks directly in front of a player's
/// position and Minecraft yaw angle (used as horizontal fallback when RCON isn't available).
pub fn anchor_in_front(px: f64, py: f64, pz: f64, yaw_deg: f64, distance: f64) -> (i32, i32, i32) {
    let (dx, _, dz) = look_vector(yaw_deg, 0.0);
    (
        (px + dx * distance).round() as i32,
        py.floor() as i32,
        (pz + dz * distance).round() as i32,
    )
}

/// Parses doubles/floats from RCON `data get entity <player> Pos` or `Rotation`.
pub fn parse_snbt_doubles(raw: &str) -> Vec<f64> {
    let Some(open) = raw.find('[') else {
        return Vec::new();
    };
    let Some(close) = raw[open..].find(']') else {
        return Vec::new();
    };
    raw[open + 1..open + close]
        .split(',')
        .filter_map(|part| {
            part.trim()
                .trim_end_matches(['d', 'D', 'f', 'F'])
                .parse::<f64>()
                .ok()
        })
        .collect()
}

/// Queries the player's position and look `(yaw, pitch)` over RCON, falling back to `fallback_pos`.
pub async fn player_pose(
    console: &Console,
    player: &str,
    fallback_pos: Option<(f64, f64, f64)>,
) -> Result<(f64, f64, f64, f64, f64)> {
    if matches!(console, Console::Rcon { .. }) {
        let replies = console
            .run_batch(&[
                format!("data get entity {player} Pos"),
                format!("data get entity {player} Rotation"),
            ])
            .await
            .unwrap_or_default();
        let pos = replies.first().map(|s| parse_snbt_doubles(s)).unwrap_or_default();
        let rot = replies.get(1).map(|s| parse_snbt_doubles(s)).unwrap_or_default();
        if pos.len() >= 3 {
            let yaw = rot.first().copied().unwrap_or(0.0);
            let pitch = rot.get(1).copied().unwrap_or(0.0);
            return Ok((pos[0], pos[1], pos[2], yaw, pitch));
        }
    }
    if let Some((x, y, z)) = fallback_pos {
        return Ok((x, y, z, 0.0, 0.0));
    }
    bail!("could not locate player '{player}' to build in front of them")
}

/// Result of raycasting from the player's eyes and surveying the real terrain around the site.
struct SiteSurvey {
    anchor: (i32, i32, i32),
    anchor_is_water: bool,
    prompt_block: String,
}

fn wants_water_site(description: &str) -> bool {
    let lower = description.to_lowercase();
    [
        "water", "ocean", "sea", "lake", "river", "pond", "ship", "boat", "galleon", "yacht",
        "pirate", "sailboat", "submarine", "dock", "pier", "harbor", "island", "floating",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn is_pass_reply(reply: &str) -> bool {
    reply.contains("Test passed")
}

/// Casts a 3D ray from the player's eyes along `(yaw, pitch)` via batched RCON,
/// finds the exact ground/water surface, samples a 5×5 terrain height & water map
/// (step 4 blocks, `-8..+8`), and optionally snaps onto open water for water builds.
async fn survey_site(
    console: &Console,
    px: f64,
    py: f64,
    pz: f64,
    yaw: f64,
    pitch: f64,
    description: &str,
) -> SiteSurvey {
    let fallback_anchor = anchor_in_front(px, py, pz, yaw, 14.0);
    if !matches!(console, Console::Rcon { .. }) {
        return SiteSurvey {
            anchor: fallback_anchor,
            anchor_is_water: false,
            prompt_block: format!(
                "SITE CONTEXT: anchor (0, 0, 0) is at world ({}, {}, {}), player is at relative ({}, {}, {}).",
                fallback_anchor.0,
                fallback_anchor.1,
                fallback_anchor.2,
                (px.round() as i32) - fallback_anchor.0,
                (py.floor() as i32) - fallback_anchor.1,
                (pz.round() as i32) - fallback_anchor.2,
            ),
        };
    }

    // 1. Cast 3D look ray from eye height (py + 1.62) from distance 6..50 (step 2).
    let (vx, vy, vz) = look_vector(yaw, pitch);
    let eye_y = py + 1.62;
    let ray_points: Vec<(i32, i32, i32)> = (3..=25)
        .map(|s| {
            let d = (s * 2) as f64;
            (
                (px + vx * d).round() as i32,
                ((eye_y + vy * d).floor() as i32).clamp(-60, 310),
                (pz + vz * d).round() as i32,
            )
        })
        .collect();
    let ray_cmds: Vec<String> = ray_points
        .iter()
        .map(|(x, y, z)| format!("execute if block {x} {y} {z} minecraft:air"))
        .collect();
    let ray_replies = console.run_batch(&ray_cmds).await.unwrap_or_default();
    let ray_hit = ray_points
        .iter()
        .zip(ray_replies.iter())
        .find(|(_, rep)| !is_pass_reply(rep))
        .map(|(&pt, _)| pt);

    let (mut ax, hint_y, mut az) = match ray_hit {
        Some((hx, hy, hz)) => (hx, hy, hz),
        None => fallback_anchor,
    };

    // 2. Parallel binary search over a 5×5 grid (step 4 blocks: -8, -4, 0, +4, +8)
    //    around (ax, az) to find exact surface_y and water-vs-land for all 25 columns!
    const OFFSETS: [i32; 5] = [-8, -4, 0, 4, 8];
    let mut coords = Vec::with_capacity(25);
    for &dz in &OFFSETS {
        for &dx in &OFFSETS {
            coords.push((ax + dx, az + dz));
        }
    }
    let mut lo = vec![(hint_y - 24).max(-60); 25];
    let mut hi = vec![(hint_y + 24).min(310); 25];
    for _ in 0..6 {
        let cmds: Vec<String> = coords
            .iter()
            .enumerate()
            .map(|(i, (x, z))| {
                let mid = (lo[i] + hi[i] + 1) / 2;
                format!("execute if block {x} {mid} {z} minecraft:air")
            })
            .collect();
        let Ok(reps) = console.run_batch(&cmds).await else {
            break;
        };
        for (i, rep) in reps.iter().enumerate() {
            let mid = (lo[i] + hi[i] + 1) / 2;
            if is_pass_reply(rep) {
                hi[i] = mid - 1;
            } else {
                lo[i] = mid;
            }
        }
    }
    let water_cmds: Vec<String> = coords
        .iter()
        .enumerate()
        .map(|(i, (x, z))| format!("execute if block {x} {} {z} minecraft:water", lo[i]))
        .collect();
    let water_reps = console.run_batch(&water_cmds).await.unwrap_or_default();
    let is_water: Vec<bool> = water_reps.iter().map(|r| is_pass_reply(r)).collect();

    // Default center is index 12 (dx=0, dz=0)
    let mut center_idx = 12usize;
    let mut ay = lo[center_idx];
    let mut anchor_is_water = is_water.get(center_idx).copied().unwrap_or(false);

    // 3. If the user asked for a water build (ship, boat, dock, island, etc.) and water
    //    is present in the surveyed patch, snap to the most open-water column so a ship
    //    sits cleanly in the real water instead of half on the beach!
    if wants_water_site(description) && is_water.iter().any(|&w| w) {
        let mut best_idx = center_idx;
        let mut best_score = -1i32;
        for row in 0..5 {
            for col in 0..5 {
                let idx = row * 5 + col;
                if !is_water.get(idx).copied().unwrap_or(false) {
                    continue;
                }
                let mut water_neighbors = 0i32;
                for dr in -1i32..=1 {
                    for dc in -1i32..=1 {
                        let nr = row as i32 + dr;
                        let nc = col as i32 + dc;
                        if (0..5).contains(&nr) && (0..5).contains(&nc) {
                            let nidx = (nr * 5 + nc) as usize;
                            if is_water.get(nidx).copied().unwrap_or(false) {
                                water_neighbors += 1;
                            }
                        }
                    }
                }
                // Prefer open water (most water neighbors), tie-break toward center.
                let dist_center = (row as i32 - 2).abs() + (col as i32 - 2).abs();
                let score = water_neighbors * 10 - dist_center;
                if score > best_score {
                    best_score = score;
                    best_idx = idx;
                }
            }
        }
        center_idx = best_idx;
        ax = coords[center_idx].0;
        az = coords[center_idx].1;
        ay = lo[center_idx];
        anchor_is_water = true;
    }

    // Build a crisp, human-readable 5×5 site survey relative to the chosen anchor (ax, ay, az).
    let mut min_rel_y = 0i32;
    let mut max_rel_y = 0i32;
    let mut grid_lines = Vec::new();
    for row in 0..5 {
        let mut cells = Vec::new();
        for col in 0..5 {
            let idx = row * 5 + col;
            let rel_y = lo[idx] - ay;
            min_rel_y = min_rel_y.min(rel_y);
            max_rel_y = max_rel_y.max(rel_y);
            let tag = if is_water.get(idx).copied().unwrap_or(false) {
                "W"
            } else {
                "L"
            };
            let cell = if idx == center_idx {
                format!("[{tag}({rel_y:+})]")
            } else {
                format!(" {tag}({rel_y:+}) ")
            };
            cells.push(cell);
        }
        let dz_rel = coords[row * 5].1 - az;
        grid_lines.push(format!("  z={dz_rel:+3}: {}", cells.join(" ")));
    }

    let rel_px = (px.round() as i32) - ax;
    let rel_py = (py.floor() as i32) - ay;
    let rel_pz = (pz.round() as i32) - az;
    let player_dir = cardinal_from_delta(rel_px, rel_pz);

    let surface_note = if anchor_is_water {
        "WATER (y=0 is the REAL ocean/lake water surface! Do NOT create a fake floating box of water or stone slab. Place ship hulls/keels submerged at y=-2..0 in the existing water, deck at y=1..2, sails/masts above; or for docks/bridges, run wooden/stone pilings down to y=-4.)"
    } else if min_rel_y <= -2 || max_rel_y >= 2 {
        "SLOPED LAND (terrain varies around the anchor — extend foundation walls/pillars down to the lowest surveyed y so nothing floats in mid-air, and clear air inside interiors where higher terrain intrudes.)"
    } else {
        "FLAT LAND (y=0 is solid ground level; put a shallow foundation at y=-2..0 and build upward from y=0.)"
    };

    let prompt_block = format!(
        "SITE SURVEY around anchor (0, 0, 0) = world ({ax}, {ay}, {az}):\n\
         - Player is standing at relative ({rel_px:+}, {rel_py:+}, {rel_pz:+}) — to the {player_dir} of the build. Orient the front entrance / best side facing {player_dir} toward the player!\n\
         - Surface at anchor: {surface_note}\n\
         - Surrounding terrain (5x5 grid, step 4 blocks; W=water, L=land, number=surface Y relative to anchor y=0; range {min_rel_y:+}..{max_rel_y:+}):\n{}",
        grid_lines.join("\n")
    );

    log::log(
        "architect",
        Kind::Info,
        format!(
            "site survey: anchor ({ax}, {ay}, {az}) water={anchor_is_water}, rel_y={min_rel_y}..{max_rel_y}, player_dir={player_dir}"
        ),
    );

    SiteSurvey {
        anchor: (ax, ay, az),
        anchor_is_water,
        prompt_block,
    }
}

fn cardinal_from_delta(dx: i32, dz: i32) -> &'static str {
    let ns = if dz < -2 {
        "NORTH (-Z)"
    } else if dz > 2 {
        "SOUTH (+Z)"
    } else {
        ""
    };
    let ew = if dx < -2 {
        "WEST (-X)"
    } else if dx > 2 {
        "EAST (+X)"
    } else {
        ""
    };
    match (ns.is_empty(), ew.is_empty()) {
        (false, true) => ns,
        (true, false) => ew,
        (false, false) => match (dz < 0, dx < 0) {
            (true, true) => "NORTH-WEST (-X, -Z)",
            (true, false) => "NORTH-EAST (+X, -Z)",
            (false, true) => "SOUTH-WEST (-X, +Z)",
            (false, false) => "SOUTH-EAST (+X, +Z)",
        },
        (true, true) => "CENTER",
    }
}

/// Computes the relative 3D bounding box `(min_x, min_y, min_z, max_x, max_y, max_z)` of a blueprint.
pub fn blueprint_bounds(bp: &Blueprint) -> (i32, i32, i32, i32, i32, i32) {
    let mut min_x = 0;
    let mut min_y = 0;
    let mut min_z = 0;
    let mut max_x = 0;
    let mut max_y = 0;
    let mut max_z = 0;
    let mut include = |x: i32, y: i32, z: i32| {
        let x = x.clamp(MIN_XZ, MAX_XZ);
        let y = y.clamp(MIN_Y, MAX_Y);
        let z = z.clamp(MIN_XZ, MAX_XZ);
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        min_z = min_z.min(z);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        max_z = max_z.max(z);
    };
    for op in &bp.ops {
        match op.op.as_str() {
            "fill" | "hollow" | "outline" => {
                include(op.x1, op.y1, op.z1);
                include(op.x2, op.y2, op.z2);
            }
            "set" => include(op.x, op.y, op.z),
            "cylinder" => {
                let r = op.radius.clamp(1, MAX_RADIUS);
                include(op.cx - r, op.y1, op.cz - r);
                include(op.cx + r, op.y2, op.cz + r);
            }
            "sphere" => {
                let r = op.radius.clamp(1, MAX_RADIUS.min(7));
                include(op.cx - r, op.cy - r, op.cz - r);
                include(op.cx + r, op.cy + r, op.cz + r);
            }
            "arch" => {
                let hw = op.width.clamp(3, 13) / 2;
                let h = op.height.clamp(3, 14);
                if op.axis.eq_ignore_ascii_case("z") {
                    include(op.x, op.y, op.z - hw);
                    include(op.x, op.y + h, op.z + hw);
                } else {
                    include(op.x - hw, op.y, op.z);
                    include(op.x + hw, op.y + h, op.z);
                }
            }
            _ => {}
        }
    }
    (min_x, min_y, min_z, max_x, max_y, max_z)
}

fn union_bounds(
    a: (i32, i32, i32, i32, i32, i32),
    b: (i32, i32, i32, i32, i32, i32),
) -> (i32, i32, i32, i32, i32, i32) {
    (
        a.0.min(b.0),
        a.1.min(b.1),
        a.2.min(b.2),
        a.3.max(b.3),
        a.4.max(b.4),
        a.5.max(b.5),
    )
}

struct LastBuild {
    anchor: (i32, i32, i32),
    bounds: (i32, i32, i32, i32, i32, i32),
    name: String,
    store: Arc<ArchitectStore>,
}

static LAST_BUILDS: LazyLock<Mutex<HashMap<String, LastBuild>>> = LazyLock::new(Default::default);

/// Designs a blueprint using `oi-kit`'s `FinalOutputOperation` and builds it live in front of `player`.
pub async fn design_and_build(
    llm: &Llm,
    console: Arc<Console>,
    player: &str,
    description: &str,
    fallback_pos: Option<(f64, f64, f64)>,
) -> Result<String> {
    let (px, py, pz, yaw, pitch) = player_pose(&console, player, fallback_pos).await?;
    let survey = survey_site(&console, px, py, pz, yaw, pitch, description).await;
    let (ax, ay, az) = survey.anchor;
    let store = Arc::new(ArchitectStore {
        session: Mutex::new(ArchitectSession {
            id: format!("architect-{}", player.to_lowercase()),
            conversation: Conversation::empty(),
        }),
    });

    let prompt = format!(
        "Design a memorable, detailed Minecraft structure for: \"{description}\".\n\n\
         {}\n\n\
         Call `final_output` with the complete blueprint respecting the real terrain above.",
        survey.prompt_block
    );
    let initial_status = if survey.anchor_is_water {
        format!("Zeus is designing on water: {}", truncate(description, 34))
    } else {
        format!("Zeus is designing: {}", truncate(description, 42))
    };

    let (blueprint, total) = run_with_heartbeat(
        console.clone(),
        player,
        initial_status,
        |status_text| {
            let llm = llm.clone();
            let store = store.clone();
            let console = console.clone();
            let player = player.to_string();
            async move {
                let blueprint = run_architect_turn(&llm, &store, prompt).await?;
                let total = materialize(
                    &console,
                    &blueprint,
                    ax,
                    ay,
                    az,
                    None,
                    &player,
                    status_text,
                )
                .await?;
                Ok((blueprint, total))
            }
        },
    )
    .await?;

    let bounds = blueprint_bounds(&blueprint);
    LAST_BUILDS.lock().unwrap().insert(
        player.to_lowercase(),
        LastBuild {
            anchor: (ax, ay, az),
            bounds,
            name: blueprint.name.clone(),
            store,
        },
    );

    Ok(format!(
        "Built '{}' at ({ax}, {ay}, {az}) in front of {player} ({total} block operations): {}",
        blueprint.name, blueprint.summary
    ))
}

/// Iterates on the player's most recent build using the same persistent `oi-kit`
/// `ArchitectSession` and world anchor `(ax, ay, az)`.
pub async fn edit_last_build(
    llm: &Llm,
    console: Arc<Console>,
    player: &str,
    instructions: &str,
) -> Result<String> {
    let (ax, ay, az, prev_bounds, prev_name, store) = {
        let map = LAST_BUILDS.lock().unwrap();
        let Some(last) = map.get(&player.to_lowercase()) else {
            bail!("you haven't built a structure yet; ask Zeus to build something first!");
        };
        (
            last.anchor.0,
            last.anchor.1,
            last.anchor.2,
            last.bounds,
            last.name.clone(),
            last.store.clone(),
        )
    };

    let prompt = format!(
        "Follow-up edit to your previous structure \"{prev_name}\" at the SAME anchor (0, 0, 0):\n\
         \"{instructions}\"\n\n\
         Call `final_output` with the updated blueprint:\n\
         - Set `replace: true` and output the COMPLETE redesigned structure if the request resizes, reshapes, \
           or re-themes the whole build (the old build above y=0 will be cleared cleanly first).\n\
         - Set `replace: false` and output ONLY the new/changed operations if the request simply adds or patches \
           features (e.g. a moat, tower, roof detail, garden, lanterns) onto the existing build."
    );
    let initial_status = format!("Zeus is updating {prev_name}: {}", truncate(instructions, 32));

    let (blueprint, total) = run_with_heartbeat(
        console.clone(),
        player,
        initial_status,
        |status_text| {
            let llm = llm.clone();
            let store = store.clone();
            let console = console.clone();
            let player = player.to_string();
            async move {
                let blueprint = run_architect_turn(&llm, &store, prompt).await?;
                let clear = blueprint.replace.then_some(prev_bounds);
                let total = materialize(
                    &console,
                    &blueprint,
                    ax,
                    ay,
                    az,
                    clear,
                    &player,
                    status_text,
                )
                .await?;
                Ok((blueprint, total))
            }
        },
    )
    .await?;

    let new_bounds = blueprint_bounds(&blueprint);
    let merged_bounds = if blueprint.replace {
        new_bounds
    } else {
        union_bounds(prev_bounds, new_bounds)
    };
    LAST_BUILDS.lock().unwrap().insert(
        player.to_lowercase(),
        LastBuild {
            anchor: (ax, ay, az),
            bounds: merged_bounds,
            name: blueprint.name.clone(),
            store,
        },
    );

    let mode = if blueprint.replace { "rebuilt" } else { "updated" };
    Ok(format!(
        "{mode} '{}' at ({ax}, {ay}, {az}) ({total} block operations): {}",
        blueprint.name, blueprint.summary
    ))
}

async fn run_with_heartbeat<T, F, Fut>(
    console: Arc<Console>,
    player: &str,
    initial_msg: String,
    work: F,
) -> Result<T>
where
    F: FnOnce(Arc<Mutex<(String, &'static str)>>) -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let status_text = Arc::new(Mutex::new((initial_msg, "aqua")));
    let heartbeat_stop = CancellationToken::new();
    let heartbeat = {
        let console = console.clone();
        let player = player.to_string();
        let status_text = status_text.clone();
        let stop = heartbeat_stop.clone();
        let started = Instant::now();
        tokio::spawn(async move {
            let mut tick: usize = 0;
            loop {
                let (msg, color) = {
                    let g = status_text.lock().unwrap();
                    (g.0.clone(), g.1)
                };
                let secs = started.elapsed().as_secs();
                let dots = match tick % 3 {
                    0 => ".",
                    1 => "..",
                    _ => "...",
                };
                tick += 1;
                let line = format!("⚡ {msg}{dots} ({secs}s)");
                let _ = console
                    .run(&format!(
                        "title {player} actionbar {{text:{},color:\"{color}\",italic:true}}",
                        json!(line)
                    ))
                    .await;
                tokio::select! {
                    _ = stop.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(1400)) => {}
                }
            }
        })
    };

    let result = work(status_text).await;
    heartbeat_stop.cancel();
    let _ = heartbeat.await;

    if let Err(e) = &result {
        let _ = console
            .run(&format!(
                "title {player} actionbar {{text:{},color:\"red\"}}",
                json!(format!("Build failed: {}", truncate(&format!("{e:#}"), 50)))
            ))
            .await;
    }
    result
}

async fn materialize(
    console: &Console,
    blueprint: &Blueprint,
    ax: i32,
    ay: i32,
    az: i32,
    clear_bounds: Option<(i32, i32, i32, i32, i32, i32)>,
    player: &str,
    status_text: Arc<Mutex<(String, &'static str)>>,
) -> Result<usize> {
    log::log(
        "architect",
        Kind::Tool,
        format!(
            "materializing \"{}\" ({} ops, replace={}) at {} {} {} (for {player})",
            blueprint.name,
            blueprint.ops.len(),
            clear_bounds.is_some(),
            ax,
            ay,
            az
        ),
    );

    *status_text.lock().unwrap() = (format!("Conjuring {} (0%)", blueprint.name), "gold");
    let _ = console
        .run(&format!(
            "playsound minecraft:entity.lightning_bolt.thunder master @a {ax} {ay} {az} 0.6 1.2"
        ))
        .await;
    let _ = console
        .run(&format!(
            "particle minecraft:enchant {ax} {} {az} 4 3 4 0.8 80",
            ay + 3
        ))
        .await;

    if let Some((min_x, min_y, min_z, max_x, max_y, max_z)) = clear_bounds {
        let cx1 = ax + min_x;
        let cy1 = ay + min_y.max(0);
        let cz1 = az + min_z;
        let cx2 = ax + max_x;
        let cy2 = ay + max_y.max(0);
        let cz2 = az + max_z;
        let _ = console
            .run(&format!("fill {cx1} {cy1} {cz1} {cx2} {cy2} {cz2} minecraft:air"))
            .await;
    }

    let commands = compile_blueprint(blueprint, ax, ay, az);
    let total = commands.len().max(1);
    for (idx, cmd) in commands.iter().enumerate() {
        let _ = console.run(cmd).await;
        if idx % 5 == 0 {
            let pct = ((idx + 1) * 100 / total).min(99);
            *status_text.lock().unwrap() = (format!("Conjuring {} ({pct}%)", blueprint.name), "gold");
        }
        if idx % 6 == 0 {
            let _ = console
                .run(&format!(
                    "particle minecraft:cloud {ax} {} {az} 3.5 2.5 3.5 0.03 8",
                    ay + 2
                ))
                .await;
        }
        if total <= 90 {
            tokio::time::sleep(Duration::from_millis(25)).await;
        } else {
            tokio::time::sleep(Duration::from_millis(12)).await;
        }
    }

    let _ = console.run("kill @e[type=minecraft:item]").await;
    let _ = console
        .run(&format!(
            "playsound minecraft:block.amethyst_block.chime master @a {ax} {ay} {az} 0.9 1.0"
        ))
        .await;
    let _ = console
        .run(&format!(
            "title {player} actionbar {{text:{},color:\"green\"}}",
            json!(format!("✨ Built {} at {} {} {}!", blueprint.name, ax, ay, az))
        ))
        .await;

    Ok(total)
}

/// Expands validated `Blueprint` primitives into safe, clamped vanilla Minecraft commands.
pub fn compile_blueprint(bp: &Blueprint, ax: i32, ay: i32, az: i32) -> Vec<String> {
    let mut cmds = Vec::new();
    let clamp_xz = |v: i32| v.clamp(MIN_XZ, MAX_XZ);
    let clamp_y = |v: i32| v.clamp(MIN_Y, MAX_Y);

    for op in bp.ops.iter().take(MAX_OPS) {
        let Ok(block) = sanitize_block(&op.block) else {
            continue;
        };
        match op.op.as_str() {
            "fill" | "hollow" | "outline" => {
                let x1 = ax + clamp_xz(op.x1.min(op.x2));
                let x2 = ax + clamp_xz(op.x1.max(op.x2));
                let y1 = ay + clamp_y(op.y1.min(op.y2));
                let y2 = ay + clamp_y(op.y1.max(op.y2));
                let z1 = az + clamp_xz(op.z1.min(op.z2));
                let z2 = az + clamp_xz(op.z1.max(op.z2));
                let mode = match op.op.as_str() {
                    "hollow" => " hollow",
                    "outline" => " outline",
                    _ => "",
                };
                cmds.push(format!("fill {x1} {y1} {z1} {x2} {y2} {z2} {block}{mode}"));
            }
            "set" => {
                let x = ax + clamp_xz(op.x);
                let y = ay + clamp_y(op.y);
                let z = az + clamp_xz(op.z);
                cmds.push(format!("setblock {x} {y} {z} {block}"));
            }
            "cylinder" => {
                let r = op.radius.clamp(1, MAX_RADIUS);
                let cx = clamp_xz(op.cx);
                let cz = clamp_xz(op.cz);
                let y1 = ay + clamp_y(op.y1.min(op.y2));
                let y2 = ay + clamp_y(op.y1.max(op.y2));
                let r2 = r * r;
                let inner2 = (r - 1).max(0) * (r - 1).max(0);
                // Batch each vertical column of the cylinder into a single `/fill` command!
                for dx in -r..=r {
                    for dz in -r..=r {
                        let d2 = dx * dx + dz * dz;
                        if d2 <= r2 && (!op.hollow || d2 >= inner2) {
                            let x = ax + clamp_xz(cx + dx);
                            let z = az + clamp_xz(cz + dz);
                            cmds.push(format!("fill {x} {y1} {z} {x} {y2} {z} {block}"));
                        }
                    }
                }
            }
            "sphere" => {
                let r = op.radius.clamp(1, MAX_RADIUS.min(7));
                let cx = clamp_xz(op.cx);
                let cy = clamp_y(op.cy);
                let cz = clamp_xz(op.cz);
                let r2 = r * r;
                let inner2 = (r - 1).max(0) * (r - 1).max(0);
                // Batch each horizontal Z-run at (dx, dy) into a `/fill` for speed!
                for dy in -r..=r {
                    for dx in -r..=r {
                        let mut run_start: Option<i32> = None;
                        for dz in -r..=r {
                            let d2 = dx * dx + dy * dy + dz * dz;
                            let inside = d2 <= r2 && (!op.hollow || d2 >= inner2);
                            if inside && run_start.is_none() {
                                run_start = Some(dz);
                            } else if !inside {
                                if let Some(s) = run_start.take() {
                                    let x = ax + clamp_xz(cx + dx);
                                    let y = ay + clamp_y(cy + dy);
                                    let z1 = az + clamp_xz(cz + s);
                                    let z2 = az + clamp_xz(cz + dz - 1);
                                    cmds.push(format!("fill {x} {y} {z1} {x} {y} {z2} {block}"));
                                }
                            }
                        }
                        if let Some(s) = run_start {
                            let x = ax + clamp_xz(cx + dx);
                            let y = ay + clamp_y(cy + dy);
                            let z1 = az + clamp_xz(cz + s);
                            let z2 = az + clamp_xz(cz + r);
                            cmds.push(format!("fill {x} {y} {z1} {x} {y} {z2} {block}"));
                        }
                    }
                }
            }
            "arch" => {
                let w = op.width.clamp(3, 13);
                let h = op.height.clamp(3, 14);
                let hw = w / 2;
                let along_z = op.axis.eq_ignore_ascii_case("z");
                // Left & right pillars
                let p_top = (h - hw).max(1);
                for side in [-hw, hw] {
                    let (x, z) = if along_z {
                        (ax + clamp_xz(op.x), az + clamp_xz(op.z + side))
                    } else {
                        (ax + clamp_xz(op.x + side), az + clamp_xz(op.z))
                    };
                    let y1 = ay + clamp_y(op.y);
                    let y2 = ay + clamp_y(op.y + p_top);
                    cmds.push(format!("fill {x} {y1} {z} {x} {y2} {z} {block}"));
                }
                // Stepped gothic arch curve across the top
                for offset in -hw..=hw {
                    let rise = hw - offset.abs();
                    let y = ay + clamp_y(op.y + p_top + rise);
                    let (x, z) = if along_z {
                        (ax + clamp_xz(op.x), az + clamp_xz(op.z + offset))
                    } else {
                        (ax + clamp_xz(op.x + offset), az + clamp_xz(op.z))
                    };
                    cmds.push(format!("setblock {x} {y} {z} {block}"));
                }
            }
            _ => {}
        }
    }
    cmds
}

// ---------------------------------------------------------------------------
// Dedicated `oi-kit` StateMachine using `FinalOutputOperation`
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ArchitectSession {
    id: String,
    conversation: Conversation,
}

impl MachineSession for ArchitectSession {
    fn id(&self) -> &str {
        &self.id
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }
}

enum ArchitectEffect {
    Conversation(ConversationEffect),
    Usage,
}

impl From<Message> for ArchitectEffect {
    fn from(message: Message) -> Self {
        ArchitectEffect::Conversation(ConversationEffect::AppendMessage(message))
    }
}

impl From<ConversationEffect> for ArchitectEffect {
    fn from(effect: ConversationEffect) -> Self {
        ArchitectEffect::Conversation(effect)
    }
}

impl InferenceEffect for ArchitectEffect {
    fn record_usage(_usage: ProviderUsage) -> Self {
        ArchitectEffect::Usage
    }
}

impl MachineEffect for ArchitectEffect {
    fn ensure_message_ids(&mut self) {
        if let ArchitectEffect::Conversation(c) = self {
            c.ensure_message_ids();
        }
    }
}

struct ArchitectStore {
    session: Mutex<ArchitectSession>,
}

#[async_trait]
impl SessionLoader<ArchitectSession> for ArchitectStore {
    async fn load(&self, _session_id: &str) -> Result<ArchitectSession> {
        Ok(self.session.lock().unwrap().clone())
    }
}

#[async_trait]
impl EffectHandler<ArchitectSession, ArchitectEffect> for ArchitectStore {
    async fn apply_effects(
        &self,
        _session: &ArchitectSession,
        effects: &mut [ArchitectEffect],
        _emit: &Emitter,
    ) -> Result<()> {
        let mut session = self.session.lock().unwrap();
        for effect in effects {
            match effect {
                ArchitectEffect::Usage => {}
                ArchitectEffect::Conversation(conv_eff) => match conv_eff {
                    ConversationEffect::AppendMessage(m) => session.conversation.push(m.clone()),
                    ConversationEffect::ReplaceConversation(c) => session.conversation = c.clone(),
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

struct BlueprintSchemaSource;

impl FinalOutputSchemaSource<ArchitectSession> for BlueprintSchemaSource {
    fn json_schema(&self, _session: &ArchitectSession) -> Option<Value> {
        Some(blueprint_schema())
    }
}

struct ArchitectPreparer(String);

#[async_trait]
impl InferenceRequestPreparer<ArchitectSession> for ArchitectPreparer {
    async fn prepare(
        &self,
        _session: &ArchitectSession,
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
            additional_messages.push(
                Message::user()
                    .with_text(input.moim_parts.join("\n"))
                    .with_visibility(false, true),
            );
        }
        Ok(PreparedInferenceRequest {
            system_prompt: system,
            tools: input.tools,
            additional_messages,
        })
    }
}

async fn run_architect_turn(
    llm: &Llm,
    store: &Arc<ArchitectStore>,
    user_prompt: String,
) -> Result<Blueprint> {
    let system = "\
You are a master Minecraft 1.21 architect designing striking, recognizable, detailed structures.
You MUST output your design by calling the `final_output` tool with a valid blueprint JSON matching the schema.

Design rules:
- Coordinate system: (0, 0, 0) is the center at the surveyed surface level. Keep x and z within -14..14 and y within -8..26.
- ALWAYS respect the SITE SURVEY provided in the user prompt:
  * If the surface is WATER: the real ocean/lake is already at y=0! NEVER place fake water boxes or floating stone slabs! Build ships with their keel submerged in the real water (y=-2..0) and hull/deck/sails rising from y=0 upward; for piers/bridges/lighthouses in water, run pillars/foundations down to y=-5.
  * If the surface is LAND (flat or sloped): extend foundation pads/pillars down to the lowest surveyed Y (e.g. y=-4..0) so nothing ever floats, and clear interior air so terrain doesn't poke through.
  * Orient doors, balconies, and front facades toward the player's direction noted in the survey.
- Build in layers from bottom to top using 20 to 65 well-crafted operations:
  * Use `hollow`, `fill`, `cylinder`, `sphere`, `arch`, and `set` to create real architectural flair: layered palettes (e.g. deepslate_bricks + stone_bricks + spruce_planks + dark_oak_log + gold_block + stained glass), doorways carved with `air`, roofs, windows, lanterns (`lantern` or `lantern[hanging=true]` or `shroomlight` / `sea_lantern`), torches, and signature details that immediately match the prompt!
- Use ONLY valid vanilla Minecraft 1.21 block IDs (no `minecraft:` prefix needed). Never use tnt, lava, fire, bedrock, or command blocks.";

    let session_id = {
        let mut session = store.session.lock().unwrap();
        session
            .conversation
            .push(Message::user().with_text(user_prompt).with_generated_id_if_missing());
        session.id.clone()
    };

    let model = llm.model_config(Tier::Fast);
    let cancel = CancellationToken::new();
    let inference = InferenceRunner::<ArchitectSession, ArchitectEffect>::new(llm.provider(), model)
        .with_request_preparer(Arc::new(ArchitectPreparer(system.to_string())));

    let steps: Vec<Step<'_, ArchitectSession, ArchitectEffect>> = vec![
        Step::Operation(Arc::new(ExitOnErrorOperation)),
        Step::Operation(Arc::new(FinalOutputOperation::new(
            Arc::new(BlueprintSchemaSource),
            true,
        ))),
        Step::Operation(Arc::new(MaxTurnsOperation::new(4))),
        Step::Inference(Arc::new(inference)),
    ];

    let machine = StateMachine::new(steps, cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    let emit = Emitter::new(tx, cancel);
    let timeout = llm.timeout();
    let run = async {
        let emit = emit;
        match tokio::time::timeout(timeout, machine.run(&**store, &session_id, &emit)).await {
            Ok(res) => res,
            Err(_) => Err(anyhow::anyhow!("architect design timed out")),
        }
    };
    let drain = async {
        while let Some(ev) = rx.recv().await {
            if let Some(line) = describe_event(&ev) {
                log::log("architect", Kind::Llm, truncate(&line, 180));
            }
            if let AgentEvent::Message(_) = &ev {}
        }
    };
    let (res, ()) = tokio::join!(run, drain);
    let session = res?;
    let json_str = FinalOutputTool::latest_turn_output(&session.conversation)
        .context("architect did not produce a valid final_output blueprint")?;
    let bp: Blueprint =
        serde_json::from_str(&json_str).context("parsing validated blueprint JSON")?;
    Ok(bp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_anchor_in_front_of_player_yaw() {
        // Yaw 0 = South (+Z)
        assert_eq!(anchor_in_front(100.0, 65.0, 50.0, 0.0, 10.0), (100, 65, 60));
        // Yaw 90 = West (-X)
        assert_eq!(anchor_in_front(100.0, 65.0, 50.0, 90.0, 10.0), (90, 65, 50));
        // Yaw -90 = East (+X)
        assert_eq!(anchor_in_front(100.0, 65.0, 50.0, -90.0, 10.0), (110, 65, 50));
    }

    #[test]
    fn parses_rcon_snbt_doubles() {
        let raw = "benthecarman has the following entity data: [125.5d, 65.0d, 40.25d]";
        assert_eq!(parse_snbt_doubles(raw), vec![125.5, 65.0, 40.25]);
    }

    #[test]
    fn rejects_forbidden_blocks_and_accepts_blockstates() {
        assert!(sanitize_block("tnt").is_err());
        assert!(sanitize_block("minecraft:lava").is_err());
        assert_eq!(
            sanitize_block("lantern[hanging=true]").unwrap(),
            "minecraft:lantern[hanging=true]"
        );
    }

    #[test]
    fn blueprint_schema_validates_in_oi_kit() {
        assert!(FinalOutputTool::try_new(blueprint_schema()).is_ok());
    }

    #[test]
    fn look_vector_respects_downward_pitch() {
        let (_, vy, vz) = look_vector(0.0, 30.0);
        assert!((vy - (-0.5)).abs() < 1e-6);
        assert!(vz > 0.8);
    }
}
