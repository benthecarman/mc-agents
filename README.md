# mc-agents

AI Minecraft bots that write their own skills, keep only what they save by
sleeping, and forget what they did not save when they die.

Built at a Spiral hackathon: 20 bots with their own personalities, plus Zeus,
a god who runs the world. Each bot's brain is an
[oi-kit](https://github.com/aaif-goose/goose) (formerly goose GDK) state machine
used as a Rust library.

- **Talk to them in chat.** `Haley, make a wooden pickaxe` makes a plan and
  carries it out. `Haley, actually get dirt instead` interrupts her
  mid-task. Each bot's current goal shows over its head.
- **They write their own code.** A bot that needs a reusable ability writes
  a [Rhai](https://rhai.rs) script, tests it in a sandbox, and adds it to its
  own tools.
- **Sleep is saving.** Each bot's memory is a git repository. Sleeping
  dreams over the day and makes one commit. Dying before bed loses
  everything since the last commit, and the other bots have nightmares
  about it.
- **The bots have personalities.** Risk appetite decides whether a bot races
  home at dusk or pushes on, and a bot may say no to you.
- **Zeus.** Weather, time, lightning, teleports, gifts, mob spawns, and
  races between the bots that he judges and rewards.
- **External MCP servers (`oi_kit_agent::mcp`).** Attach any stdio or
  Streamable HTTP MCP server in `config.toml` (`[[mcp]]`). Ships with
  `oracle-mcp` (zero-auth live weather, mempool.space Bitcoin stats, and web
  fetch) so Zeus can match real-world weather or answer real-world questions.
- **The Haunted Diary & Smart Signs.** In-world text generation with zero chat
  spam: write in a Book & Quill named `"Tom's Diary"` (over RCON) to chat with a
  persistent `oi-kit` session (`CompactionOperation` + MCP), or place `?` signs
  for live-updating MCP tickers (`?btc`, `?weather Austin`, `?bots`), repeatable
  bot/Zeus job signs with adjacent buttons, or 4-line Oracle replies.
- **Zeus the Builder (`FinalOutputOperation`).** Ask Zeus (by voice or chat) to
  build any structure in front of you (`build_structure`), then iterate in place
  (`edit_structure`, e.g. *"make it bigger"* or *"make it blue"*). Uses a 3D
  look-ray + 5×5 terrain/water survey and `oi-kit`'s JSON-Schema-enforced
  `FinalOutputOperation` to materialize voxel blueprints live.
- **Voice of God.** Open `http://127.0.0.1:8790` and speak decrees directly to
  Zeus out loud. Works with any `[llm]` model via local Faster-Whisper + Kokoro
  (`voice-server/server.py`) or browser speech, and supports `oi-kit-providers`'s
  native `OpenAiLiveVoiceProvider` WebRTC mode when `OPENAI_API_KEY` is set.

- **Body:** [azalea](https://github.com/azalea-rs/azalea) 0.15.1 (Minecraft Java 1.21.11).
- **Brain:** [oi-kit](https://github.com/aaif-goose/goose) as a Rust library
  (`oi-kit-agent`, `oi-kit-providers`). We assemble our own agent state machine
  and run our own event loop around it. We do not use the goose CLI or desktop
  app.
- **Skills:** Rhai scripts that the bots write, test and register as new tools.
- **Memory:** one git repository per bot. Sleeping commits; dying throws away
  everything that was not committed.

## Setup

1. **Dev shell.** Run `direnv allow` (or `nix develop`). It gives you Rust
   nightly (pinned in `rust-toolchain.toml`) and JDK 21. Without Nix, install
   [rustup](https://rustup.rs), which reads the pinned toolchain, and JDK 21.
2. **Model.** Copy `.env.example` to `.env`. direnv loads it.
   - We ran the bots on `deepseek-v4-1-flash` through a local
     [Maple proxy](https://github.com/OpenSecretCloud/maple-proxy), which
     speaks the OpenAI API (`MAPLE_BASE_URL`, `MAPLE_MODEL`).
   - Any OpenAI-compatible endpoint works. In `config.toml`, set
     `llm.base_url`, the models, and `llm.api_key_env = "OPENAI_API_KEY"`,
     then put the key in `.env`. For Anthropic, also set
     `llm.kind = "anthropic"`. Keys never go in `config.toml`, and the bots
     never log them.
   - `MAPLE_BASE_URL` and `MAPLE_MODEL` override the URL and both models in
     `config.toml` (through `base_url_env` and `*_model_env`). Remove them
     from `.env` when you set those in `config.toml`, or your changes have
     no effect. A bot can also have its own `fast_model` and `strong_model`
     in its `[[bots]]` entry.
   - Set `fallback_model` to another model on the same endpoint, or remove
     it. Remove `fast_params` if your model does not accept
     `reasoning_effort`.
   - The bots need a model that calls tools reliably and answers in a second
     or two. Every chat message is one model turn.
3. **Server.** Put `server.jar` for 1.21.11 in `mc-server/`, read the
   [Minecraft EULA](https://aka.ms/MinecraftEULA), and write `eula=true` to
   `mc-server/eula.txt` if you accept it. Start the server with
   `mc-server/start.sh`. It is a local server with `online-mode=false`, and
   you can type commands in its terminal as usual. `MC_CONSOLE` in `.env`
   gives the launcher, Zeus and the benchmark access to the server console
   through the pipe that `start.sh` creates.
4. **Bots.** Build and start with `cargo build --release --bins && cargo run --release`
   (building `--bins` ensures the bundled `oracle-mcp` stdio server sits next to
   `mc-agents`). Every bot in `config.toml`
   joins. When `MC_CONSOLE` is set, the launcher first sets
   `players_sleeping_percentage 0` (one sleeping bot skips the night) and
   `keep_inventory false`, then shortens the day to `server.day_minutes`.
   (1.21.11 uses snake_case gamerule names.)
5. **Join.** In Prism Launcher, make a 1.21.11 instance and launch it. Open
   Multiplayer → Direct Connection, and type `localhost`. An offline account
   works because the server has `online-mode=false`.

Logs are in color on the console and as plain text in `logs/all.log` and
`logs/<bot>.log`.

Each bot's memory is a git repository in `memory/<bot>/`, made of Markdown
files and Rhai scripts:

```
memory/Haley/
├── working/              today's memory, lost on death
│   ├── lessons.md        notes written after each finished goal
│   └── skills/*.rhai     skills learned today
└── long_term/            saved by sleeping
    ├── rules.md          lasting rules distilled from lessons
    ├── map.md            remembered places, such as the bed
    ├── journal.md        one dream entry per night
    └── skills/*.rhai     skills that proved useful
memory/nightmares.md      every bot's deaths, shared by all bots
```

Use `git -C memory/Haley log -p` to read what Haley learned each night.
`memory/` is git-ignored, so each world starts with new bots.

## The bots

`config.toml` has a bot for each person on the
[Spiral team](https://spiral.xyz/team/) except Ben, who joins as a player, with
a personality and a risk appetite drawn from their entry on that page, plus
Zeus, the god. Delete or add `[[bots]]` entries to change who joins. Bots
join 1.5 s apart, so all 21 take about half a minute. If a teammate joins
the server with the same name as a bot, one of the two gets kicked, so use
another name for yourself (for example `benthecarman`).

## Talking to the bots

- Say something with a bot's name in it (a whole word, so `Mat` and `Matt`
  are different bots): `Haley, make a wooden pickaxe`. Chat
  that names no bot is ignored by every bot. Use `all` to talk to every
  bot.
- `Haley, come here` works: bots have `where_is(player)` and
  `go_to_player(player)`. They can see any player in the area that any of
  the bots has loaded (about 150 blocks around each bot).
- A message that starts with a bot's name (`Zeus, ...` or `@Zeus ...`) is
  for that bot only, even if it names others.
- Each bot's current goal shows next to its name, over its head and in the
  tab list (through a server team suffix, so it shows in chat too). A bot
  turns to face whoever talks to it.
- A message interrupts the bot. It stops what it is doing and decides
  again, so `Haley, actually get dirt instead` changes its plan. If the
  bot is still thinking about an earlier message, the new one goes into
  that same model turn. After small talk, the bot carries on with its task.
- Test commands skip the model:
  - `!Haley mine log 3` and `!all look_around` run a tool directly.
  - `!Haley memory` shows saved and unsaved memory.
  - `!Haley dream` consolidates memory now, without a bed.
  - `!Haley forget` acts out a death for memory: unsaved skills are lost.
  - `!Haley reset` drops the current goal.

## The god bot

A bot with `role = "god"` in `config.toml` (Zeus by default) does not live in
the world. It is in creative mode and rules the world through the server
console, so it needs `MC_CONSOLE`. Call it by name:

- `Zeus, make it thunder` / `Zeus, make it night`
- `Zeus, teleport me to Jasper` / `Zeus, give Haley a bed`
- `@Zeus smite Jasper` (lightning, for those who deserve it)
- `Zeus, spawn 3 zombies near Jasper` / `Zeus, kill every monster near me`.
  Mobs come from a fixed list (no Wither or Ender Dragon), and kills
  target mob types only, so they never hit a player or a bot.
- `Zeus, start a challenge: first to 8 logs wins a diamond`. Zeus announces
  a race to every bot and judges it from their inventories (only items
  collected after the start count). The winner gets the prize, a title and a
  firework. Time limit 1 to 10 minutes.

Players listed in the god's `obeys` (in `config.toml`) are its masters: it
carries out whatever they command, smiting included, though it may grumble.
Everyone else gets what the god thinks is reasonable.

If you set `limits.god_whim_secs`, it also acts unasked that often (the
default, 0, means only when called). Its powers are `set_weather`,
`set_time`, `smite`, `teleport`, `give`, `spawn_mob`, `kill_mobs`,
`start_challenge` and `players`. Each one fills a fixed command template,
and its arguments are checked: players must be online, and items, mobs and
coordinates must be valid.
The model never writes a console command. The god uses the same daily
model-call budget as the other bots.

## How it works

```
azalea events ─► runtime ─► BotEvent queue ─► agent loop
                                               ├─ reflexes (no model): flee, fight back, escape water, eat
                                               ├─ needs a thought? fast or strong model, one oi-kit turn
                                               │    tools: look_around, inventory, say,
                                               │           submit_plan / set_goal / keep_plan / learn_skill
                                               └─ executor runs the plan, step by step, on its own
```

- **Event loop** (`src/agent/mod.rs`). The bot thinks only when something
  happens: chat, a failed step, a finished plan, and, while it works on a
  goal, dusk, night or a full inventory. Reflexes (flee, fight back, escape
  water, eat) act without a model. Chat and routine events go to the fast
  model. Repeated failures and goal planning go to the strong model. By
  default a bot only does what players ask. Set `limits.idle_goal_secs` to
  let a bot with no goal pick one that fits its personality.
- **Chat.** A bot posts in chat only while a player is talking to it: for
  two minutes after a player names it, and once more to report how the
  player's task went. Everything else it would say (dusk decisions, dream
  summaries, death notices) goes to the console, marked `(not said)`. A
  bot that names another bot counts as talking to it, so bots can ask each
  other (and Zeus) for help. Each answers another bot at most once every
  45 seconds, so they can't loop.
- **Snapshots.** Every turn gets long-term memory, working memory, recent
  events, the world around the bot, the goal and the plan. It also gets a
  **stakes** line: unsaved skills and lessons, time until dark, distance to
  the nearest bed, and HP. With the bot's risk appetite, this line decides
  whether it races home at dusk or pushes on.
- **Plans** (`src/agent/plan.rs`, `executor.rs`). The model submits a list of
  tool calls. They are checked inside the turn: unknown tools or missing
  arguments go back to the model at once. The executor runs the steps. If a
  step fails, its error goes back to the model.
- **Skills** (`src/skills.rs`, `src/agent/learn.rs`). When a goal needs a
  reusable ability, the bot calls `learn_skill`. A writer turn writes a Rhai
  function and submits it with test arguments and a check (for example
  "gain 4 logs"). The code is compiled, run once in the sandbox, and checked.
  If it passes, it becomes a tool for plans and for other skills. It stays
  unsaved until the bot sleeps. Retries are capped by
  `limits.skill_write_retries`.
- **Sandbox.** Skills run only in Rhai, with only the bot API (the same tools
  the model has). They have no filesystem, shell, network, `eval` or
  `import`. Operations, call depth, string and array sizes, and run time
  (240 s) are limited.
- **Sleep and dreams** (`src/agent/dream.rs`, `src/memory.rs`). When a bot
  gets into a bed, it dreams. One model turn reads its saved and unsaved
  skills, rules, lessons, places, the day's events and other bots' deaths
  (nightmares). It merges duplicate skills, fixes or drops broken ones, and
  writes rules and a journal entry. The result is committed to
  `memory/<bot>`, with the journal as the commit body. The console shows
  the journal and a one-line summary.
- **Death.** Working memory is deleted (`git checkout && git clean`). Unsaved
  skills stop being tools. The console shows what it lost. Its death
  becomes a nightmare for the other bots' next dream.
- **Books** (`write_book`, `read_book`). A bot can write its rules and
  skills into a book and quill and put it in a chest. Any bot can read the
  books in nearby chests. Skills read from a book join working memory, so
  the reader must still sleep to keep them.
- **Hardcore** (`limits.hardcore = true`). Death also wipes long-term memory
  and starts a new generation. Only books survive. A later generation is
  told to look for its ancestors' books.
- **Budgets.** `limits.llm_calls_per_day` caps model calls per bot per
  in-game day. A quarter of the budget is kept for chat and emergencies.
  `limits.inferences_per_turn` and `limits.turn_timeout_secs` cap each turn.

## Built on oi-kit

oi-kit gives you the agent loop as a state machine: an ordered list of steps,
where each pass applies the first step that applies and then starts again
from the top. Each bot runs one oi-kit turn per event, assembled in
`src/brain/mod.rs`:

```
ToolOperation → SteerIn → StopWhen → TurnBudget → Inference
```

- `ToolOperation` runs the bot's tools (`OiKitTools` in `src/brain/tools.rs`
  adapts our tool set to oi-kit's `ToolProvider`).
- `SteerIn` (ours) adds chat that arrives during the turn, after pending
  tool calls are answered. It also throws away a plan the model submitted
  before it saw the message, so the new message decides.
- `StopWhen` (ours) ends the turn as soon as the model has decided
  (submitted a plan, kept the plan, or asked to learn a skill).
- `TurnBudget` (ours) caps model calls per turn, without a visible message.
- `SystemPrompt` (ours) is the request preparer, and `Store` is the session
  loader and effect handler. Both are a few lines each.

Model settings go through `ModelConfig`: `reasoning_effort = "low"` on the
fast tier took chat replies from 20–40 s to 1–2 s. If a turn's first model
call fails, the turn is retried on `llm.fallback_model`. The dream, skill
writer, reflection, god and improver are separate oi-kit turns with their own
tools.

Beyond the worker loop, four launch-demo subsystems showcase more of `oi-kit`:

- **MCP Extensions (`src/brain/mcp.rs`, `src/bin/oracle_mcp.rs`).**
  `McpHub` wraps `oi_kit_agent::mcp::ExtensionManager` and attaches
  `ExtensionOperation` to any agent matched by `[[mcp]]` `targets` in
  `config.toml` (stdio or Streamable HTTP).
- **Zeus the Builder (`src/architect.rs`, `src/agent/god.rs`).** A second
  `oi-kit` `StateMachine` combining `ExitOnErrorOperation`,
  `FinalOutputOperation`, `MaxTurnsOperation`, and `InferenceRunner`. Casts a 3D
  look ray and batched 5×5 RCON terrain/water survey, validates 3D geometric
  primitives (`fill`, `hollow`, `outline`, `set`, `cylinder`, `sphere`, `arch`)
  against a strict JSON Schema, and persists the architect `Conversation` per
  player for iterative follow-up edits (`edit_structure`).
- **Haunted Diary & Smart Signs (`src/diary.rs`).** A persistent `oi-kit`
  `StateMachine` combining `CompactionOperation` (`oi-kit-context-management`),
  `ExitOnErrorOperation`, `ExtensionOperation` (MCP), `MaxTurnsOperation` (with
  `moim_parts`), and `InferenceRunner`:
  - **Book & Quill:** Ask `Zeus, give me the diary` (requires RCON). Write on a
    page, click **Done**, wait for the chime, and reopen to read the diary's
    reply (old pages clear while full history stays in the `oi-kit` session).
  - **Native Wooden Signs + Buttons:** Place any sign starting with `?` for
    live-updating MCP tickers (`?btc`, `?weather Austin`, `?bots`), repeatable
    bot/Zeus job signs (`? Haley chop 8 logs`), or 4-line Oracle replies. Press
    an adjacent button/lever (or right-click Done/Esc) to re-fire anytime. Run
    `python3 scripts/build_cathedral.py` to build a demo cathedral with armed
    button walls at spawn.
- **Voice of God (`src/voice.rs`, `voice-server/server.py`).** Serves a hands-free
  VAD + push-to-talk mic UI at `http://127.0.0.1:8790` (`voice.bind`), flashes
  transcripts and Zeus's replies on the Minecraft action bar, and supports local
  Faster-Whisper + Kokoro-82M (`uv run voice-server/server.py`), browser speech,
  or `oi-kit-providers`'s native `OpenAiLiveVoiceProvider` WebRTC mode.

## Demo script

Before the demo, set `server.day_minutes` to about 6 so that dusk comes
sooner. Start the server and `cargo run --release`, then join the game.

1. **A multi-step task.** Say `Haley, make a wooden pickaxe`. Watch the
   console: Haley sets a goal, plans (logs → planks → sticks → crafting table →
   pickaxe), runs the plan and replans when a step fails.
2. **Skill writing.** Say `Jasper, learn a skill to gather wood, then get 8
   logs`. The console shows the Rhai code, the test run and the check. In
   chat, Jasper reports: "I learned a new skill: gather_wood. I must sleep to
   remember it." `!Jasper memory` lists it as unsaved.
3. **Night, far from home.** Give Jasper a bed (`/give Jasper white_bed`), send
   Jasper away (`Jasper, go mine coal`), and type `/time set 12000`. At dusk
   the console shows whether a bot with a task races back or pushes on.
   Careful Haley (risk 0.2) goes to bed. Jasper (risk 0.95), who flaunts
   safety protocols, pushes on. Ask one of them why (`Jasper, why?`) to
   hear the reason in chat.
4. **The dream journal.** When a bot sleeps, the console prints its dream
   journal (tagged `dream`) and a "Dreamt: ..." summary. Show the commit:
   `git -C memory/Jasper log -1 -p`.
5. **Death with unsaved skills.** Teach a bot another skill, then kill it
   before it sleeps (`/kill Jasper`). The console shows "I died and forgot 1
   skill(s) (...)". `!Jasper memory` shows that the saved skills are still there and the
   new one is gone. The other bots dream about the death the next night.
6. **Inheritance (optional).** `/give Haley writable_book` and a chest. Say
   `!Haley place chest <x> <y> <z>` and `!Haley write_book all`. Then
   `!Jasper read_book`: Jasper gets Haley's skills and rules, unsaved.

## Benchmark and improver

`bench/scenarios.toml` defines timed scenarios: gather logs, place a crafting
table, craft a pickaxe, mine cobblestone, make tools from nothing, and sleep
at dusk. The benchmark bot plays them through the real agent loop. Each pass
scores 100, plus up to 50 for speed, minus 2 per model call.

```sh
# stop the demo bots first: they would answer the benchmark bot's chat
cargo run --release --bin bench                      # all scenarios
cargo run --release --bin bench -- --only wood,sleep
```

The report goes to `bench/results/latest.json`. The scenario coordinates are
for the demo world, so change the `tp` commands to suit your world. The
benchmark sets `difficulty peaceful` while it runs and `easy` after.

The **improver** is a second oi-kit agent that edits this crate to raise the
score:

```sh
cargo run --release --bin improver -- --generations 3
cargo run --release --bin improver -- --generations 5 --bench-args "--only wood,crafting_table"
```

- Its only tools are `read_file` and `write_file` (inside `src/`, but never
  `src/bin/`, where the benchmark and the improver live), `cargo_build`,
  `run_bench`, `git_diff`, `git_commit` and `git_revert`. It has no shell.
  Each tool runs one fixed command.
- It works on a new `improver/<date>` branch, and it refuses to start if
  `src/` has uncommitted changes.
- `git_commit` refuses unless the benchmark ran on exactly the current
  change and beat the best score. Changes that were not committed are
  reverted after each generation. So the branch holds only commits that
  raised the score. Review the branch, then merge it.
- Each generation's score goes to `bench/scores.csv`.

Model output varies, so a score can change between runs of the same code.
To make each comparison more reliable, run fewer scenarios per benchmark,
or run more generations.

## Guardrails

- API keys stay in `.env`, which is git-ignored. They are never logged.
- Generated skill code runs only in the Rhai sandbox. It never runs in a
  shell and is never compiled as Rust.
- The improver's file tools are limited to `src/` (and `src/bin/` is
  read-only). It has no general shell.
- There are caps on model calls per bot per in-game day, on model calls per
  turn, on turn time, and on skill-write retries.
- The god bot can run only its fixed command templates.
- Use a local test server only.
