#!/usr/bin/env python3
"""
Builds the "Citadel of oi-kit" gothic cathedral & interactive demo hall over RCON.
Safe to re-run anytime; reads MC_RCON_PASSWORD from .env.

Usage:
    python3 scripts/build_cathedral.py [--origin X Y Z]

Defaults to (130, 65, 43) where (X, Y, Z) is the center of the West entrance portal
at floor level. All coordinates are translated relative to that origin.
"""
import argparse
import json
import socket
import struct
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
env = dict(
    line.strip().split("=", 1)
    for line in ENV_PATH.read_text().splitlines()
    if "=" in line and not line.strip().startswith("#")
)
PW = env["MC_RCON_PASSWORD"]

BASE_X, BASE_Y, BASE_Z = 130, 65, 43


class Rcon:
    def __init__(self, host="127.0.0.1", port=25575):
        self.s = socket.create_connection((host, port), timeout=10)
        self._send(1, 3, PW)
        self._recv()
        self.req = 2
        self.warnings = 0

    def _send(self, req_id, typ, body):
        data = struct.pack("<ii", req_id, typ) + body.encode() + b"\x00\x00"
        self.s.sendall(struct.pack("<i", len(data)) + data)

    def _recv(self):
        ln = struct.unpack("<i", self.s.recv(4))[0]
        buf = b""
        while len(buf) < ln:
            buf += self.s.recv(ln - len(buf))
        return buf[8:-2].decode(errors="replace")

    def run(self, cmd):
        self.req += 1
        self._send(self.req, 2, cmd)
        res = self._recv()
        if any(w in res for w in ("Incorrect", "Expected", "Unknown", "Cannot")):
            self.warnings += 1
            print("WARN:", cmd[:100], "->", res)
        return res

    def close(self):
        self.s.close()


def snbt_text(s: str) -> str:
    return "{text:" + json.dumps(s) + "}"


def main():
    parser = argparse.ArgumentParser(description="Build the Citadel of oi-kit over RCON")
    parser.add_argument(
        "--origin",
        nargs=3,
        type=int,
        default=[BASE_X, BASE_Y, BASE_Z],
        metavar=("X", "Y", "Z"),
        help="West entrance floor center (default: 130 65 43)",
    )
    args = parser.parse_args()
    dx = args.origin[0] - BASE_X
    dy = args.origin[1] - BASE_Y
    dz = args.origin[2] - BASE_Z

    r = Rcon()

    def fill(x1, y1, z1, x2, y2, z2, block):
        r.run(f"fill {x1+dx} {y1+dy} {z1+dz} {x2+dx} {y2+dy} {z2+dz} {block}")

    def setb(x, y, z, block):
        r.run(f"setblock {x+dx} {y+dy} {z+dz} {block}")

    # 1. Clear site & lay deep foundation (extends well down in case of slopes/water)
    fill(127, 56, 31, 160, 64, 55, "minecraft:deepslate_bricks")
    fill(128, 65, 31, 160, 92, 55, "minecraft:air")
    # Entrance courtyard apron facing West (where player spawns)
    fill(122, 58, 37, 129, 64, 49, "minecraft:stone_bricks")
    fill(122, 65, 37, 129, 76, 49, "minecraft:air")
    fill(124, 65, 39, 129, 65, 47, "minecraft:polished_deepslate")

    # 2. Cathedral Floor (y=65)
    fill(130, 65, 33, 158, 65, 53, "minecraft:polished_deepslate")
    fill(131, 65, 35, 157, 65, 51, "minecraft:stone_bricks")
    for x in range(132, 157, 2):
        for z in range(36, 51, 2):
            setb(x, 65, z, "minecraft:polished_deepslate")

    # Royal purple & gold carpet runner from entrance to altar
    for x in range(130, 153):
        setb(x, 65, 43, "minecraft:sea_lantern" if x % 3 == 0 else "minecraft:gilded_blackstone")
        setb(x, 66, 43, "minecraft:purple_carpet")
        setb(x, 66, 42, "minecraft:magenta_carpet")
        setb(x, 66, 44, "minecraft:magenta_carpet")

    # 3. Main Nave Outer Walls
    for z in (35, 51):
        fill(134, 66, z, 158, 67, z, "minecraft:deepslate_bricks")
        fill(134, 68, z, 158, 76, z, "minecraft:stone_bricks")
        fill(134, 77, z, 158, 78, z, "minecraft:deepslate_bricks")
        for x in range(135, 159, 2):
            setb(x, 79, z, "minecraft:deepslate_brick_wall")

    # East Apse Wall + Pediment + Stained Glass Window
    fill(158, 66, 35, 158, 67, 51, "minecraft:deepslate_bricks")
    fill(158, 68, 35, 158, 78, 51, "minecraft:stone_bricks")
    fill(158, 79, 35, 158, 80, 51, "minecraft:deepslate_bricks")
    for step in range(1, 7):
        fill(158, 78 + step, 35 + step, 158, 78 + step, 51 - step, "minecraft:deepslate_bricks")
    setb(158, 85, 43, "minecraft:gold_block")
    setb(158, 86, 43, "minecraft:lightning_rod")

    fill(158, 70, 40, 158, 76, 46, "minecraft:purple_stained_glass")
    fill(158, 71, 41, 158, 75, 45, "minecraft:magenta_stained_glass")
    fill(158, 72, 42, 158, 74, 44, "minecraft:yellow_stained_glass")
    setb(158, 73, 43, "minecraft:shroomlight")
    fill(158, 77, 41, 158, 77, 45, "minecraft:purple_stained_glass")
    fill(158, 78, 42, 158, 78, 44, "minecraft:yellow_stained_glass")
    setb(158, 79, 43, "minecraft:yellow_stained_glass")

    # 4. West Grand Facade + Pointed Gothic Portal + Braziers + Rose Window
    fill(130, 66, 37, 130, 78, 49, "minecraft:stone_bricks")
    fill(130, 66, 37, 130, 67, 49, "minecraft:deepslate_bricks")
    for step in range(1, 7):
        fill(130, 78 + step, 37 + step, 130, 78 + step, 49 - step, "minecraft:deepslate_bricks")
    setb(130, 85, 43, "minecraft:gold_block")
    setb(130, 86, 43, "minecraft:lightning_rod")

    fill(130, 66, 40, 130, 70, 46, "minecraft:air")
    fill(130, 71, 41, 130, 71, 45, "minecraft:air")
    fill(130, 72, 42, 130, 72, 44, "minecraft:air")
    setb(130, 73, 43, "minecraft:gilded_blackstone")

    fill(129, 66, 39, 129, 71, 39, "minecraft:deepslate_bricks")
    fill(129, 66, 47, 129, 71, 47, "minecraft:deepslate_bricks")
    setb(129, 72, 40, "minecraft:deepslate_bricks")
    setb(129, 72, 46, "minecraft:deepslate_bricks")
    setb(129, 73, 41, "minecraft:deepslate_bricks")
    setb(129, 73, 45, "minecraft:deepslate_bricks")
    fill(129, 74, 42, 129, 74, 44, "minecraft:gilded_blackstone")

    for bz in (38, 48):
        setb(128, 65, bz, "minecraft:gilded_blackstone")
        setb(128, 66, bz, "minecraft:deepslate_brick_wall")
        setb(128, 67, bz, "minecraft:soul_campfire[lit=true]")
        setb(127, 66, bz, "minecraft:polished_deepslate_slab[type=bottom]")

    rose = [
        (0, 3, "yellow"),
        (-1, 2, "purple"), (0, 2, "magenta"), (1, 2, "purple"),
        (-2, 1, "purple"), (-1, 1, "light_blue"), (0, 1, "yellow"), (1, 1, "light_blue"), (2, 1, "purple"),
        (-3, 0, "yellow"), (-2, 0, "magenta"), (-1, 0, "yellow"), (0, 0, "gold"), (1, 0, "yellow"), (2, 0, "magenta"), (3, 0, "yellow"),
        (-2, -1, "purple"), (-1, -1, "light_blue"), (0, -1, "yellow"), (1, -1, "light_blue"), (2, -1, "purple"),
        (-1, -2, "purple"), (0, -2, "magenta"), (1, -2, "purple"),
        (0, -3, "yellow"),
    ]
    for rdz, rdy, col in rose:
        blk = "minecraft:shroomlight" if col == "gold" else f"minecraft:{col}_stained_glass"
        setb(130, 78 + rdy, 43 + rdz, blk)

    # 5. Twin Gothic Bell Towers
    for z0 in (33, 49):
        z1 = z0 + 4
        fill(130, 66, z0, 134, 83, z1, "minecraft:stone_bricks hollow")
        fill(131, 66, z0 + 1, 133, 78, z1 - 1, "minecraft:air")
        fill(131, 65, z0 + 1, 133, 65, z1 - 1, "minecraft:spruce_planks")
        for cx in (130, 134):
            for cz in (z0, z1):
                fill(cx, 66, cz, cx, 84, cz, "minecraft:deepslate_bricks")
        nave_z = z1 if z0 == 33 else z0
        fill(131, 66, nave_z, 133, 69, nave_z, "minecraft:air")
        setb(132, 70, nave_z, "minecraft:gilded_blackstone")
        fill(130, 70, z0 + 2, 130, 74, z0 + 2, "minecraft:purple_stained_glass")
        outer_z = z0 if z0 == 33 else z1
        fill(132, 70, outer_z, 132, 74, outer_z, "minecraft:purple_stained_glass")
        fill(131, 79, z0, 133, 81, z1, "minecraft:air")
        fill(130, 79, z0 + 1, 134, 81, z1 - 1, "minecraft:air")
        fill(131, 78, z0 + 1, 133, 78, z1 - 1, "minecraft:dark_oak_planks")
        setb(132, 81, z0 + 2, "minecraft:bell[attachment=ceiling]")
        setb(132, 79, z0 + 2, "minecraft:lantern")
        for cx in (130, 132, 134):
            setb(cx, 84, z0, "minecraft:deepslate_brick_wall")
            setb(cx, 84, z1, "minecraft:deepslate_brick_wall")
        setb(130, 84, z0 + 2, "minecraft:deepslate_brick_wall")
        setb(134, 84, z0 + 2, "minecraft:deepslate_brick_wall")
        fill(131, 84, z0 + 1, 133, 85, z1 - 1, "minecraft:deepslate_bricks")
        setb(132, 86, z0 + 2, "minecraft:deepslate_bricks")
        setb(132, 87, z0 + 2, "minecraft:deepslate_bricks")
        setb(132, 88, z0 + 2, "minecraft:gold_block")
        setb(132, 89, z0 + 2, "minecraft:lightning_rod")

    # 6. Vaulted Cathedral Roof + Skylight Ridge + Ribs + Flying Buttresses + Chandeliers
    for step in range(0, 7):
        y = 78 + step
        zn = 35 + step
        zs = 51 - step
        mat = "minecraft:deepslate_tiles" if step < 5 else "minecraft:tinted_glass"
        fill(131, y, zn, 157, y, zn, mat)
        fill(131, y, zs, 157, y, zs, mat)
    fill(131, 84, 42, 157, 84, 44, "minecraft:glass")

    for x in (135, 139, 143, 147, 151, 155):
        for z in (36, 50):
            fill(x, 66, z, x, 77, z, "minecraft:deepslate_bricks")
            setb(x, 66, z, "minecraft:chiseled_deepslate")
        for step in range(1, 7):
            y = 77 + step
            setb(x, y, 35 + step, "minecraft:deepslate_bricks")
            setb(x, y, 51 - step, "minecraft:deepslate_bricks")
        setb(x, 83, 43, "minecraft:gilded_blackstone")

        if x >= 139:
            fill(x, 65, 33, x, 72, 33, "minecraft:deepslate_bricks")
            setb(x, 73, 33, "minecraft:deepslate_brick_wall")
            setb(x, 74, 33, "minecraft:lantern")
            setb(x, 72, 34, "minecraft:stone_brick_stairs[facing=south]")
            setb(x, 73, 34, "minecraft:stone_bricks")
            setb(x, 74, 34, "minecraft:stone_brick_stairs[facing=south]")

            fill(x, 65, 53, x, 72, 53, "minecraft:deepslate_bricks")
            setb(x, 73, 53, "minecraft:deepslate_brick_wall")
            setb(x, 74, 53, "minecraft:lantern")
            setb(x, 72, 52, "minecraft:stone_brick_stairs[facing=north]")
            setb(x, 73, 52, "minecraft:stone_bricks")
            setb(x, 74, 52, "minecraft:stone_brick_stairs[facing=north]")

    colors = ["light_blue", "purple", "magenta", "yellow", "purple"]
    for idx, x_center in enumerate((137, 141, 145, 149, 153)):
        col = colors[idx % len(colors)]
        for z in (35, 51):
            fill(x_center - 1, 71, z, x_center + 1, 75, z, f"minecraft:{col}_stained_glass")
            setb(x_center, 76, z, "minecraft:yellow_stained_glass")

    for cx in (139, 145, 151):
        fill(cx, 76, 43, cx, 82, 43, "minecraft:iron_bars")
        setb(cx, 75, 43, "minecraft:gold_block")
        for ddx, ddz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            setb(cx + ddx, 75, 43 + ddz, "minecraft:dark_oak_fence")
            setb(cx + ddx, 74, 43 + ddz, "minecraft:lantern[hanging=true]")
        setb(cx, 74, 43, "minecraft:soul_lantern[hanging=true]")

    def place_wall_sign(x, y, z, facing, front_lines, color, back_cmd=None, button=None):
        fmsgs = ",".join(snbt_text(l) for l in front_lines)
        nbt = f"{{front_text:{{messages:[{fmsgs}],color:\"{color}\",has_glowing_text:1b}}"
        if back_cmd:
            chunks = [back_cmd[i:i + 60] for i in range(0, len(back_cmd), 60)][:4]
            while len(chunks) < 4:
                chunks.append("")
            bmsgs = ",".join(snbt_text(c) for c in chunks)
            nbt += f",back_text:{{messages:[{bmsgs}]}}"
        nbt += "}"
        setb(x, y, z, f"minecraft:oak_wall_sign[facing={facing}]{nbt}")
        if button:
            setb(x, y - 1, z, f"minecraft:{button}[face=wall,facing={facing}]")

    # Entrance Plaque
    place_wall_sign(129, 73, 43, "west", ["CITADEL OF", "OI-KIT", "MCP · Voice", "Diary · Bots"], "yellow")

    # 8. North Chapel Alcoves (Live MCP Tickers)
    north_stations = [
        (137, ["BTC Live MCP", "Press button", "for live price", "& block height"], "yellow", "?btc"),
        (141, ["Austin Weather", "Live MCP", "Press button", "to start"], "aqua", "?weather Austin"),
        (145, ["Tokyo Weather", "Live MCP", "Press button", "to start"], "aqua", "?weather Tokyo"),
        (149, ["Bot Swarm", "Live Status", "Press button", "to start"], "lime", "?bots"),
    ]
    for x, lines, col, cmd in north_stations:
        setb(x, 69, 35, "minecraft:gold_block")
        setb(x - 1, 66, 36, "minecraft:polished_deepslate_stairs[facing=north]")
        setb(x + 1, 66, 36, "minecraft:polished_deepslate_stairs[facing=north]")
        setb(x, 69, 36, "minecraft:lantern[hanging=true]")
        place_wall_sign(x, 68, 36, "south", lines, col, cmd, "stone_button")

    # 9. South Chapel Alcoves (1-Click Bot & Zeus Controls)
    south_stations = [
        (137, ["[Haley]", "Chop 8 logs", "Press button", "to dispatch"], "yellow", "? Haley chop 8 oak logs"),
        (141, ["[Jasper]", "Learn Rhai", "wood skill!", "Press button"], "yellow", "? Jasper learn a skill to gather wood then get 6 logs"),
        (145, ["[Zeus]", "Start Log Race!", "8 logs->Diamond", "Press button"], "aqua", "? Zeus start a challenge: first to 8 logs wins a diamond"),
        (149, ["[Zeus + MCP]", "Match Austin", "Real Weather!", "Press button"], "aqua", "? Zeus check the weather in Austin and set Minecraft weather to match"),
    ]
    for x, lines, col, cmd in south_stations:
        setb(x, 69, 51, "minecraft:lapis_block")
        setb(x - 1, 66, 50, "minecraft:polished_deepslate_stairs[facing=south]")
        setb(x + 1, 66, 50, "minecraft:polished_deepslate_stairs[facing=south]")
        setb(x, 69, 50, "minecraft:lantern[hanging=true]")
        place_wall_sign(x, 68, 50, "north", lines, col, cmd, "oak_button")

    # 10. High Sanctum / Apse
    fill(153, 66, 37, 157, 66, 49, "minecraft:polished_deepslate")
    fill(152, 66, 38, 152, 66, 48, "minecraft:polished_deepslate_stairs[facing=east]")
    fill(154, 66, 40, 156, 66, 46, "minecraft:amethyst_block")
    setb(155, 66, 43, "minecraft:crying_obsidian")

    setb(155, 67, 43, "minecraft:enchanting_table")
    fill(155, 67, 40, 155, 68, 40, "minecraft:bookshelf")
    fill(155, 67, 46, 155, 68, 46, "minecraft:bookshelf")
    setb(155, 69, 40, "minecraft:candle[candles=4,lit=true]")
    setb(155, 69, 46, "minecraft:candle[candles=4,lit=true]")
    setb(154, 67, 40, "minecraft:end_rod[facing=up]")
    setb(154, 67, 46, "minecraft:end_rod[facing=up]")

    guide_pages = [
        "Citadel of oi-kit\n\nWelcome!\n\nNorth Chapel (Gold):\nLive MCP Tickers powered by oi-kit ExtensionManager (Bitcoin, Weather, Swarm).",
        "South Chapel (Lapis):\n1-click Bot & Zeus controls! Dispatch Haley, teach Jasper a Rhai skill, start a Diamond Race, or sync Austin weather.",
        "High Sanctum (East):\nPress buttons on the Apse wall to Smite Jasper, bestow Tom's Diary, rally all bots, or query the Oracle Sign.",
        "Tom's Diary:\nTake a purple Book & Quill from the Altar Chest, write a question, click Done, wait for the chime, and reopen!",
        "Voice of Olympus:\nOpen http://127.0.0.1:8790 (or your Tailscale serve URL) to speak hands-free to Zeus — try 'build a lighthouse in front of me' then 'make it bigger'!"
    ]
    wpages = ",".join("{raw:" + snbt_text(p) + "}" for p in guide_pages)
    setb(
        154, 67, 43,
        f'minecraft:lectern[facing=west,has_book=true]'
        f'{{Book:{{id:"minecraft:written_book",count:1,components:{{'
        f'"minecraft:written_book_content":{{title:{{raw:"Citadel Demo Guide"}},author:"Zeus",pages:[{wpages}]}}'
        f'}}}}}}'
    )

    diary_welcome = "Write on this page and click Done...\\n"
    setb(
        154, 67, 42,
        f'minecraft:chest[facing=west]{{Items:['
        f'{{Slot:0b,id:"minecraft:writable_book",count:1,components:{{"minecraft:custom_name":{{text:"Tom\'s Diary",color:"dark_purple",italic:false}},"minecraft:writable_book_content":{{pages:[{{raw:"{diary_welcome}"}}]}}}}}},'
        f'{{Slot:1b,id:"minecraft:writable_book",count:1,components:{{"minecraft:custom_name":{{text:"Tom\'s Diary",color:"dark_purple",italic:false}},"minecraft:writable_book_content":{{pages:[{{raw:"{diary_welcome}"}}]}}}}}},'
        f'{{Slot:2b,id:"minecraft:oak_sign",count:32}},'
        f'{{Slot:3b,id:"minecraft:oak_button",count:32}},'
        f'{{Slot:4b,id:"minecraft:stone_button",count:32}},'
        f'{{Slot:5b,id:"minecraft:spyglass",count:1}},'
        f'{{Slot:6b,id:"minecraft:diamond",count:32}},'
        f'{{Slot:7b,id:"minecraft:golden_apple",count:16}}'
        f']}}'
    )
    setb(
        154, 67, 44,
        'minecraft:chest[facing=west]{Items:['
        '{Slot:0b,id:"minecraft:writable_book",count:1},'
        '{Slot:1b,id:"minecraft:writable_book",count:1},'
        '{Slot:2b,id:"minecraft:white_bed",count:1},'
        '{Slot:3b,id:"minecraft:purple_bed",count:1},'
        '{Slot:4b,id:"minecraft:oak_log",count:64},'
        '{Slot:5b,id:"minecraft:cobblestone",count:64},'
        '{Slot:6b,id:"minecraft:iron_pickaxe",count:1}'
        ']}'
    )

    apse_stations = [
        (38, ["[Zeus]", "Smite Jasper!", "Press button", "for lightning"], "red", "? Zeus smite Jasper", "crimson_button"),
        (41, ["[Zeus]", "Give Tom's Diary", "Press button", "for Book&Quill"], "light_purple", "? Zeus give benthecarman the diary", "polished_blackstone_button"),
        (45, ["[All Bots]", "Rally Here!", "Press button", "to summon all"], "lime", "? all come to me", "oak_button"),
        (48, ["[Oracle Sign]", "Edit me w/ ?", "or press button", "for 4-line AI"], "yellow", "? Give a dramatic 4-line blessing from the Citadel of oi-kit", "stone_button"),
    ]
    for z, lines, col, cmd, btn in apse_stations:
        setb(158, 69, z, "minecraft:amethyst_block")
        place_wall_sign(157, 69, z, "west", lines, col, cmd, btn)

    # 11. Tower Base Chapels (Dream Crypt + Workshop)
    setb(131, 66, 34, "minecraft:purple_bed[facing=north,part=head]")
    setb(131, 66, 35, "minecraft:purple_bed[facing=north,part=foot]")
    setb(133, 66, 34, "minecraft:blue_bed[facing=north,part=head]")
    setb(133, 66, 35, "minecraft:blue_bed[facing=north,part=foot]")
    setb(132, 66, 34, "minecraft:amethyst_block")
    setb(132, 67, 34, "minecraft:amethyst_cluster[facing=up]")
    setb(132, 69, 35, "minecraft:lantern[hanging=true]")
    place_wall_sign(132, 68, 34, "south", ["DREAM CRYPT", "Sleep = Commit", "Death = Forget", "(git memory)"], "light_purple")

    setb(131, 66, 52, "minecraft:crafting_table")
    setb(132, 66, 52, "minecraft:blast_furnace[facing=north]")
    setb(133, 66, 52, "minecraft:anvil[facing=north]")
    setb(131, 66, 51, "minecraft:chest[facing=east]")
    setb(132, 69, 51, "minecraft:lantern[hanging=true]")
    place_wall_sign(132, 68, 52, "north", ["WORKSHOP", "Rhai Skills &", "Book Library", "Chest"], "aqua")

    # Set world spawn on the courtyard directly facing the West entrance!
    spawn_x = 126 + dx
    spawn_y = 66 + dy
    spawn_z = 43 + dz
    r.run(f"setworldspawn {spawn_x} {spawn_y} {spawn_z}")
    r.run("kill @e[type=minecraft:item]")
    r.close()
    print(f"Citadel of oi-kit built at origin ({args.origin[0]}, {args.origin[1]}, {args.origin[2]}), worldspawn ({spawn_x}, {spawn_y}, {spawn_z})! (warnings: {r.warnings})")


if __name__ == "__main__":
    main()
