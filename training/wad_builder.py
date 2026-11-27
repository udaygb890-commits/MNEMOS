"""Procedural UDMF (namespace='zdoom') ViZDoom PWAD builder for monster-free puzzles.

Generates clean, grid-aligned multi-room navigation, door, keycard, locked-door,
and shutter-occluded temporal memory WADs using ``doom_env.wad.write_wad``.
Zero monsters, zero combat entities, and zero overlap with official evaluation maps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from doom_env.wad import Lump, write_wad

CELL_SIZE = 64.0

_DOOR_CHARS = {"D", "R", "B", "Y", "S"}
_WALKABLE_CHARS = {".", "P", "E", "T", "r", "b", "y", "h"} | _DOOR_CHARS

_KEY_THINGS: dict[str, int] = {
    "b": 5,     # BlueCard
    "y": 6,     # YellowCard
    "r": 13,    # RedCard
    "h": 2012,  # Stimpack (non-combat landmark/cue item)
}

_DOOR_SPEC: dict[str, tuple[int, int, str, int]] = {
    # char -> (special, locknum, texture, initial_ceiling)
    "D": (12, 0, "BIGDOOR2", 0),
    "R": (13, 129, "DOORRED", 0),
    "B": (13, 130, "DOORBLU", 0),
    "Y": (13, 131, "DOORYEL", 0),
    # Shutter sector starts open (ceil=96) and closes to 0 via Door_Close(tag=10)
    "S": (10, 0, "BIGDOOR1", 96),
}


@dataclass(frozen=True)
class CustomDoomScenario:
    """Metadata and UDMF ASCII specification for one monster-free ViZDoom WAD."""

    name: str
    split: str  # "familiar" | "dev" | "unfamiliar"
    category: str  # "door" | "multi_room" | "keycard" | "memory"
    episode_ticks: int
    player_angle: int
    description: str
    grid: str
    trigger_tag: int = 10


def compile_udmf_grid(
    grid: str,
    *,
    player_angle: int = 0,
    trigger_tag: int = 10,
) -> str:
    """Compile an ASCII layout grid into valid ZDoom UDMF ``TEXTMAP`` text."""
    rows = [line.rstrip() for line in grid.strip("\n").splitlines()]
    if not rows:
        raise ValueError("grid cannot be empty")
    h = len(rows)
    w = max(len(r) for r in rows)
    rows = [r.ljust(w, "#") for r in rows]

    # Assign sector IDs: flood-fill ordinary floor tiles ('.', 'P', keys, 'h', 'T');
    # each door ('D', 'R', 'B', 'Y', 'S') and exit ('E') gets its own sector ID.
    sec_grid: list[list[int]] = [[-1] * w for _ in range(h)]
    sector_defs: list[dict] = []

    def add_sector(kind: str, ch: str) -> int:
        sid = len(sector_defs)
        if ch in _DOOR_SPEC:
            _, _, _, init_ceil = _DOOR_SPEC[ch]
            sec = {
                "kind": kind,
                "char": ch,
                "texturefloor": "FLAT5_4",
                "textureceiling": "CEIL1_1",
                "heightfloor": 0,
                "heightceiling": init_ceil,
                "lightlevel": 192,
                "id": trigger_tag if ch == "S" else 0,
            }
        elif ch == "E" or ch == "T":
            sec = {
                "kind": "exit" if ch == "E" else "trigger",
                "char": ch,
                "texturefloor": "GATE3" if ch == "E" else "STEP2",
                "textureceiling": "CEIL1_1",
                "heightfloor": 0,
                "heightceiling": 128,
                "lightlevel": 208 if ch == "E" else 192,
                "id": 0,
            }
        else:
            sec = {
                "kind": "floor",
                "char": ".",
                "texturefloor": "FLOOR0_1",
                "textureceiling": "CEIL1_1",
                "heightfloor": 0,
                "heightceiling": 128,
                "lightlevel": 192,
                "id": 0,
            }
        sector_defs.append(sec)
        return sid

    for r in range(h):
        for c in range(w):
            ch = rows[r][c]
            if ch not in _WALKABLE_CHARS or sec_grid[r][c] != -1:
                continue
            if ch in _DOOR_CHARS or ch in ("E", "T"):
                kind = "door" if ch in _DOOR_CHARS else ("exit" if ch == "E" else "trigger")
                sec_grid[r][c] = add_sector(kind, ch)
                continue

            # Flood-fill contiguous non-special walkable cells into one room sector
            sid = add_sector("floor", ".")
            q: deque[tuple[int, int]] = deque([(r, c)])
            sec_grid[r][c] = sid
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and sec_grid[nr][nc] == -1:
                        nch = rows[nr][nc]
                        if nch in _WALKABLE_CHARS and nch not in _DOOR_CHARS and nch not in ("E", "T"):
                            sec_grid[nr][nc] = sid
                            q.append((nr, nc))

    # Vertex deduplication at integer lattice coordinates (gx, gy_up)
    verts: list[tuple[float, float]] = []
    vert_map: dict[tuple[int, int], int] = {}

    def v_idx(gx: int, gy_row: int) -> int:
        # Row 0 is North (+Y = h * CELL_SIZE)
        key = (gx, gy_row)
        if key not in vert_map:
            vert_map[key] = len(verts)
            verts.append((gx * CELL_SIZE, (h - gy_row) * CELL_SIZE))
        return vert_map[key]

    sidedefs: list[str] = []
    linedefs: list[str] = []

    def add_side(sec: int, *, top: str = "-", mid: str = "-") -> int:
        idx = len(sidedefs)
        sidedefs.append(
            f'sidedef {{ sector = {sec}; texturetop = "{top}"; texturemiddle = "{mid}"; texturebottom = "-"; }}'
        )
        return idx

    # Emit every lattice boundary edge between differing sectors
    # 1. Vertical edges along column boundary x = c between (r, c-1) [West] and (r, c) [East]
    edges: list[tuple[int, int, int, int, int, int, str, str]] = []
    # (gx1, gy1, gx2, gy2, right_sec, left_sec, right_char, left_char)
    for r in range(h):
        for c in range(w + 1):
            w_sec = sec_grid[r][c - 1] if c > 0 else -1
            e_sec = sec_grid[r][c] if c < w else -1
            w_ch = rows[r][c - 1] if c > 0 else "#"
            e_ch = rows[r][c] if c < w else "#"
            if w_sec == e_sec:
                continue
            # Going North (r+1 -> r): West is Left, East is Right
            # Going South (r -> r+1): East is Left, West is Right
            edges.append((c, r, c, r + 1, w_sec, e_sec, w_ch, e_ch))

    # 2. Horizontal edges along row boundary y = r between (r-1, c) [North] and (r, c) [South]
    for r in range(h + 1):
        for c in range(w):
            n_sec = sec_grid[r - 1][c] if r > 0 else -1
            s_sec = sec_grid[r][c] if r < h else -1
            n_ch = rows[r - 1][c] if r > 0 else "#"
            s_ch = rows[r][c] if r < h else "#"
            if n_sec == s_sec:
                continue
            # Going East (c -> c+1): North is Left, South is Right
            edges.append((c, r, c + 1, r, s_sec, n_sec, s_ch, n_ch))

    for gx1, gy1, gx2, gy2, r_sec, l_sec, r_ch, l_ch in edges:
        # Ensure front sector (valid sector on right side of v1 -> v2) exists
        if r_sec == -1:
            # Flip direction so valid l_sec sits on the right
            gx1, gy1, gx2, gy2 = gx2, gy2, gx1, gy1
            r_sec, l_sec = l_sec, r_sec
            r_ch, l_ch = l_ch, r_ch

        v1 = v_idx(gx1, gy1)
        v2 = v_idx(gx2, gy2)

        if l_sec == -1:
            # Solid 1-sided wall bordering sector r_sec
            mid_tex = "DOORTRAK" if r_ch in _DOOR_CHARS else ("EXITDOOR" if r_ch == "E" else "STARTAN2")
            sf = add_side(r_sec, mid=mid_tex)
            linedefs.append(
                f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; blocking = true; dontpegbottom = true; }}"
            )
            continue

        # Two-sided portal: check if one side is a special door or exit or trigger
        # Orient front = non-door room when bordering D/R/B/Y, or non-exit room when bordering E
        if r_ch in _DOOR_CHARS and l_ch not in _DOOR_CHARS:
            # Flip so front is the outer room l_sec, back is the door sector r_sec
            v1, v2 = v2, v1
            r_sec, l_sec = l_sec, r_sec
            r_ch, l_ch = l_ch, r_ch

        if l_ch in _DOOR_CHARS:
            spec, locknum, tex, _ = _DOOR_SPEC[l_ch]
            sf = add_side(r_sec, top=tex)
            sb = add_side(l_sec)
            if l_ch == "S":
                linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; }}"
                )
            elif locknum > 0:
                linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                    f"special = {spec}; arg0 = 0; arg1 = 16; arg2 = 0; arg3 = {locknum}; "
                    f"playeruse = true; monsteruse = false; repeatspecial = true; }}"
                )
            else:
                linedefs.append(
                    f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                    f"special = {spec}; arg0 = 0; arg1 = 16; arg2 = 150; "
                    f"playeruse = true; monsteruse = true; repeatspecial = true; }}"
                )
        elif l_ch == "E" or r_ch == "E":
            sf = add_side(r_sec)
            sb = add_side(l_sec)
            linedefs.append(
                f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                f"special = 243; playercross = true; }}"
            )
        elif (l_ch == "T") ^ (r_ch == "T"):
            # Stepping onto/across trigger line T closes all tag=trigger_tag shutters once
            sf = add_side(r_sec)
            sb = add_side(l_sec)
            linedefs.append(
                f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                f"special = 10; arg0 = {trigger_tag}; arg1 = 128; arg2 = 0; playercross = true; }}"
            )
        else:
            sf = add_side(r_sec)
            sb = add_side(l_sec)
            linedefs.append(
                f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; }}"
            )

    # Things: Player spawn + non-combat keys / item landmarks only (zero monsters)
    things: list[str] = []
    player_count = 0
    for r in range(h):
        for c in range(w):
            ch = rows[r][c]
            cx = (c + 0.5) * CELL_SIZE
            cy = (h - r - 0.5) * CELL_SIZE
            if ch == "P":
                player_count += 1
                things.append(
                    f"thing {{ x = {cx:.1f}; y = {cy:.1f}; angle = {int(player_angle)}; type = 1; "
                    f"skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
                )
            elif ch in _KEY_THINGS:
                things.append(
                    f"thing {{ x = {cx:.1f}; y = {cy:.1f}; angle = 0; type = {_KEY_THINGS[ch]}; "
                    f"skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
                )
    if player_count != 1:
        raise ValueError(f"expected exactly 1 player start 'P', found {player_count}")

    lines: list[str] = ['namespace = "zdoom";']
    for vx, vy in verts:
        lines.append(f"vertex {{ x = {vx:.1f}; y = {vy:.1f}; }}")
    for sec in sector_defs:
        lines.append(
            f'sector {{ texturefloor = "{sec["texturefloor"]}"; textureceiling = "{sec["textureceiling"]}"; '
            f'heightfloor = {sec["heightfloor"]}; heightceiling = {sec["heightceiling"]}; '
            f'lightlevel = {sec["lightlevel"]}; id = {sec["id"]}; }}'
        )
    lines.extend(sidedefs)
    lines.extend(linedefs)
    lines.extend(things)
    return "\n".join(lines) + "\n"


def write_custom_wad(scenario: CustomDoomScenario, output_dir: Path) -> Path:
    """Compile *scenario* into a PWAD containing ``MAP01`` and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    wad_path = output_dir / f"{scenario.name}.wad"
    textmap = compile_udmf_grid(
        scenario.grid,
        player_angle=scenario.player_angle,
        trigger_tag=scenario.trigger_tag,
    )
    lumps = [
        Lump("MAP01", b""),
        Lump("TEXTMAP", textmap.encode("utf-8")),
        Lump("ENDMAP", b""),
    ]
    write_wad(wad_path, lumps, kind=b"PWAD")
    return wad_path


# Independent monster-free ViZDoom research suite (strictly separated from official maps).
# Split tags:
#   - "dev": used in extended ViZDoom training/research rounds
#   - "unfamiliar": NEVER trained on; held-out generalization evaluation only
CUSTOM_SCENARIOS: dict[str, CustomDoomScenario] = {
    "dev_two_door_maze": CustomDoomScenario(
        name="dev_two_door_maze",
        split="dev",
        category="multi_room",
        episode_ticks=800,
        player_angle=0,
        description="Three-room L-bend corridor with two normal doors and a corner turn to Exit.",
        grid=(
            "###########\n"
            "#P..D.....#\n"
            "########D.#\n"
            "#######..E#\n"
            "###########"
        ),
    ),
    "dev_keycard_vault": CustomDoomScenario(
        name="dev_keycard_vault",
        split="dev",
        category="keycard",
        episode_ticks=1000,
        player_angle=0,
        description="Multi-room hub: retrieve Red keycard from North alcove, backtrack to locked Red door, reach Exit.",
        grid=(
            "############\n"
            "#...r#.....#\n"
            "#..###.....#\n"
            "#P....R...E#\n"
            "############"
        ),
    ),
    "dev_memory_corridor_north": CustomDoomScenario(
        name="dev_memory_corridor_north",
        split="dev",
        category="memory",
        episode_ticks=900,
        player_angle=0,
        description="Temporal memory T-fork (North exit): transient North beacon visible at spawn before T slams S-shutters; South branch is dead end.",
        grid=(
            "#################\n"
            "#....TS.h###..E##\n"
            "#....TS#####.####\n"
            "#P...T...D......#\n"
            "#....TS#####.####\n"
            "#....TS..###....#\n"
            "#################"
        ),
    ),
    "dev_memory_corridor_south": CustomDoomScenario(
        name="dev_memory_corridor_south",
        split="dev",
        category="memory",
        episode_ticks=900,
        player_angle=0,
        description="Temporal memory T-fork (South exit): transient South beacon visible at spawn before T slams S-shutters; North branch is dead end.",
        grid=(
            "#################\n"
            "#....TS..###....#\n"
            "#....TS#####.####\n"
            "#P...T...D......#\n"
            "#....TS#####.####\n"
            "#....TS.h###..E##\n"
            "#################"
        ),
    ),
    "unseen_multi_room_detour": CustomDoomScenario(
        name="unseen_multi_room_detour",
        split="unfamiliar",
        category="multi_room",
        episode_ticks=1100,
        player_angle=0,
        description="Held-out 4-room zig-zag with two normal doors and a dead-end interior decoy branch.",
        grid=(
            "############\n"
            "#...D......#\n"
            "#.#.###.##.#\n"
            "#P#.....##.#\n"
            "##########D#\n"
            "#.........E#\n"
            "############"
        ),
    ),
    "unseen_blue_key_backtrack": CustomDoomScenario(
        name="unseen_blue_key_backtrack",
        split="unfamiliar",
        category="keycard",
        episode_ticks=1100,
        player_angle=180,
        description="Held-out opposite-heading Blue keycard hub: spawn facing West toward locked Blue door, turn South to vault, backtrack to Exit.",
        grid=(
            "#############\n"
            "#E...B...P..#\n"
            "######.######\n"
            "#####...#####\n"
            "#####b..#####\n"
            "#############"
        ),
    ),
    "unseen_double_lock_sequence": CustomDoomScenario(
        name="unseen_double_lock_sequence",
        split="unfamiliar",
        category="keycard",
        episode_ticks=1400,
        player_angle=0,
        description="Held-out sequential two-lock map: grab Yellow key -> unlock Yellow door -> grab Blue key -> unlock Blue door -> Exit.",
        grid=(
            "#################\n"
            "#P..y.Y...b.B..E#\n"
            "#################"
        ),
    ),
    "unseen_memory_fork_north": CustomDoomScenario(
        name="unseen_memory_fork_north",
        split="unfamiliar",
        category="memory",
        episode_ticks=1100,
        player_angle=0,
        description="Held-out longer temporal-memory corridor (North exit) with wider gap between shutter occlusion and exit fork.",
        grid=(
            "###################\n"
            "#....TS.h#####..E##\n"
            "#....TS#######.####\n"
            "#P...T.....D......#\n"
            "#....TS#######.####\n"
            "#....TS..#####....#\n"
            "###################"
        ),
    ),
    "unseen_memory_fork_south": CustomDoomScenario(
        name="unseen_memory_fork_south",
        split="unfamiliar",
        category="memory",
        episode_ticks=1100,
        player_angle=0,
        description="Held-out longer temporal-memory corridor (South exit) with wider gap between shutter occlusion and exit fork.",
        grid=(
            "###################\n"
            "#....TS..#####....#\n"
            "#....TS#######.####\n"
            "#P...T.....D......#\n"
            "#....TS#######.####\n"
            "#....TS.h#####..E##\n"
            "###################"
        ),
    ),
}


def materialize_custom_suite(output_dir: str | Path = "training/experiments/custom_wads") -> dict[str, Path]:
    """Build all independent monster-free ViZDoom WADs on disk and return ``{name: Path}``."""
    out_dir = Path(output_dir)
    return {name: write_custom_wad(sc, out_dir) for name, sc in CUSTOM_SCENARIOS.items()}
