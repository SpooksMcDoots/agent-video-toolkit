"""Dance moves on a beat: the `dance` verb of a shot spec.

    {"at": 2.0, "do": "dance", "moves": ["point", "knees", "spin", "burst"], "bpm": 120, "until": 12}

`at` is a beat of the music: the dancer sets off there and the first pose lands on the next beat, so every hit falls on
the grid `at + k * 60 / bpm`. Move tables and the plan are plain Python (tests/python/test_blender_dance.py reads
them on the host); only `perform` needs Blender. It takes any ClayPerson, so a script of your own can call it once
for each dancer of a group.

A pose is written for the clay cast and fitted to whoever dances it: a hand never goes further than its arm reaches,
and the pelvis comes down when a leg is too short for a wide stance. A foot moves only while it is off the floor.
"""
from __future__ import annotations

import math

BPM = (60, 180)
SIZE = (0.6, 1.2)

# Hands: out from the middle, y (minus is forward), up from the pelvis, in the chest's space, and the elbow's way.
# Hips: to their left, up. Turns in degrees. Feet: out from under the hip, y, up, and how far tipped onto the toes.
# A pose is written with their left arm or leg leading; its mirror has the right one lead.
WIDE, LOW, BACK = (1, 0.3, -0.5), (0.5, 0.3, -1), (1, 1, -0.3)
STANCE = 0.13  # the feet stay this far out through most moves, so a hit moves one foot at most
FIELDS = ("hand_l", "hand_r", "elbow_l", "elbow_r", "hips", "hips_turn", "chest", "neck", "foot_l", "foot_r")
BASE = {"hand_l": (0.40, -0.12, 0.02), "hand_r": (0.40, -0.12, 0.02), "elbow_l": BACK, "elbow_r": BACK,
        "hips": (0, -0.05), "hips_turn": (0, 0, 0), "chest": (0, 0, 0), "neck": (4, 0, 0),
        "foot_l": (STANCE, 0, 0, 0), "foot_r": (STANCE, 0, 0, 0)}


def _both(hand, elbow, **more):
    return {**BASE, "hand_l": hand, "hand_r": hand, "elbow_l": elbow, "elbow_r": elbow, **more}


POSES = {
    "sway": {**BASE, "hand_l": (0.38, -0.34, 0.42), "hand_r": (0.42, -0.20, 0.24), "hips": (0.09, -0.09),
             "hips_turn": (0, -6, 5), "chest": (3, 6, -5), "neck": (5, 5, 6), "foot_r": (STANCE, 0, 0, 16)},
    "point": {**BASE, "hand_l": (0.44, -0.10, 1.22), "hand_r": (0.33, -0.10, 0.12), "elbow_l": WIDE,
              "elbow_r": (1, 0.6, 0.2), "hips": (0.12, -0.09), "hips_turn": (0, -9, 8), "chest": (0, 13, -6),
              "neck": (-9, 8, 14), "foot_r": (STANCE, 0, 0, 18)},
    "sweep": {**BASE, "hand_l": (-0.18, -0.44, 0.12), "hand_r": (0.33, -0.10, 0.12), "elbow_l": WIDE,
              "elbow_r": (1, 0.6, 0.2), "hips": (-0.11, -0.14), "hips_turn": (0, 8, -10), "chest": (14, -9, -12),
              "neck": (10, -6, -10), "foot_l": (STANCE, 0, 0, 18)},
    "knee": _both((0.17, -0.58, 0.62), WIDE, hips=(-0.12, -0.04), hips_turn=(0, 5, 0), chest=(-5, -5, 0),
                  foot_l=(0.03, -0.38, 0.45, 25)),
    "pull": _both((0.42, -0.16, 0.42), BACK, hips=(0, -0.13), chest=(9, 0, 0), neck=(8, 0, 0)),
    "lunge": _both((0.38, -0.12, 1.20), WIDE, hips=(-0.12, -0.20), hips_turn=(0, 6, 0), chest=(0, 13, 0),
                   neck=(-4, 6, 0), foot_l=(0.42, 0, 0, 0)),
    "open": _both((0.62, -0.24, 0.62), LOW),
    "clap": _both((0.09, -0.50, 0.66), WIDE, hips=(0.09, -0.13), hips_turn=(0, -7, 0), chest=(5, 8, 0),
                  neck=(4, 8, 0), foot_r=(STANCE, 0, 0, 20)),
    "wing_up": _both((0.26, -0.34, 0.54), (1, 0, 0.75), hips=(0, -0.07), chest=(-4, 0, 0), neck=(-6, 0, 0)),
    "wing_down": _both((0.26, -0.36, 0.42), (1, 0.1, -1), hips=(0, -0.20), chest=(12, 0, 0), neck=(12, 0, 0)),
    "crouch": _both((0.40, -0.34, 0.26), WIDE, hips=(0, -0.24), chest=(14, 0, 0)),
    "wind": {**BASE, "hand_l": (-0.05, -0.46, 0.45), "hand_r": (0.42, -0.12, 0.40), "elbow_l": WIDE,
             "hips": (0, -0.20), "hips_turn": (0, 0, -18), "chest": (8, 0, -18)},
    "land": _both((0.56, -0.20, 0.50), WIDE, hips=(0, -0.20), chest=(8, 0, 0)),
    "burst": _both((0.60, -0.08, 1.12), WIDE, hips=(0, -0.10), chest=(-8, 0, 0), neck=(-8, 0, 0),
                   foot_l=(0.22, 0, 0, 0), foot_r=(0.22, 0, 0, 0)),
}

# Each move: how many beats it lasts, and its hits: the beat a pose lands on (1 is one beat after the move starts),
# the pose ("-" is its mirror), and for one arrived at through the air, "air": the degrees turned on the way.
MOVES = {
    "groove": (4, [(1, "sway"), (2, "-sway"), (3, "sway"), (4, "-sway")]),
    "point": (4, [(1, "point"), (2, "sweep"), (3, "point"), (4, "sweep")]),
    "knees": (4, [(1, "knee"), (1.5, "pull"), (2, "-knee"), (2.5, "pull"), (3, "knee"), (3.5, "pull"), (4, "-knee")]),
    "lunge": (4, [(1, "lunge"), (2, "clap"), (3, "-lunge"), (4, "-clap")]),
    "clap": (4, [(1, "open"), (2, "clap"), (3, "open"), (4, "-clap")]),
    "wings": (4, [(1, "wing_up"), (1.5, "wing_down"), (2, "wing_up"), (2.5, "wing_down"), (3, "wing_up"),
                  (3.5, "wing_down"), (4, "wing_up")]),
    "jump": (2, [(1, "crouch"), (2, "burst", {"air": 0})]),
    "spin": (4, [(1, "wind"), (2, "land", {"air": 360}), (3, "burst"), (4, "burst")]),
    "burst": (2, [(1, "crouch"), (2, "burst")]),
}


def mirror(pose: dict) -> dict:
    turned = lambda v: (v[0], -v[1], -v[2])  # noqa: E731
    out = {k: turned(pose[k]) for k in ("hips_turn", "chest", "neck")}
    out["hips"] = (-pose["hips"][0], pose["hips"][1])
    for part in ("hand", "elbow", "foot"):
        out[part + "_l"], out[part + "_r"] = pose[part + "_r"], pose[part + "_l"]
    return out


def as_list(moves) -> list:
    return [moves] if isinstance(moves, str) else moves


def problem(moves, bpm=120, size=1.0, side="left", back=True) -> str | None:
    """What is wrong with a dance beat's fields, in words, or None."""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    moves = as_list(moves)
    if not isinstance(moves, (list, tuple)) or not moves or any(not isinstance(m, str) or m not in MOVES for m in moves):
        return f'dance needs "moves", a list with names from {", ".join(MOVES)}'
    if not number(bpm) or not BPM[0] <= bpm <= BPM[1]:
        return f'dance takes "bpm", the music\'s beats a minute, {BPM[0]} to {BPM[1]} (120 unless said)'
    if not number(size) or not SIZE[0] <= size <= SIZE[1]:
        return f'dance takes "size", how big the body moves, {SIZE[0]} to {SIZE[1]} (1 unless said)'
    if side not in ("left", "right"):
        return 'dance takes "side": "left" or "right", the arm or leg that leads (the character\'s own)'
    if not isinstance(back, bool):
        return 'dance takes "back": true or false (they come back to standing on the last beat)'
    return None


def beats_of(moves, back=True) -> int:
    """How many beats the moves take once through, with the beat that brings the dancer back to standing."""
    return sum(MOVES[m][0] for m in as_list(moves)) + (1 if back else 0)


def plan(moves, beats: int | None = None, side="left", back=True) -> list[dict]:
    """The hits of a dance: [{"beat", "move", "pose", "air"}], in order, `pose` None for the return to standing. With
    `beats` the moves go round until they are used up; a move done again leads with the other side."""
    moves = as_list(moves)
    beats = beats_of(moves, back) if beats is None else beats
    last = beats - (1 if back else 0)
    if last < 1:
        raise ValueError(f"a dance needs {2 if back else 1} beats or more, and this one has {beats}")
    hits, start, i, done = [], 0, 0, {}
    while start < last:
        name = moves[i % len(moves)]
        flip = (done.get(name, 0) % 2 == 1) != (side == "right")
        for at, pose, *more in MOVES[name][1]:
            if start + at <= last:
                p = POSES[pose.lstrip("-")]
                other = pose.startswith("-") != flip
                air = more[0]["air"] if more else None
                hits.append({"beat": start + at, "move": name, "pose": mirror(p) if other else p,
                             "air": -air if air and flip else air})
        done[name] = done.get(name, 0) + 1
        start, i = start + MOVES[name][0], i + 1
    if back:
        hits.append({"beat": last + 1, "move": "stand", "pose": None, "air": None})
    return hits


def smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def snap(u: float, over: float = 1.3) -> float:
    """Off softly, a little past the mark and back onto it by 1: the snap of a hit."""
    u = min(1.0, max(0.0, u))
    u = 0.45 * u + 0.55 * smooth(u) - 1
    return 1 + u * u * ((over + 1) * u + over)


def travel(gap: float) -> float:
    """How many beats before a hit the body sets off for it, `gap` beats after the one before."""
    return min(0.8, gap)


def perform(p, f0: int, f1: int | None = None, moves=("groove",), bpm: float = 120, size: float = 1.0,
            side: str = "left", back: bool = True) -> int:
    """Dance from f0 (a beat of the music) until f1, or once through the moves. Returns the frame of the last hit.
    Keys the pelvis, chest, neck, arms and feet on every frame, and leaves the face to other beats. An event
    `dance_hit` marks each pose as it lands."""
    import bpy
    import numpy as np
    from mathutils import Euler, Vector

    from kit import R, key, n

    said = problem(moves, bpm, size, side, back)
    if said:
        raise ValueError(said)
    p._need("stand", "dance", dancing=True)
    if p.busy:
        raise ValueError(f"{p.id} is carrying something: put it down before the dance")
    fps = bpy.context.scene.render.fps
    beat = 60.0 / bpm * fps  # in frames, not whole: the hits stay on the music however long it goes on
    whole = None if f1 is None else int((f1 - f0) / beat + 1e-6)
    hits = plan(moves, whole, side, back)

    legs = p.thigh + p.shin
    small = legs / 0.97 if p.desc.get("model") else 1.0  # the poses' floor distances are the clay cast's
    bones = p.rig.data.bones
    reach = {s: 0.985 * (bones["upper." + sd].length + bones["fore." + sd].length) for s, sd in ((1, "L"), (-1, "R"))}

    def limbs(pose):
        """A pose on this body: each hand from its own shoulder, in its own arm's length."""
        out = {}
        for s, k in ((1, "l"), (-1, "r")):
            hand = Vector(pose["hand_" + k])
            if p.desc.get("model"):
                hand = Vector(p.SH[1]) + (hand - Vector((0.3, 0, 0.6))) * p.arm
            fx, fy, fz, tip = pose["foot_" + k]
            out[s] = {"hand": np.array(hand), "elbow": np.array(pose["elbow_" + k], float),
                      "foot": np.array([STANCE * small + (fx - STANCE) * small * size, fy * small, fz * small * size]),
                      "tip": float(tip), "out": 10.0}
        body = np.array([pose["hips"][0] * small * size, pose["hips"][1] * small * size,
                         *(np.array(pose["hips_turn"], float) * size), *(np.array(pose["chest"], float) * size),
                         *(np.array(pose["neck"], float) * size)])
        return {"body": body, 1: out[1], -1: out[-1]}

    bpy.context.scene.frame_set(f0)
    now, yaw0, at = p._hands_now(f0), p.yaw, p.at.copy()
    degrees = lambda e: [math.degrees(x) for x in e]  # noqa: E731
    home = {s: p._foot_spot(s, "stand") for s in (1, -1)}

    def own(s):
        """Where a foot stands now, from under its hip in the body's own directions."""
        d = p.foot_at[s] - Vector((at.x, at.y, 0))
        c, sn = math.cos(yaw0), math.sin(yaw0)
        x, y = c * d.x + sn * d.y, -sn * d.x + c * d.y
        return np.array([(x - home[s].x) * s, y - home[s].y, 0.0])

    neck = degrees(p.neck.rotation_euler)
    start = {"body": np.array([p.hips.location.x, p.height - p.stand_h, *degrees(p.hips.rotation_euler),
                               *degrees(p.spine.rotation_euler), *neck])}
    stand = {"body": np.array([0, 0, 0, 0, 0, p.spine_pitch, 0, 0, p.neck_pitch, 0, 0], float)}
    for s in (1, -1):
        hand, pole = now[s]
        turned = math.degrees(math.atan2(math.sin(p.foot_yaw[s] - yaw0), math.cos(p.foot_yaw[s] - yaw0))) * s
        start[s] = {"hand": np.array([hand.x * s, hand.y, hand.z]), "elbow": np.array(pole, float),
                    "foot": own(s), "tip": 0.0, "out": turned}
        hand, pole = p._down(s)
        stand[s] = {"hand": np.array([hand.x * s, hand.y, hand.z]), "elbow": np.array(pole, float),
                    "foot": np.zeros(3), "tip": 0.0, "out": 0.0}
    stops = [{"beat": 0.0, "at": start, "air": None}]
    stops += [{"beat": h["beat"], "at": limbs(h["pose"]) if h["pose"] else stand, "air": h["air"]} for h in hits]
    end = stops[-1]["beat"]
    last = f0 + int(round(end * beat))

    def foot(a, b, u):
        """A foot on its way from one stop to the next: (x, y, z), tip, out. Up first, across, then down."""
        go = smooth((u - 0.15) / 0.7)
        spot = a["foot"] + (b["foot"] - a["foot"]) * go
        far = float(np.linalg.norm(b["foot"][:2] - a["foot"][:2]))
        turned = abs(b["out"] - a["out"])
        lift = 0.0
        if far > 0.004 or turned > 1:
            lift = max(0.035, min(0.08, 0.35 * far)) * math.sin(math.pi * min(1.0, max(0.0, u)))
        return spot, lift, a["tip"] + (b["tip"] - a["tip"]) * go, a["out"] + (b["out"] - a["out"]) * go

    steps = lambda a, b, s: (float(np.linalg.norm(b[s]["foot"][:2] - a[s]["foot"][:2])) > 0.004  # noqa: E731
                             or abs(b[s]["out"] - a[s]["out"]) > 1)
    p.hand_shape(f0, f0 + n(6), "relaxed")
    yaw, i, rows = yaw0, 1, []
    for f in range(f0, last + 1):
        t = min(end, (f - f0) / beat)
        while i < len(stops) - 1 and t > stops[i]["beat"]:
            yaw += R(stops[i]["air"] or 0)
            i += 1
        a, b, air = stops[i - 1]["at"], stops[i]["at"], stops[i]["air"]
        window = travel(stops[i]["beat"] - stops[i - 1]["beat"])
        u = min(1.0, max(0.0, (t - (stops[i]["beat"] - window)) / window))
        hop, facing = 0.0, yaw
        if air is not None:  # as high as that long in the air takes a body, off the floor the whole way
            seconds = window * 60.0 / bpm
            hop = min(0.30, 9.81 * seconds ** 2 / 8) * 4 * u * (1 - u) * small
            facing = yaw + R(air) * smooth(u)
        v = a["body"] + (b["body"] - a["body"]) * snap(u)
        ride = min(1.0, t, end - t) if back else min(1.0, t)  # the bounce comes in with the first beat
        drop = -0.028 * small * size * max(0.0, ride) * (0.5 + 0.5 * math.cos(2 * math.pi * t))

        feet = {}
        both = air is None and steps(a, b, 1) and steps(a, b, -1)
        first = -1 if a["body"][0] >= 0 else 1  # the foot with less weight on it goes first
        for s in (1, -1):
            mine = u if not both else (min(1.0, u * 2) if s == first else max(0.0, u * 2 - 1))
            spot, lift, tip, out = foot(a[s], b[s], mine)
            if air is not None:
                lift, tip = hop, tip + 22 * math.sin(math.pi * u)
            # (tipped about its ankle, the foot's toes would go into the floor: the ankle rises by what they sink)
            z = home[s].z + spot[2] + lift + math.sin(R(max(0.0, tip))) * p.foot_len * 0.8
            feet[s] = (Vector((home[s].x + spot[0] * s, home[s].y + spot[1], z)), tip, out)

        sway, height, room = float(v[0]), p.stand_h + float(v[1]) + drop + hop, 0.0
        turn = Euler([R(x) for x in v[2:5]])
        for s in (1, -1):  # how much lower both legs need it
            joint = turn.to_matrix() @ Vector((p.hip_at.x * s, p.hip_at.y, p.hip_at.z))
            ankle = feet[s][0]
            flat = math.hypot(sway + joint.x - ankle.x, joint.y - ankle.y)
            tall = math.sqrt(max(0.0, (0.99 * legs) ** 2 - flat ** 2))
            room = max(room, height - (ankle.z + tall - joint.z))
        rows.append((f, facing, sway, height, turn, v, feet, a, b, u, room))

    # (a foot leaving the floor frees its leg from one frame to the next: the pelvis comes down before that and up
    # after it, over a tenth of a second each way, and still never higher than the legs can hold)
    w = max(1, round(0.1 * fps))
    room = np.pad([row[-1] for row in rows], 2 * w, mode="edge")
    most = np.array([room[k:k + 2 * w + 1].max() for k in range(len(room) - 2 * w)])
    eased = np.convolve(most, np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
    for (f, facing, sway, height, turn, v, feet, a, b, u, _), lower in zip(rows, eased, strict=True):
        height -= float(lower)
        key(p.root, "location", f, (at.x, at.y, 0))
        key(p.root, "rotation_euler", f, (0, 0, facing))
        key(p.hips, "location", f, (sway, 0, height))
        key(p.hips, "rotation_euler", f, turn)
        key(p.spine, "rotation_euler", f, [R(x) for x in v[5:8]])
        key(p.neck, "rotation_euler", f, [R(x) for x in v[8:11]])
        for s in (1, -1):
            spot, tip, out = feet[s]
            p._foot_key(s, f, p._world(spot, at, facing), facing + R(out) * s, pitch=tip)
        for s in (1, -1):
            ha, hb = a[s]["hand"], b[s]["hand"]
            hand = ha + (hb - ha) * snap(u)
            # (a hand on its way up or down swings out and forward, round the face)
            swing = 0.30 * p.arm * min(1.0, abs(hb[2] - ha[2]) / 0.8) * math.sin(math.pi * u)
            hand = Vector((hand[0] + 0.8 * swing, hand[1] - swing, hand[2]))
            shoulder = Vector((p.SH[s].x * s, p.SH[s].y, p.SH[s].z))
            if (hand - shoulder).length > reach[s]:
                hand = shoulder + (hand - shoulder).normalized() * reach[s]
            elbow = a[s]["elbow"] + (b[s]["elbow"] - a[s]["elbow"]) * smooth(u)
            p._arm_key(s, f, p._mirror(hand, s), p._mirror(elbow, s), free=True)
    p.yaw, p.height = facing, height
    p.arm_pose, p.dance_held = "down", not back
    p.events += [{"frame": f0 + int(round(h["beat"] * beat)), "kind": "dance_hit", "move": h["move"], "beat": h["beat"]}
                 for h in hits]
    p.moves.append(("dance", f0, last))
    return last
