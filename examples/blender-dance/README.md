# Dance (Blender shot spec)

A 14.5 s vertical film of one clay character dancing, built from `spec.json`. One `dance` beat names seven moves and
the tempo; the kit works out the steps, the weight, the jump and the arms.

```bash
uv run tools/blender_render.py check  examples/blender-dance/spec.json
uv run tools/blender_render.py render examples/blender-dance/spec.json
```

Needs Blender 4.2 or later. Output lands in `out/` (gitignored).

```json
{"at": 0.5, "do": "dance", "moves": ["groove", "point", "knees", "lunge", "wings", "spin", "burst"], "bpm": 120, "back": false}
```

- **The beat is the clock.** `at` is a beat of the music. The dancer sets off there and the first pose lands one beat
  later, so every hit falls on `at` plus a whole or half number of beats.
- **Sound on the hits.** Each pose sends a `dance_hit` event as it lands. Here a named sound of two low tones plays on
  each one, as a stand-in for a drum.
- **Your own track:** find its tempo and the time of a beat, put them in `bpm` and `at`, drop the `sounds` block, and
  add the music to the finished film with FFmpeg.

The moves, the fields and the limits: `.claude/skills/blender/SKILL.md` and
[Dancing](../../docs/blender/characters.md#dancing).
