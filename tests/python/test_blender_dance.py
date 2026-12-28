"""The dance verb of a shot spec: its plan, read without Blender, and the body it moves, checked in Blender."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'lib' / 'blender'))
import blender_render
import dance


def have_blender():
    binary = next((c for c in blender_render.blender_candidates() if Path(c).exists()), None)
    return bool(binary) and blender_render.blender_version(binary)[0] >= blender_render.MIN_VERSION


class DancePlanTests(unittest.TestCase):
    def test_every_move_lands_inside_its_beats_on_poses_that_exist(self):
        for name, (beats, hits) in dance.MOVES.items():
            at = [h[0] for h in hits]
            self.assertEqual(at, sorted(set(at)), name)
            self.assertGreaterEqual(at[0], 1, name)
            self.assertEqual(at[-1], beats, name)  # the last hit is where the next move sets off
            for hit in hits:
                self.assertIn(hit[1].lstrip('-'), dance.POSES, name)
        for name, pose in dance.POSES.items():
            self.assertEqual(set(pose), set(dance.FIELDS), name)
            self.assertEqual(dance.mirror(dance.mirror(pose)), pose, name)

    def test_moves_go_round_and_lead_with_the_other_side_the_second_time(self):
        hits = dance.plan('point', beats=9)
        self.assertEqual([h['beat'] for h in hits], list(range(1, 10)))
        self.assertEqual(hits[0]['pose'], dance.POSES['point'])
        self.assertEqual(hits[4]['pose'], dance.mirror(dance.POSES['point']))
        self.assertIsNone(hits[-1]['pose'])  # back on their feet
        right = dance.plan('point', side='right', back=False)
        self.assertEqual(right[0]['pose'], dance.mirror(dance.POSES['point']))
        self.assertEqual(len(right), 4)

    def test_a_dance_cut_short_stops_on_a_beat_it_has(self):
        self.assertEqual([h['beat'] for h in dance.plan(['knees'], beats=3)], [1, 1.5, 2, 3])
        with self.assertRaisesRegex(ValueError, '2 beats or more'):
            dance.plan(['knees'], beats=1)

    def test_a_second_spin_turns_the_other_way(self):
        turns = [h['air'] for h in dance.plan(['spin', 'spin']) if h['air']]
        self.assertEqual(turns, [360, -360])

    def test_mistakes_are_named(self):
        self.assertIsNone(dance.problem(['spin'], 120))
        for fields, said in (({'moves': ['moonwalk']}, 'wings'), ({'moves': []}, 'list'), ({'moves': None}, 'list'),
                             ({'moves': ['spin'], 'bpm': 400}, '180'), ({'moves': ['spin'], 'bpm': True}, 'bpm'),
                             ({'moves': ['spin'], 'size': 3}, 'size'), ({'moves': ['spin'], 'side': 'up'}, 'left'),
                             ({'moves': ['spin'], 'back': 1}, 'true or false')):
            self.assertIn(said, dance.problem(**fields))


@unittest.skipUnless(have_blender() and shutil.which('ffmpeg'), 'Blender and FFmpeg required')
class DanceInBlenderTests(unittest.TestCase):
    def compile(self, beats, dur, body=None, fps=30, **cast):
        with tempfile.TemporaryDirectory() as tmp:
            spec = {'fps': fps, 'cast': [{'id': 'dev', 'posture': 'stand', 'at': [2.4, 1.0], **(body or {}), **cast}],
                    'shots': [{'id': 'A', 'dur': dur, 'type': 'fixed', 'cam': [2.4, -3.9, 1.3], 'aim': [2.4, 1, 1.35],
                               'lens': 26}], 'beats': beats}
            path = Path(tmp) / 'spec.json'
            path.write_text(json.dumps(spec))
            checks = blender_render.run_compiler(path, Path(tmp) / 'out', 'check', '480x270', None)
            return checks, json.loads((Path(tmp) / 'out' / 'events.json').read_text())['events']

    def assertDances(self, checks):
        self.assertTrue(checks['passed'], checks.get('body_problems', checks))
        self.assertLess(checks['ik_max_error_m'], 0.005)     # every pose is one this body can make
        self.assertLessEqual(checks['foot_slide_m'], 0.005)  # a foot moves only while it is off the floor
        self.assertLessEqual(checks['hand_in_body_m'], 0.03)

    def test_every_move_passes_and_lands_on_the_beat(self):
        checks, events = self.compile([{'at': 0.5, 'do': 'dance', 'moves': list(dance.MOVES), 'bpm': 124}], 17)
        self.assertDances(checks)
        hits = [e for e in events if e['kind'] == 'dance_hit']
        self.assertEqual(len(hits), len(dance.plan(list(dance.MOVES))))
        for e in hits:
            self.assertAlmostEqual(e['t'], 0.5 + e['beat'] * 60 / 124, delta=0.018)  # half a frame, all the way through

    def test_the_example_passes_its_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            checks = blender_render.run_compiler(ROOT / 'examples' / 'blender-dance' / 'spec.json', Path(tmp), 'check',
                                                 '270x480', None)
            self.assertDances(checks)

    def test_other_bodies_tempos_and_sizes_pass(self):
        moves = ['lunge', 'spin', 'knees']
        for build, bpm, size, fps in (('broad', 180, 1.2, 24), ('slim', 70, 1.2, 30), ('average', 150, 0.6, 60)):
            with self.subTest(build=build, bpm=bpm):
                checks, _ = self.compile([{'at': 0.2, 'do': 'dance', 'moves': moves, 'bpm': bpm, 'size': size}],
                                         13 * 60 / bpm + 0.6, {'body': {'build': build}}, fps, facing=40)
                self.assertDances(checks)

    def test_a_dance_joins_a_walk_on_either_side(self):
        checks, _ = self.compile([{'at': 0.1, 'do': 'walk', 'to': [2.4, 0.6], 'facing': 0, 'until': 2.4},
                                  {'at': 2.5, 'do': 'dance', 'moves': ['groove', 'spin'], 'until': 7.0},
                                  {'at': 7.1, 'do': 'walk', 'to': [2.4, 1.6], 'until': 10}], 10.5, at=[2.4, 2.0])
        self.assertDances(checks)

    def test_a_held_pose_takes_another_dance_and_refuses_a_walk(self):
        held = [{'at': 0.2, 'do': 'dance', 'moves': 'burst', 'back': False}]
        checks, _ = self.compile([*held, {'at': 2.2, 'do': 'dance', 'moves': 'point'}], 5.5)
        self.assertDances(checks)
        with self.assertRaisesRegex(RuntimeError, 'holding the last pose'):
            self.compile([*held, {'at': 2, 'do': 'walk', 'to': [2, 1]}], 3)

    def test_someone_sitting_is_told_to_stand_up(self):
        with self.assertRaisesRegex(RuntimeError, 'stand_up first'):
            self.compile([{'at': 0.2, 'do': 'dance', 'moves': 'groove'}], 3, posture='sit')


if __name__ == '__main__':
    unittest.main()
