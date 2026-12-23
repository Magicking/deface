import json
import os

import numpy as np
import pytest

from deface.web import store
from deface.web.analyze import Tracker
from deface.web.store import Project, clean_edits, frame_plan, interp_boxes, segment_of


def test_interp_boxes():
    rows = [[0, 0, 0, 10, 10, 0.9], [10, 10, 0, 20, 10, 0.9]]
    assert interp_boxes(rows, 0) == [0, 0, 10, 10]
    assert interp_boxes(rows, 5) == [5, 0, 15, 10]
    assert interp_boxes(rows, -3) == [0, 0, 10, 10]
    assert interp_boxes(rows, 99) == [10, 0, 20, 10]


def test_segment_of():
    assert segment_of([], 5) == 0
    assert segment_of([10, 20], 9) == 0
    assert segment_of([10, 20], 10) == 1
    assert segment_of([10, 20], 25) == 2


def test_tracker_links_across_gaps_and_splits_far_faces():
    tr = Tracker(max_gap=3)
    face = np.array([[100, 100, 150, 160, 0.9]], dtype=np.float32)
    other = np.array([[600, 100, 650, 160, 0.8]], dtype=np.float32)
    tr.update(0, face)
    tr.update(1, np.concatenate([face + [2, 0, 2, 0, 0], other]))
    tr.update(4, face + [6, 0, 6, 0, 0])   # gap of 3 frames: same track
    tr.update(9, face)                     # gap of 5 frames: new track
    ids = [len(t['boxes']) for t in tr.tracks]
    assert ids == [3, 1, 1]
    assert tr.tracks[0]['start'] == 0 and tr.tracks[0]['end'] == 4


def test_clean_edits_drops_invalid():
    e = clean_edits({
        'overrides': {'3': 'keep', '4.1': 'drop', '5.0': 'nonsense'},
        'splits': {'4': [20, 10, 10]},
        'manual': [
            {'id': 1, 'start': 30, 'end': 10, 'kf': [[10, 0, 0, 5, 5]]},
            {'id': 2, 'kf': [[10, 5, 5, 0, 0]]},  # empty box: dropped
        ],
    })
    assert e['overrides'] == {'3.0': 'keep', '4.1': 'drop'}
    assert e['splits'] == {'4': [10, 20]}
    assert len(e['manual']) == 1 and e['manual'][0]['start'] == 10 and e['manual'][0]['end'] == 30


@pytest.fixture
def project(tmp_path):
    (tmp_path / 'clip.mp4').write_bytes(b'')
    p = Project(str(tmp_path))
    tracks = [
        {'id': 1, 'start': 0, 'end': 4, 'max_score': 0.9, 'boxes': [[0, 0, 0, 10, 10, 0.9], [4, 40, 0, 50, 10, 0.9]]},
        {'id': 2, 'start': 0, 'end': 1, 'max_score': 0.15, 'boxes': [[0, 100, 100, 110, 110, 0.15], [1, 100, 100, 110, 110, 0.15]]},
        {'id': 3, 'start': 0, 'end': 3, 'max_score': 0.8, 'boxes': [[f, 200, 200, 220, 220, 0.8] for f in range(4)]},
    ]
    store.write_json(p.tracks_path(0), {'width': 640, 'height': 480, 'fps': 30, 'nframes': 5, 'tracks': tracks})
    store.write_json(p.people_path, {'people': [{'id': 'p1', 'members': [['01', 3]]}]})
    return p


def boxes(plan, f):
    tracked, manual = plan.get(f, (np.empty((0, 5)), np.empty((0, 5))))
    return sorted(int(b[0]) for b in tracked), sorted(int(b[0]) for b in manual)


def test_frame_plan_defaults(project):
    plan = frame_plan(project, 0)
    # Track 1 blurred with gap interpolation, track 2 below threshold, track 3 blurred (person not kept)
    assert boxes(plan, 2) == ([20, 200], [])
    assert boxes(plan, 0) == ([0, 200], [])


def test_frame_plan_precedence(project):
    project.update_project(lambda d: d['people'].update({'p1': {'keep': True}}))
    project.save_edits(0, {
        'overrides': {'2.0': 'blur', '1.1': 'drop', '3.1': 'blur'},
        'splits': {'1': [3], '3': [2]},
        'manual': [{'id': 1, 'start': 1, 'end': 2, 'kf': [[1, 300, 300, 320, 320]]}],
    })
    plan = frame_plan(project, 0)
    # frame 0: track 1 (blur), track 2 forced blur, track 3 seg 0 kept via person
    assert boxes(plan, 0) == ([0, 100], [])
    # frame 2: track 1 seg 0, track 3 seg 1 forced blur over the kept person, manual box
    assert boxes(plan, 2) == ([20, 200], [300])
    # frame 3: track 1 seg 1 dropped, track 3 seg 1 blurred
    assert boxes(plan, 3) == ([200], [])
    assert 4 not in plan


def test_frame_plan_single_frame_matches_full(project):
    project.save_edits(0, {'manual': [{'id': 1, 'start': 1, 'end': 3, 'kf': [[1, 300, 300, 320, 320]]}]})
    full = frame_plan(project, 0)
    for f in range(6):
        one = frame_plan(project, 0, only_frame=f)
        assert set(one) <= {f}
        assert boxes(one, f) == boxes(full, f)


def test_keep_person_in_this_clip_only(project, tmp_path):
    (tmp_path / 'clip2.mp4').write_bytes(b'')
    p = Project(str(tmp_path))
    store.write_json(p.tracks_path(1), json.load(open(p.tracks_path(0))))
    store.write_json(p.people_path, {'people': [{'id': 'p1', 'members': [['01', 3], ['02', 3]]}]})
    p.save_edits(0, {'keep_people': ['p1', 'bogus', 'p1']})
    assert p.load_edits(0)['keep_people'] == ['p1']
    # Kept in clip 01 only: track 3 gone there, still anonymized in clip 02
    assert boxes(frame_plan(p, 0), 2) == ([20], [])
    assert boxes(frame_plan(p, 1), 2) == ([20, 200], [])
    # A track override still wins over the per-clip keep
    p.save_edits(0, {'keep_people': ['p1'], 'overrides': {'3.0': 'blur'}})
    assert boxes(frame_plan(p, 0), 2) == ([20, 200], [])
