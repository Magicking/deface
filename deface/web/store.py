"""On-disk project layout and the rules deciding which boxes get anonymized in each frame.

Layout, below the output directory (default: <videos dir>/outputs):

    .deface-web/project.json        settings, keep flag and label per person
    .deface-web/people.json         people found by clustering tracks across clips
    .deface-web/<NN>/proxy.mp4      small H.264 copy for browser playback
    .deface-web/<NN>/tracks.json    detections grouped into tracks (source pixel coordinates)
    .deface-web/<NN>/emb.npz        face embeddings sampled along tracks
    .deface-web/<NN>/edits.json     user decisions: track overrides, splits, manual boxes
    .deface-web/thumbs/<NN>_t<id>.jpg
    <video name>_anonymized.mp4     rendered outputs

Edits (edits.json):
    overrides: {"<track>.<segment>": "keep" | "blur" | "drop"}
    splits:    {"<track>": [frame, ...]}   a track is cut into segments starting at these frames
    manual:    [{"id", "start", "end", "kf": [[frame, x1, y1, x2, y2], ...]}]  extra boxes to anonymize
    keep_people: ["<person id>", ...]   people kept visible in this clip only

Decision for a track segment: override, else "keep" if its person is kept (in this clip via
edits.keep_people, or in all clips via project.json), else anonymized,
unless no detection of the track reaches the score threshold (then it is treated as noise).
"""

import bisect
import json
import os
import re
import tempfile
import threading

import numpy as np


VIDEO_EXTS = ('.mp4', '.mov', '.mkv', '.avi', '.m4v', '.webm')
WORK_DIRNAME = '.deface-web'

DEFAULT_SETTINGS = {
    'threshold': 0.2,        # minimum detection score for a track to be anonymized by default
    'mask_scale': 1.3,       # enlarge detected boxes (manual boxes are used as drawn)
    'replacewith': 'blur',   # blur | mosaic | solid
    'ellipse': True,
    'mosaicsize': 20,
    'crf': 16,
    'preset': 'medium',
}

STATES = ('keep', 'blur', 'drop')

_lock = threading.RLock()


def write_json(path, data):
    """Atomic JSON write (temp file + rename)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.tmp-', suffix='.json')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(data, f, separators=(',', ':'))
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


class Project:
    def __init__(self, root, out_dir=None):
        self.root = os.path.abspath(root)
        self.out = os.path.abspath(out_dir) if out_dir else os.path.join(self.root, 'outputs')
        self.work = os.path.join(self.out, WORK_DIRNAME)
        self.videos = sorted(
            f for f in os.listdir(self.root)
            if f.lower().endswith(VIDEO_EXTS) and not f.startswith('.')
            and os.path.isfile(os.path.join(self.root, f))
        )
        if not self.videos:
            raise ValueError(f'No videos found in {self.root}')
        os.makedirs(self.thumbs_dir, exist_ok=True)

    # Paths
    def key(self, i):
        return f'{i + 1:02d}'

    def src(self, i):
        return os.path.join(self.root, self.videos[i])

    def vdir(self, i):
        return os.path.join(self.work, self.key(i))

    def proxy_path(self, i):
        return os.path.join(self.vdir(i), 'proxy.mp4')

    def tracks_path(self, i):
        return os.path.join(self.vdir(i), 'tracks.json')

    def emb_path(self, i):
        return os.path.join(self.vdir(i), 'emb.npz')

    def edits_path(self, i):
        return os.path.join(self.vdir(i), 'edits.json')

    def output_path(self, i):
        root, _ = os.path.splitext(self.videos[i])
        return os.path.join(self.out, f'{root}_anonymized.mp4')

    @property
    def thumbs_dir(self):
        return os.path.join(self.work, 'thumbs')

    @property
    def project_path(self):
        return os.path.join(self.work, 'project.json')

    @property
    def people_path(self):
        return os.path.join(self.work, 'people.json')

    # Data
    def load_project(self):
        data = read_json(self.project_path, {}) or {}
        data['settings'] = {**DEFAULT_SETTINGS, **data.get('settings', {})}
        data.setdefault('people', {})  # person id -> {"keep": bool, "label": str}
        return data

    def save_project(self, data):
        with _lock:
            write_json(self.project_path, data)

    def update_project(self, fn):
        """Read-modify-write project.json under the lock"""
        with _lock:
            data = self.load_project()
            fn(data)
            write_json(self.project_path, data)
            return data

    def load_people(self):
        return read_json(self.people_path, {'people': []})

    def load_tracks(self, i):
        return read_json(self.tracks_path(i))

    def load_edits(self, i):
        edits = read_json(self.edits_path(i), {}) or {}
        edits.setdefault('overrides', {})
        edits.setdefault('splits', {})
        edits.setdefault('manual', [])
        edits.setdefault('keep_people', [])
        return edits

    def save_edits(self, i, edits):
        with _lock:
            write_json(self.edits_path(i), clean_edits(edits))

    def analyzed(self, i):
        return os.path.exists(self.tracks_path(i)) and os.path.exists(self.proxy_path(i))

    def person_of_tracks(self, i):
        """track id -> person id for clip i"""
        key = self.key(i)
        result = {}
        for p in self.load_people()['people']:
            for clip, tid in p['members']:
                if clip == key:
                    result[tid] = p['id']
        return result


def clean_edits(edits):
    """Validate and normalize an edits document coming from the browser"""
    overrides = {}
    for k, v in (edits.get('overrides') or {}).items():
        if v in STATES:
            tid, _, seg = str(k).partition('.')
            overrides[f'{int(tid)}.{int(seg or 0)}'] = v
    splits = {}
    for k, frames in (edits.get('splits') or {}).items():
        frames = sorted({int(f) for f in frames})
        if frames:
            splits[str(int(k))] = frames
    manual = []
    for n, m in enumerate(edits.get('manual') or []):
        kf = sorted(
            ([int(k[0])] + [float(v) for v in k[1:5]] for k in m.get('kf', []) if len(k) >= 5),
            key=lambda k: k[0]
        )
        kf = [k for k in kf if k[3] > k[1] and k[4] > k[2]]
        if not kf:
            continue
        start = int(m.get('start', kf[0][0]))
        end = int(m.get('end', kf[-1][0]))
        if end < start:
            start, end = end, start
        manual.append({'id': int(m.get('id', n + 1)), 'start': start, 'end': end, 'kf': kf})
    keep_people = sorted({str(p) for p in (edits.get('keep_people') or []) if re.fullmatch(r'p\d+', str(p))})
    return {'overrides': overrides, 'splits': splits, 'manual': manual, 'keep_people': keep_people}


# Geometry helpers

def interp_boxes(rows, frame):
    """rows: list of [frame, x1, y1, x2, y2, ...] sorted by frame. Linear interpolation, held at the ends."""
    frames = [r[0] for r in rows]
    j = bisect.bisect_left(frames, frame)
    if j < len(rows) and frames[j] == frame:
        return list(rows[j][1:5])
    if j == 0:
        return list(rows[0][1:5])
    if j == len(rows):
        return list(rows[-1][1:5])
    a, b = rows[j - 1], rows[j]
    t = (frame - a[0]) / (b[0] - a[0])
    return [a[k] + (b[k] - a[k]) * t for k in range(1, 5)]


def segment_of(splits, frame):
    """Index of the segment of a track containing frame, given its sorted split frames"""
    return bisect.bisect_right(splits, frame)


def track_state(track, seg, edits, person, project_people, threshold):
    """Resolved state of one track segment: 'keep', 'blur', 'drop' or 'noise'"""
    ov = edits['overrides'].get(f'{track["id"]}.{seg}')
    if ov:
        return ov
    if person is not None and (person in edits.get('keep_people', ())
                               or project_people.get(person, {}).get('keep')):
        return 'keep'
    if track['max_score'] < threshold:
        return 'noise'
    return 'blur'


def frame_plan(project, i, settings=None, only_frame=None):
    """
    Boxes to anonymize per frame for clip i: dict frame -> (tracked boxes (N, 5), manual boxes (M, 5)).
    Box rows are x1, y1, x2, y2, score in source pixels. With only_frame, just that frame is planned.
    """
    proj = project.load_project()
    settings = settings or proj['settings']
    tracks = project.load_tracks(i)
    edits = project.load_edits(i)
    persons = project.person_of_tracks(i)
    threshold = float(settings['threshold'])
    plan = {}

    def add(frame, box, score, manual):
        entry = plan.setdefault(frame, ([], []))
        entry[1 if manual else 0].append(list(box) + [score])

    for t in tracks['tracks']:
        splits = edits['splits'].get(str(t['id']), [])
        rows = t['boxes']
        states = {}
        lo, hi = t['start'], t['end']
        if only_frame is not None:
            lo, hi = max(lo, only_frame), min(hi, only_frame)
        for frame in range(lo, hi + 1):
            seg = segment_of(splits, frame)
            if seg not in states:
                states[seg] = track_state(t, seg, edits, persons.get(t['id']), proj['people'], threshold)
            if states[seg] == 'blur':
                add(frame, interp_boxes(rows, frame), t['max_score'], False)

    for m in edits['manual']:
        lo, hi = m['start'], m['end']
        if only_frame is not None:
            lo, hi = max(lo, only_frame), min(hi, only_frame)
        for frame in range(lo, hi + 1):
            add(frame, interp_boxes(m['kf'], frame), 1.0, True)

    return {
        f: (np.asarray(a, dtype=np.float32).reshape(-1, 5), np.asarray(b, dtype=np.float32).reshape(-1, 5))
        for f, (a, b) in plan.items()
    }
