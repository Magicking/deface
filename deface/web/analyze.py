"""Analysis pass for the web editor: browser proxy, face detection, tracking, embeddings, people clustering.

Run for one clip with: python -m deface.web.analyze VIDEOS_DIR --index N [--out OUT_DIR]
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import cv2

from deface.centerface import CenterFace
from deface.keep import iou, _assign, _padded_crop
from deface.recognition import FaceRecognizer, DEFAULT_MATCH_THRESH
from deface.web.store import Project, write_json, read_json


DET_THRESH = 0.1        # stored detections; the editor's threshold setting filters tracks above this
MAX_GAP = 15            # frames a track may miss detections and still continue
MATCH_IOU = 0.2
EMB_EVERY = 6           # embed a track's face every N frames
EMB_MIN_SCORE = 0.3
EMB_MIN_SIZE = 28       # px, in analysis resolution
CLUSTER_THRESH = max(DEFAULT_MATCH_THRESH, 0.5)
ANALYSIS_LONG_SIDE = 1440
PROXY_LONG_SIDE = 960
THUMB_MIN_SCORE = 0.15  # tracks below this and shorter than THUMB_MIN_LEN get no thumbnail
THUMB_MIN_LEN = 5


def even(v):
    return max(2, int(round(v / 2)) * 2)


def probe(path):
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path],
        check=True, capture_output=True, text=True
    ).stdout
    info = json.loads(out)
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    has_audio = any(s['codec_type'] == 'audio' for s in info['streams'])
    w, h = int(video['width']), int(video['height'])
    rotation = 0
    for sd in video.get('side_data_list', []):
        if 'rotation' in sd:
            rotation = int(sd['rotation'])
    if abs(rotation) % 180 == 90:  # ffmpeg autorotates when decoding
        w, h = h, w
    num, den = (int(v) for v in video.get('avg_frame_rate', '0/1').split('/'))
    if not num or not den:
        num, den = (int(v) for v in video['r_frame_rate'].split('/'))
    fps = num / den
    duration = float(video.get('duration') or info['format'].get('duration') or 0)
    nframes = int(video.get('nb_frames') or round(duration * fps))
    return {'width': w, 'height': h, 'fps': fps, 'nframes': nframes, 'duration': duration, 'has_audio': has_audio}


def scaled_size(w, h, long_side):
    s = min(1.0, long_side / max(w, h))
    return even(w * s), even(h * s)


def progress(done, total, stage):
    print(json.dumps({'progress': done, 'total': total, 'stage': stage}), flush=True)


def match_scores(boxes, last):
    """IoU between detections and the last boxes of active tracks, with a center-distance fallback"""
    s = iou(boxes, last)
    cb = (boxes[:, None, :2] + boxes[:, None, 2:4]) / 2
    cl = (last[None, :, :2] + last[None, :, 2:4]) / 2
    sb = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[:, None]
    sl = np.sqrt((last[:, 2] - last[:, 0]) * (last[:, 3] - last[:, 1]))[None, :]
    dist = np.linalg.norm(cb - cl, axis=2) / np.maximum((sb + sl) / 2, 1e-6)
    ratio = sb / np.maximum(sl, 1e-6)
    near = (dist < 0.5) & (ratio > 0.6) & (ratio < 1.6)
    return np.where((s < MATCH_IOU) & near, MATCH_IOU, s)


class Tracker:
    """Greedy frame-to-frame association of detections into tracks"""

    def __init__(self, max_gap=MAX_GAP):
        self.max_gap = max_gap
        self.tracks = []
        self.active = []

    def update(self, frame, dets):
        """dets: (N, 5) boxes + score. Returns the track dict of each detection."""
        self.active = [t for t in self.active if frame - t['end'] <= self.max_gap]
        assignment = np.full(len(dets), -1)
        if self.active and len(dets):
            last = np.array([t['boxes'][-1][1:5] for t in self.active], dtype=np.float32)
            assignment = _assign(match_scores(dets[:, :4].astype(np.float32), last), MATCH_IOU)
        result = []
        for det, a in zip(dets, assignment):
            if a >= 0:
                t = self.active[a]
            else:
                t = {'id': len(self.tracks) + 1, 'start': frame, 'end': frame, 'boxes': [], 'max_score': 0.0}
                self.tracks.append(t)
                self.active.append(t)
            t['end'] = frame
            t['boxes'].append([frame] + [round(float(v), 1) for v in det[:4]] + [round(float(det[4]), 3)])
            t['max_score'] = max(t['max_score'], round(float(det[4]), 3))
            result.append(t)
        return result


def make_centerface():
    try:
        import onnxruntime  # noqa: F401
        return CenterFace(backend='onnxrt', override_execution_provider='CPUExecutionProvider')
    except ImportError:
        return CenterFace(backend='opencv')


def analyze(project: Project, i: int):
    src = project.src(i)
    vdir = project.vdir(i)
    os.makedirs(vdir, exist_ok=True)
    meta = probe(src)
    W, H = meta['width'], meta['height']
    aw, ah = scaled_size(W, H, ANALYSIS_LONG_SIDE)
    pw, ph = scaled_size(W, H, PROXY_LONG_SIDE)
    sx, sy = W / aw, H / ah

    proxy_tmp = os.path.join(vdir, 'proxy.part.mp4')
    cmd = [
        'ffmpeg', '-v', 'error', '-y', '-i', src,
        '-filter_complex', f'[0:v]split=2[a][b];[a]scale={aw}:{ah},format=rgb24[an];[b]scale={pw}:{ph},format=yuv420p[px]',
        '-map', '[an]', '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1',
        '-map', '[px]', '-map', '0:a:0?', '-fps_mode', 'passthrough',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-g', '30', '-bf', '0',
        '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', proxy_tmp,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=aw * ah * 3)

    centerface = make_centerface()
    recognizer = FaceRecognizer()
    tracker = Tracker()
    embs, emb_tracks = [], []
    last_emb = {}
    crops = {}  # track id -> (score, crop)
    frame_bytes = aw * ah * 3
    frame_idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(ah, aw, 3)
            dets, lms = centerface(frame, threshold=DET_THRESH)
            if len(dets):
                full = dets.copy()
                full[:, [0, 2]] *= sx
                full[:, [1, 3]] *= sy
                owners = tracker.update(frame_idx, full)
                todo = []
                for k, (det, t) in enumerate(zip(dets, owners)):
                    size = min(det[2] - det[0], det[3] - det[1])
                    if det[4] >= EMB_MIN_SCORE and size >= EMB_MIN_SIZE \
                            and frame_idx - last_emb.get(t['id'], -EMB_EVERY) >= EMB_EVERY:
                        todo.append(k)
                        last_emb[t['id']] = frame_idx
                    if det[4] > crops.get(t['id'], (-1, None))[0]:
                        crops[t['id']] = (float(det[4]), _padded_crop(frame, det))
                if todo:
                    e = recognizer.embed(frame, dets[todo], lms[todo])
                    embs.append(e)
                    emb_tracks += [owners[k]['id'] for k in todo]
            frame_idx += 1
            if frame_idx % 30 == 0:
                progress(frame_idx, meta['nframes'], 'analyze')
    finally:
        proc.stdout.close()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f'ffmpeg failed with code {ret}')

    key = project.key(i)
    by_id = {t['id']: t for t in tracker.tracks}
    for tid, (_, crop) in crops.items():
        t = by_id[tid]
        t['thumb'] = t['max_score'] >= THUMB_MIN_SCORE or len(t['boxes']) >= THUMB_MIN_LEN
        if not t['thumb']:
            continue
        cv2.imwrite(os.path.join(project.thumbs_dir, f'{key}_t{tid}.jpg'), crop[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    np.savez(
        project.emb_path(i),
        emb=np.concatenate(embs) if embs else np.empty((0, 128), np.float32),
        track=np.asarray(emb_tracks, dtype=np.int32),
    )
    n_emb = {}
    for tid in emb_tracks:
        n_emb[tid] = n_emb.get(tid, 0) + 1
    tracks = []
    for t in tracker.tracks:
        t.setdefault('thumb', False)
        t['n_emb'] = n_emb.get(t['id'], 0)
        t['n'] = len(t['boxes'])
        tracks.append(t)
    os.replace(proxy_tmp, project.proxy_path(i))
    write_json(project.tracks_path(i), {
        'video': project.videos[i], 'key': key,
        'width': W, 'height': H, 'fps': meta['fps'], 'nframes': frame_idx,
        'has_audio': meta['has_audio'], 'proxy': [pw, ph],
        'tracks': tracks,
    })
    progress(frame_idx, frame_idx, 'analyze')


def cluster_people(project: Project):
    """
    Group tracks of all analyzed clips into people by face embedding.
    Tracks overlapping in time in the same clip are never merged. Keep flags and labels
    carry over from the previous clustering to the new person sharing most of its frames.
    """
    items = []  # (clip key, track id, start, end, nframes, normalized mean embedding, n_emb)
    for i in range(len(project.videos)):
        if not project.analyzed(i) or not os.path.exists(project.emb_path(i)):
            continue
        tracks = {t['id']: t for t in project.load_tracks(i)['tracks']}
        with np.load(project.emb_path(i)) as data:
            emb, owner = data['emb'], data['track']
        for tid in np.unique(owner):
            e = emb[owner == tid]
            if len(e) < 2:
                continue
            t = tracks[int(tid)]
            m = e.mean(axis=0)
            items.append((project.key(i), int(tid), t['start'], t['end'], t['n'], m / np.linalg.norm(m), len(e)))
    items.sort(key=lambda it: -it[6])

    people = []  # {'sum', 'members': [(key, tid, start, end, n)]}
    for key, tid, start, end, n, m, _ in items:
        best, best_sim = None, CLUSTER_THRESH
        for p in people:
            if any(k == key and s <= end and start <= e for k, _, s, e, _ in p['members']):
                continue
            sim = float(m @ (p['sum'] / np.linalg.norm(p['sum'])))
            if sim >= best_sim:
                best, best_sim = p, sim
        if best is None:
            best = {'sum': np.zeros_like(m), 'members': []}
            people.append(best)
        best['sum'] = best['sum'] + m
        best['members'].append((key, tid, start, end, n))

    people.sort(key=lambda p: -sum(mb[4] for mb in p['members']))
    old = project.load_people()['people']
    old_owner = {(k, t): p['id'] for p in old for k, t in p['members']}
    used_ids = set()
    result = []
    for p in people:
        votes = {}
        for k, t, _, _, n in p['members']:
            oid = old_owner.get((k, t))
            if oid:
                votes[oid] = votes.get(oid, 0) + n
        pid = max(votes, key=votes.get) if votes else None
        if pid in used_ids:
            pid = None
        result.append({'old': pid, 'members': p['members']})
        if pid:
            used_ids.add(pid)
    next_id = 1 + max([int(p['id'][1:]) for p in old] + [0])
    final = []
    for r in result:
        pid = r['old']
        if pid is None:
            pid = f'p{next_id}'
            next_id += 1
        members = sorted(r['members'], key=lambda mb: (mb[0], mb[2]))
        thumb_member = max(r['members'], key=lambda mb: mb[4])
        final.append({
            'id': pid,
            'members': [[k, t] for k, t, _, _, _ in members],
            'clips': sorted({k for k, *_ in members}),
            'frames': int(sum(mb[4] for mb in members)),
            'thumb': f'{thumb_member[0]}_t{thumb_member[1]}.jpg',
        })
    write_json(project.people_path, {'people': final})

    def prune(data):
        ids = {p['id'] for p in final}
        data['people'] = {k: v for k, v in data['people'].items() if k in ids}
    project.update_project(prune)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--out', default=None)
    ap.add_argument('--index', type=int, required=True)
    args = ap.parse_args()
    project = Project(args.root, args.out)
    analyze(project, args.index)


if __name__ == '__main__':
    sys.exit(main())
