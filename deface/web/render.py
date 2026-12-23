"""Render pass for the web editor: anonymize the original video with the stored decisions (no re-detection).

Run for one clip with: python -m deface.web.render VIDEOS_DIR --index N [--out OUT_DIR]
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import cv2
import imageio_ffmpeg

from deface.deface import anonymize_frame
from deface.web.store import Project, frame_plan, interp_boxes, segment_of, track_state


def _min_size(dets, frame_shape, mask_scale):
    """Drop boxes too small to filter or outside the frame (cv2.blur fails on empty kernels)"""
    if len(dets) == 0:
        return dets
    h, w = frame_shape[:2]
    bw, bh = (dets[:, 2] - dets[:, 0]) * mask_scale, (dets[:, 3] - dets[:, 1]) * mask_scale
    inside = (dets[:, 2] > 0) & (dets[:, 3] > 0) & (dets[:, 0] < w - 1) & (dets[:, 1] < h - 1)
    return dets[(bw >= 4) & (bh >= 4) & inside]


def apply_plan(frame, entry, settings):
    """Anonymize the boxes of one frame plan entry in place"""
    tracked, manual = entry
    opts = dict(
        replacewith=settings['replacewith'], ellipse=bool(settings['ellipse']), draw_scores=False,
        replaceimg=None, mosaicsize=int(settings['mosaicsize']),
    )
    mask_scale = float(settings['mask_scale'])
    tracked = _min_size(tracked, frame.shape, mask_scale)
    if len(tracked):
        anonymize_frame(tracked, frame, mask_scale=mask_scale, **opts)
    manual = _min_size(manual, frame.shape, 1.0)
    if len(manual):
        anonymize_frame(manual, frame, mask_scale=1.0, **opts)


def read_frames(src, w, h, start=None, count=None):
    cmd = ['ffmpeg', '-v', 'error']
    if start is not None:
        cmd += ['-ss', f'{start:.6f}']
    cmd += ['-i', src, '-map', '0:v:0', '-fps_mode', 'passthrough']
    if count is not None:
        cmd += ['-frames:v', str(count)]
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(bytearray(buf), dtype=np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def render(project: Project, i: int):
    tracks = project.load_tracks(i)
    if tracks is None:
        raise RuntimeError('Clip is not analyzed yet')
    settings = project.load_project()['settings']
    plan = frame_plan(project, i, settings)
    w, h, fps, total = tracks['width'], tracks['height'], tracks['fps'], tracks['nframes']
    src = project.src(i)
    out = project.output_path(i)
    tmp = out[:-4] + '.part.mp4'
    os.makedirs(os.path.dirname(out), exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        tmp, (w, h), fps=fps, codec='libx264', quality=None, pix_fmt_out='yuv420p', macro_block_size=1,
        ffmpeg_log_level='error',
        output_params=[
            '-crf', str(int(settings['crf'])), '-preset', str(settings['preset']),
            '-x264-params', 'colorprim=bt709:transfer=bt709:colormatrix=bt709',
            '-movflags', '+faststart',
        ],
        audio_path=src if tracks.get('has_audio') else None,
        audio_codec='copy' if tracks.get('has_audio') else None,
    )
    writer.send(None)
    n = 0
    try:
        for n, frame in enumerate(read_frames(src, w, h), start=1):
            entry = plan.get(n - 1)
            if entry is not None:
                apply_plan(frame, entry, settings)
            writer.send(frame)
            if n % 30 == 0:
                print(json.dumps({'progress': n, 'total': total, 'stage': 'render'}), flush=True)
    finally:
        writer.close()
    if n != total:
        raise RuntimeError(f'Read {n} frames, analysis saw {total}: refusing to publish a misaligned render')
    os.replace(tmp, out)
    print(json.dumps({'progress': n, 'total': total, 'stage': 'render'}), flush=True)


def preview(project: Project, i: int, frame_idx: int, width=1440, annotate=False):
    """JPEG bytes of one source frame with the real filter applied"""
    tracks = project.load_tracks(i)
    settings = project.load_project()['settings']
    plan = frame_plan(project, i, settings, only_frame=frame_idx)
    w, h, fps = tracks['width'], tracks['height'], tracks['fps']
    # Seek half a frame early so rounding never skips the requested frame
    start = max(0.0, (frame_idx - 0.5) / fps) if frame_idx > 0 else None
    frame = next(read_frames(project.src(i), w, h, start=start, count=1), None)
    if frame is None:
        raise ValueError(f'Frame {frame_idx} could not be decoded')
    entry = plan.get(frame_idx)
    if entry is not None:
        apply_plan(frame, entry, settings)
    if annotate:
        edits = project.load_edits(i)
        persons = project.person_of_tracks(i)
        people = project.load_project()['people']
        for t in tracks['tracks']:
            if t['start'] <= frame_idx <= t['end']:
                seg = segment_of(edits['splits'].get(str(t['id']), []), frame_idx)
                if track_state(t, seg, edits, persons.get(t['id']), people, float(settings['threshold'])) == 'keep':
                    x1, y1, x2, y2 = (int(v) for v in interp_boxes(t['boxes'], frame_idx))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
    if width and width < w:
        frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode('.jpg', frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return jpg.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--out', default=None)
    ap.add_argument('--index', type=int, required=True)
    args = ap.parse_args()
    render(Project(args.root, args.out), args.index)


if __name__ == '__main__':
    sys.exit(main())
