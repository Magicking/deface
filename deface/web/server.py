"""deface-web: browser editor to review face anonymization of a folder of videos, then render it.

    deface-web VIDEOS_DIR [--out OUT_DIR] [--host HOST] [--port PORT] [--workers N]
"""

import argparse
import itertools
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from deface.web.store import Project, DEFAULT_SETTINGS


STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
THUMB_RE = re.compile(r'^\d{2,3}_t\d+\.jpg$')


class Jobs:
    """FIFO of analyze/render jobs, each run as a subprocess so a crash can't take the server down"""

    def __init__(self, project: Project, workers=1, on_done=None):
        self.project = project
        self.on_done = on_done
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.queue = deque()
        self.jobs = {}
        self.ids = itertools.count(1)
        for _ in range(workers):
            threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, kind, i):
        with self.cond:
            for job in self.jobs.values():
                if job['kind'] == kind and job['video'] == i and job['state'] in ('queued', 'running'):
                    return job
            job = {
                'id': next(self.ids), 'kind': kind, 'video': i, 'state': 'queued',
                'progress': 0, 'total': 0, 'error': None, 'created': time.time(),
                'started': None, 'finished': None, '_proc': None,
            }
            self.jobs[job['id']] = job
            self.queue.append(job)
            self.cond.notify()
            return job

    def cancel(self, job_id):
        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job['state'] == 'queued':
                self.queue.remove(job)
                job['state'] = 'cancelled'
            elif job['state'] == 'running' and job['_proc'] is not None:
                job['state'] = 'cancelling'
                job['_proc'].terminate()
            return job

    def active(self, kind, i):
        with self.lock:
            return any(j['kind'] == kind and j['video'] == i and j['state'] in ('queued', 'running', 'cancelling')
                       for j in self.jobs.values())

    def list(self):
        with self.lock:
            return [{k: v for k, v in j.items() if not k.startswith('_')} for j in self.jobs.values()]

    def clear_finished(self):
        with self.lock:
            for jid in [jid for jid, j in self.jobs.items() if j['state'] in ('done', 'failed', 'cancelled')]:
                del self.jobs[jid]

    def _worker(self):
        while True:
            with self.cond:
                while not self.queue:
                    self.cond.wait()
                job = self.queue.popleft()
                job['state'] = 'running'
                job['started'] = time.time()
            module = {'analyze': 'deface.web.analyze', 'render': 'deface.web.render'}[job['kind']]
            cmd = [sys.executable, '-m', module, self.project.root, '--out', self.project.out, '--index', str(job['video'])]
            tail = deque(maxlen=20)
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                with self.lock:
                    job['_proc'] = proc
                    if job['state'] == 'cancelling':
                        proc.terminate()
                for line in proc.stdout:
                    try:
                        msg = json.loads(line)
                        job['progress'], job['total'] = msg['progress'], msg['total']
                    except (ValueError, KeyError, TypeError):
                        tail.append(line.rstrip())
                ret = proc.wait()
                with self.lock:
                    if job['state'] == 'cancelling':
                        job['state'] = 'cancelled'
                    elif ret == 0:
                        job['state'] = 'done'
                    else:
                        job['state'] = 'failed'
                        job['error'] = '\n'.join(tail) or f'exit code {ret}'
            except Exception:
                job['state'] = 'failed'
                job['error'] = traceback.format_exc()
            job['finished'] = time.time()
            if job['state'] == 'done' and self.on_done:
                try:
                    self.on_done(job)
                except Exception:
                    traceback.print_exc()


class App:
    def __init__(self, project: Project, workers):
        self.project = project
        self.cluster_lock = threading.Lock()
        self.jobs = Jobs(project, workers, on_done=self.job_done)

    def job_done(self, job):
        if job['kind'] == 'analyze':
            self.recluster()

    def recluster(self):
        from deface.web.analyze import cluster_people
        with self.cluster_lock:
            return cluster_people(self.project)

    def video_status(self, i):
        p = self.project
        out = p.output_path(i)
        tracks_meta = None
        if p.analyzed(i):
            with open(p.tracks_path(i)) as f:
                t = json.load(f)
            tracks_meta = {k: t[k] for k in ('width', 'height', 'fps', 'nframes', 'proxy')}
            tracks_meta['ntracks'] = len(t['tracks'])
        rendered = os.path.exists(out)
        edits_mtime = os.path.getmtime(p.edits_path(i)) if os.path.exists(p.edits_path(i)) else 0
        return {
            'index': i, 'key': p.key(i), 'name': p.videos[i],
            'analyzed': p.analyzed(i), 'meta': tracks_meta,
            'edited': edits_mtime > 0,
            'rendered': rendered,
            'output_name': os.path.basename(out),
            'output_size': os.path.getsize(out) if rendered else None,
            'stale': rendered and os.path.getmtime(out) < max(edits_mtime, os.path.getmtime(p.project_path)
                                                            if os.path.exists(p.project_path) else 0),
        }

    def state(self):
        p = self.project
        proj = p.load_project()
        people = p.load_people()['people']
        for person in people:
            person.update(proj['people'].get(person['id'], {}))
            person.setdefault('keep', False)
            person.setdefault('label', '')
        return {
            'root': p.root, 'out': p.out,
            'videos': [self.video_status(i) for i in range(len(p.videos))],
            'settings': proj['settings'],
            'default_settings': DEFAULT_SETTINGS,
            'people': people,
            'jobs': self.jobs.list(),
        }


def parse_index(app, s):
    i = int(s)
    if not 0 <= i < len(app.project.videos):
        raise KeyError(s)
    return i


class Handler(BaseHTTPRequestHandler):
    server_version = 'deface-web'
    protocol_version = 'HTTP/1.1'
    app: App = None

    def log_message(self, fmt, *args):
        if os.environ.get('DEFACE_WEB_LOG'):
            super().log_message(fmt, *args)

    # Responses
    def send_json(self, data, status=200):
        body = json.dumps(data, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, status, message):
        self.send_json({'error': message}, status)

    def send_bytes(self, body, ctype, cache='no-store'):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, ctype=None, cache='no-cache', download_name=None):
        if not os.path.isfile(path):
            return self.send_error_json(404, 'not found')
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or 'application/octet-stream'
        start, end = 0, size - 1
        rng = self.headers.get('Range')
        status = 200
        if rng:
            m = re.match(r'bytes=(\d*)-(\d*)$', rng.strip())
            if not m or (not m.group(1) and not m.group(2)):
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Cache-Control', cache)
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        if download_name:
            self.send_header('Content-Disposition', f'attachment; filename="{download_name}"')
        self.end_headers()
        if self.command == 'HEAD':
            return
        with open(path, 'rb') as f:
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def read_body(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length > 50 * 1024 * 1024:
            raise ValueError('body too large')
        raw = self.rfile.read(length) if length else b''
        return json.loads(raw) if raw else {}

    # Routing
    def handle_any(self, method):
        url = urlparse(self.path)
        parts = [p for p in url.path.split('/') if p]
        query = parse_qs(url.query)
        app = self.app
        try:
            if method in ('GET', 'HEAD'):
                if not parts or parts == ['index.html']:
                    return self.send_file(os.path.join(STATIC_DIR, 'index.html'), 'text/html; charset=utf-8')
                if parts[0] == 'static' and len(parts) == 2 and re.match(r'^[\w.-]+$', parts[1]):
                    return self.send_file(os.path.join(STATIC_DIR, parts[1]))
                if parts == ['api', 'state']:
                    return self.send_json(app.state())
                if parts[:2] == ['api', 'videos'] and len(parts) == 4:
                    i = parse_index(app, parts[2])
                    if parts[3] == 'tracks':
                        tracks = app.project.load_tracks(i)
                        if tracks is None:
                            return self.send_error_json(404, 'not analyzed')
                        persons = app.project.person_of_tracks(i)
                        for t in tracks['tracks']:
                            t['person'] = persons.get(t['id'])
                        return self.send_json(tracks)
                    if parts[3] == 'edits':
                        return self.send_json(app.project.load_edits(i))
                    if parts[3] == 'preview':
                        from deface.web.render import preview
                        frame = int(query.get('frame', ['0'])[0])
                        width = int(query.get('width', ['1440'])[0])
                        annotate = query.get('annotate', ['1'])[0] == '1'
                        return self.send_bytes(preview(app.project, i, frame, width, annotate), 'image/jpeg')
                if parts[0] == 'media' and len(parts) == 3:
                    if parts[1] == 'thumb' and THUMB_RE.match(parts[2]):
                        return self.send_file(os.path.join(app.project.thumbs_dir, parts[2]), 'image/jpeg', cache='max-age=60')
                    i = parse_index(app, parts[2])
                    if parts[1] == 'proxy':
                        return self.send_file(app.project.proxy_path(i), 'video/mp4')
                    if parts[1] == 'output':
                        dl = query.get('download', ['0'])[0] == '1'
                        out = app.project.output_path(i)
                        return self.send_file(out, 'video/mp4', download_name=os.path.basename(out) if dl else None)
                return self.send_error_json(404, 'not found')

            if method == 'PUT':
                body = self.read_body()
                if parts == ['api', 'settings']:
                    def upd(data):
                        for k, v in body.items():
                            if k in DEFAULT_SETTINGS:
                                data['settings'][k] = type(DEFAULT_SETTINGS[k])(v)
                        if data['settings']['replacewith'] not in ('blur', 'mosaic', 'solid'):
                            data['settings']['replacewith'] = 'blur'
                    return self.send_json(app.project.update_project(upd)['settings'])
                if parts[:2] == ['api', 'people'] and len(parts) == 3:
                    pid = parts[2]
                    if pid not in {p['id'] for p in app.project.load_people()['people']}:
                        return self.send_error_json(404, 'unknown person')

                    def upd(data):
                        entry = data['people'].setdefault(pid, {})
                        if 'keep' in body:
                            entry['keep'] = bool(body['keep'])
                        if 'label' in body:
                            entry['label'] = str(body['label'])[:80]
                    app.project.update_project(upd)
                    return self.send_json({'ok': True})
                if parts[:2] == ['api', 'videos'] and len(parts) == 4 and parts[3] == 'edits':
                    i = parse_index(app, parts[2])
                    app.project.save_edits(i, body)
                    return self.send_json(app.project.load_edits(i))
                return self.send_error_json(404, 'not found')

            if method == 'POST':
                body = self.read_body()
                if parts in (['api', 'analyze'], ['api', 'render']):
                    kind = parts[1]
                    videos = body.get('videos', 'all')
                    if videos == 'all':
                        videos = list(range(len(app.project.videos)))
                    jobs = []
                    for i in videos:
                        i = parse_index(app, i)
                        if kind == 'render' and not app.project.analyzed(i):
                            continue
                        if kind == 'analyze' and app.project.analyzed(i) and not body.get('force'):
                            continue
                        jobs.append(app.jobs.submit(kind, i)['id'])
                    return self.send_json({'jobs': jobs})
                if parts == ['api', 'cluster']:
                    people = app.recluster()
                    return self.send_json({'people': len(people)})
                if parts[:2] == ['api', 'jobs'] and len(parts) == 4 and parts[3] == 'cancel':
                    job = app.jobs.cancel(int(parts[2]))
                    return self.send_json({'ok': job is not None})
                if parts == ['api', 'jobs', 'clear']:
                    app.jobs.clear_finished()
                    return self.send_json({'ok': True})
                return self.send_error_json(404, 'not found')
        except (KeyError, ValueError) as e:
            return self.send_error_json(400, f'bad request: {e}')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            return self.send_error_json(500, str(e))

    def do_GET(self):
        self.handle_any('GET')

    def do_HEAD(self):
        self.handle_any('HEAD')

    def do_PUT(self):
        self.handle_any('PUT')

    def do_POST(self):
        self.handle_any('POST')


def main():
    ap = argparse.ArgumentParser(description='Browser editor for face anonymization of a folder of videos')
    ap.add_argument('root', help='Directory containing the videos')
    ap.add_argument('--out', default=None, help='Output directory (default: ROOT/outputs)')
    ap.add_argument('--host', default='127.0.0.1', help='Address to listen on (default: 127.0.0.1)')
    ap.add_argument('--port', default=8080, type=int)
    ap.add_argument('--workers', default=1, type=int,
                    help='Analyze/render jobs run in parallel (default: 1; each already uses all cores)')
    args = ap.parse_args()
    if shutil.which('ffmpeg') is None:
        sys.exit('ffmpeg not found in PATH')
    project = Project(args.root, args.out)
    Handler.app = App(project, args.workers)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    print(f'deface-web: {len(project.videos)} videos in {project.root}', flush=True)
    print(f'Serving on http://{args.host}:{args.port}/', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
