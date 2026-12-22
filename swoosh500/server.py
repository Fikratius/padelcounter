"""Loopback HTTP adapter for the pilot. Only a trusted local TLS proxy may expose it."""
import argparse
import contextlib
import hashlib
import hmac
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from urllib.parse import parse_qs, urlsplit

from . import catalog, counters, experiment, matches, reviews, worker

STATIC = Path(__file__).with_name('static')
PAGES = {'/': 'index.html', '/owner': 'owner.html', '/review.css': 'review.css',
         '/owner.js': 'owner.js', '/review.js': 'review.js'}
MIME = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}
MAX_MEDIA = 32 * 1024**2


def owner_key(root):
    path = root / 'owner.key'
    try:
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as f:
            f.write(secrets.token_urlsafe(32) + '\n')
    except FileExistsError:
        pass
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError('owner.key must be a private regular file')
    key = path.read_text().strip()
    if not re.fullmatch(r'[\w-]{32,128}', key, re.ASCII):
        raise ValueError('invalid owner.key')
    return key


def owner_status(db, root):
    summary = matches.report(db)
    info = catalog.overview(db)
    for field in ('full_matches', 'with_reference'):
        info[field] = summary[field]
    grants = {r['source_id']: dict(r) for r in db.execute('SELECT * FROM grants')}
    for src in info['sources']:
        src['grant'] = grants.get(src['id'])
    pending = []
    for row in db.execute("""SELECT t.id,t.episode,t.question,t.can_publish AS public,a.state,a.summary,
            coalesce(max(l.revision),0) revision,
            (SELECT coalesce(max(revision),0) FROM review_releases WHERE task_id=t.id) release_revision
            FROM review_access t
            JOIN review_aggregates a ON a.task_id=t.id LEFT JOIN review_labels l ON l.task_id=t.id
            WHERE t.split!='test' AND NOT EXISTS(SELECT 1 FROM review_labels e
            WHERE e.task_id=t.id AND e.revoked_at IS NULL AND json_extract(e.body,'$.answer')<>'revoke')
            GROUP BY t.id ORDER BY t.priority DESC, t.episode LIMIT 100"""):
        pending.append(dict(dict(row), summary=json.loads(row['summary'])))
    released = [dict(r) for r in db.execute("""SELECT t.id,t.episode,max(p.revision) AS revision
                FROM review_access t JOIN review_releases p ON p.task_id=t.id
                WHERE t.can_publish GROUP BY t.id ORDER BY t.episode""")]
    runs = [json.loads(row[0]) for row in db.execute(
        'SELECT summary FROM cloud_reviews ORDER BY run_id DESC,attempt DESC LIMIT 10')]
    return dict(catalog=info, reviews=reviews.stats(db), budget=worker.budget(root), released=released,
                cloud_reviews=runs,
                counters=counters.report(db), experiments=experiment.report(db), matches=summary, pending=pending)


def _range(value, size):
    if not value:
        return 0, size
    match = re.fullmatch(r'bytes=(\d{0,10})-(\d{0,10})', value)
    if not match or not any(match.groups()):
        return None
    a, b = match.groups()
    start = int(a) if a else max(0, size-int(b))
    end = min(size, int(b)+1) if a and b else size
    return (start, end) if start < end else None


class Handler(BaseHTTPRequestHandler):
    server_version = 'SWOOSH'
    sys_version = ''
    timeout = 15

    def log_message(self, *args):
        pass  # URLs and headers may contain private identifiers.

    def send(self, code, payload, mime=None, **headers):
        if mime is None:
            payload = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
            mime = 'application/json; charset=utf-8'
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'private, no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; base-uri 'none'; "
                         "frame-ancestors 'none'; media-src 'self' blob:; form-action 'self'; object-src 'none'")
        for name, value in headers.items():
            self.send_header(name.replace('_', '-'), value)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(payload)

    def fail(self, code):
        self.send(code, {'error': code})

    def sign(self, value):
        return hmac.new(self.server.key, value.encode(), hashlib.sha256).hexdigest()

    def session(self):
        cookies = SimpleCookie()
        cookies.load(self.headers.get('Cookie', ''))
        token = cookies.get('swoosh')
        token = token.value if token else ''
        raw, _, sig = token.partition('.')
        if not re.fullmatch('[a-f0-9]{48}', raw) or not secrets.compare_digest(
                sig.encode(), self.sign('id:' + raw).encode()):
            raw = secrets.token_hex(24)
            token = raw + '.' + self.sign('id:' + raw)
        cookie = 'swoosh=' + token + '; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000'
        if self.server.tls_proxy:
            cookie += '; Secure'
        return self.sign('user:' + raw), self.sign('csrf:' + raw), cookie

    def throttle(self, db, identity, limit):
        now = int(time.time())
        bucket = self.sign(identity + '/' + str(now//60))
        with db:
            db.execute('DELETE FROM limits WHERE expires<=?', (now,))
            row = db.execute("""INSERT INTO limits VALUES(?,1,?) ON CONFLICT(bucket)
                              DO UPDATE SET n=n+1 RETURNING n""", (bucket, now+120)).fetchone()
        return row[0] > limit

    def body(self):
        length = int(self.headers.get('Content-Length', '0'))
        if (self.headers.get_content_type() != 'application/json' or not 1 <= length <= 16384
                or self.headers.get('Transfer-Encoding')):
            raise ValueError('invalid request')
        data = json.loads(self.rfile.read(length).decode())
        if not isinstance(data, dict):
            raise ValueError('invalid request')
        return data

    def serve_media(self, db, tid, owner):
        name = reviews.media_path(db, catalog.key(tid), owner=owner)
        if not name:
            return self.fail(404)
        path = catalog.bounded(self.server.root/'media', name)
        size = path.stat().st_size
        if path.suffix != '.mp4' or not 0 < size <= MAX_MEDIA:
            return self.fail(404)
        bounds = _range(self.headers.get('Range'), size)
        if bounds is None:
            return self.send(416, b'', 'video/mp4', Content_Range=f'bytes */{size}')
        a, b = bounds
        headers = {'Accept_Ranges': 'bytes'}
        partial = 'Range' in self.headers
        if partial:
            headers['Content_Range'] = f'bytes {a}-{b-1}/{size}'
        with path.open('rb') as file:
            file.seek(a)
            self.send(206 if partial else 200, file.read(b-a), 'video/mp4', **headers)

    def dispatch(self, db, path, query, post):
        admin = path.startswith('/api/owner/')
        private = query.get('private') == ['1']
        if admin or private:
            if not secrets.compare_digest(self.headers.get('Authorization', '').encode(),
                                          b'Bearer ' + self.server.key):
                return self.fail(401)
        if admin and not post and path == '/api/owner/status':
            return self.send(200, owner_status(db, self.server.root))
        if not post and path.startswith('/media/'):
            return self.serve_media(db, path[7:], private)
        if post:
            if self.throttle(db, 'client:' + self.client_address[0], 120):
                return self.fail(429)
            data = self.body()
            if admin:
                action = path[11:]
                if action == 'sources':
                    result = dict(id=catalog.add_source(db, data['locator'], data.get('manifest')))
                elif action == 'adjudicate':
                    result = reviews.adjudicate(db, catalog.key(data.pop('task_id')), data)
                elif action == 'release':
                    tid = catalog.key(data.pop('task_id'))
                    if data.get('approve'):
                        name = reviews.media_path(db, tid, owner=True)
                        if not name or not re.fullmatch('[a-f0-9]{64}\\.mp4', name):
                            return self.fail(400)
                        file = catalog.bounded(self.server.root/'media', name)
                        if file.stat().st_size > MAX_MEDIA or worker.digest(file) != file.stem:
                            return self.fail(400)
                    result = reviews.release(db, tid, data)
                elif action == 'experiment':
                    result = experiment.run(db)
                elif action == 'dataset':
                    result = reviews.export_dataset(db)
                elif action == 'matches':
                    result = matches.register(db, data)
                elif action == 'audit':
                    result = matches.audit(db, data)
                else:
                    return self.fail(404)
                return self.send(200, result)
        voter, csrf, cookie = self.session()
        if not post and path == '/api/task':
            tid = catalog.key(query['id'][0]) if 'id' in query else None
            result = reviews.task(db, voter, tid, owner=private)
            if tid and not result:
                return self.fail(404)
        elif post and path == '/api/answer':
            if not secrets.compare_digest(self.headers.get('X-CSRF','').encode(), csrf.encode()):
                return self.fail(403)
            if self.throttle(db, voter, 30):
                return self.fail(429)
            result = reviews.answer(db, voter, catalog.key(data.pop('task_id')), data, owner=private)
        else:
            return self.fail(404)
        if result:
            demo = db.execute("SELECT source_id FROM review_tasks WHERE id=?", (result['id'],)).fetchone()
            result['synthetic'] = demo[0] == 'demo-twin'
        self.send(200, dict(task=result, csrf=csrf), Set_Cookie=cookie)

    def handle_route(self):
        try:
            if self.server.tls_proxy and worker.budget(self.server.root)['status'] != 'verified':
                return self.fail(503)
            if self.headers.get('Host') not in self.server.hosts:
                return self.fail(403)
            if self.headers.get('Sec-Fetch-Site') == 'cross-site' and self.command == 'POST':
                return self.fail(403)
            url = urlsplit(self.path)
            if url.path in PAGES and self.command != 'POST':
                page = STATIC/PAGES[url.path]
                return self.send(200, page.read_bytes(), MIME[page.suffix]+'; charset=utf-8')
            with contextlib.closing(sqlite3.connect(self.server.root/'state.sqlite', timeout=10)) as db:
                db.row_factory = sqlite3.Row
                db.execute('PRAGMA foreign_keys=ON')
                self.dispatch(db, url.path, parse_qs(url.query, keep_blank_values=True, max_num_fields=4),
                              self.command == 'POST')
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except (ValueError, KeyError, TypeError, RecursionError, CookieError, OverflowError) as exc:
            self.fail(409 if 'stale ' in str(exc) else 400)
        except (LookupError, FileNotFoundError):
            self.fail(404)
        except (sqlite3.Error, OSError):
            self.fail(503)

    do_GET = do_POST = do_HEAD = handle_route


def make_server(root, port=0, proxy_host=None):
    root = Path(root).resolve()
    with contextlib.closing(worker.init(root)) as db:
        worker.seed_plai(db)
    if proxy_host and (not re.fullmatch(r'[a-z0-9.-]+', proxy_host)
                       or worker.budget(root)['status'] != 'verified'):
        raise ValueError('unverified proxy or budget')
    key = owner_key(root)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.root, server.key = root, key.encode()
    server.tls_proxy = bool(proxy_host)
    server.hosts = {proxy_host} if proxy_host else {f'{ip}:{server.server_port}'
                                                     for ip in ('127.0.0.1','localhost')}
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--proxy-host')
    args = parser.parse_args()
    with make_server(args.root, args.port, args.proxy_host) as server:
        print(f'Listening on 127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
