"""Network-free provider integration and safety tests."""
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from . import catalog
from . import providers as p


class Response(io.BytesIO):
    def __init__(self, data, status=200, length=None):
        super().__init__(data)
        self.status = status
        self.length = str(length if length is not None else len(data))

    def getheader(self, name):
        return self.length if name == 'Content-Length' else None


class Providers(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'SWOOSH_MEDIA_HOSTS': 'media.example',
                                      'SWOOSH_VK_TOKEN': 'fake_VK_token'}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.db = catalog.connect(':memory:')
        self.addCleanup(self.db.close)
        self.sid = catalog.add_source(self.db, catalog.PLAI, 'owner')
        self.source = self.current()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.destination = self.root / 'input.media'
        self.data = b'test only'
        self.item = dict(id='-42_1', version='123', date=123, asset='a',
                         sha256=hashlib.sha256(self.data).hexdigest(),
                         rights={'process': True, 'training': True})
        self.asset = dict(url='https://media.example/source?token=private', bytes=len(self.data))

    def current(self):
        return dict(self.db.execute('SELECT * FROM sources WHERE id=?', (self.sid,)).fetchone())

    def export(self):
        (self.root / 'owner.json').write_text(json.dumps(dict(items=[self.item], assets={'a':self.asset})))

    def prepare(self):
        self.export()
        catalog.sync_inventory(self.db, self.source, self.root)
        self.record = dict(self.db.execute('SELECT * FROM recordings').fetchone())

    def fetch(self, limit=100):
        return p.fetch(self.root, self.source, self.record, self.destination, limit)

    @patch.object(p, '_request')
    def test_missing_token_and_redacted_vk_error_keep_queue(self, request):
        self.prepare()
        os.environ.pop('SWOOSH_VK_TOKEN')
        p.sync_vk(self.db, self.source)
        request.assert_not_called()
        self.assertEqual(self.current()['reason'], 'vk_token_required')
        os.environ['SWOOSH_VK_TOKEN'] = 'fake_VK_token'
        request.return_value = Response(b'{"error":{"error_code":15,"message":"fake_VK_token"}}')
        p.sync_vk(self.db, self.source)
        self.assertEqual(self.current()['reason'], 'vk_api_15')
        self.assertEqual(self.current()['status'], 'blocked')
        self.assertNotIn('fake_VK_token', ''.join(self.db.iterdump()))
        self.assertIsNotNone(catalog.claim(self.db))

    @patch.object(p.time, 'sleep')
    @patch.object(p, '_vk')
    def test_channel_resume_recent_live_and_no_player_import(self, api, sleep):
        owner = dict(type='group', object_id=42)
        def page(index, live=False):
            return dict(count=3, items=[dict(id=index, owner_id=-42, date=123,
                        duration=60, live=live, player='https://player.example/secret')])
        api.side_effect = [owner, page(1, True), page(2), p.ProviderError('http_503'),
                           owner, page(1), page(3)]
        p.sync_vk(self.db, self.source)
        self.assertEqual(self.current()['cursor'], '2')
        self.assertEqual(self.current()['reason'], 'vk_http_503')
        self.assertEqual(self.db.execute("SELECT count(*) FROM recordings WHERE state='live'").fetchone()[0], 1)
        p.sync_vk(self.db, self.source)
        calls = [c.kwargs for c in api.call_args_list if c.args[0]=='video.get']
        self.assertEqual([c['offset'] for c in calls], [0,1,2,0,2])
        self.assertTrue(all(c['owner_id']==-42 for c in calls))
        self.assertEqual(self.current()['cursor'], '0')
        self.assertEqual(self.current()['status'], 'metadata_only')
        self.assertEqual(self.db.execute("SELECT count(*) FROM recordings WHERE state='metadata_only'").fetchone()[0], 3)
        self.assertNotIn('player.example', ''.join(self.db.iterdump()))
        self.assertIsNone(catalog.claim(self.db))
        self.prepare()
        self.assertEqual(catalog.overview(self.db)['discovered'], 3)
        self.assertIsNotNone(catalog.claim(self.db))

    @patch.object(p, '_vk')
    def test_video_and_playlist(self, api):
        api.return_value = dict(count=1, items=[dict(id=1, owner_id=-42, date=123)])
        for locator, query in [('video-42_1', dict(videos='-42_1')),
                               ('playlist/-42_7', dict(owner_id=-42, album_id=7))]:
            self.sid = catalog.add_source(self.db, 'https://vkvideo.ru/' + locator)
            p.sync_vk(self.db, self.current())
            api.assert_called_with('video.get', 'fake_VK_token', **query, offset=0, count=200)
            self.assertEqual(self.current()['status'], 'metadata_only')

    @patch.object(p, '_request')
    def test_signed_url_refresh_and_revocation(self, request):
        self.prepare()
        self.asset['url'] = 'https://media.example/new?sig=fresh'
        self.export()
        request.return_value = Response(self.data)
        self.assertEqual(self.fetch(), len(self.data))
        request.assert_called_once_with('media.example', '/new?sig=fresh', headers={}, body=None)
        self.assertEqual(self.destination.read_bytes(), self.data)
        self.assertEqual(self.destination.stat().st_mode & 0o077, 0)
        self.item['rights']['process'] = False
        self.export()
        with self.assertRaisesRegex(p.ProviderError, 'authorization_changed'):
            self.fetch()
        self.assertEqual(request.call_count, 1)
        self.assertNotIn('sig=fresh', ''.join(self.db.iterdump()))

    @patch.object(p, '_request')
    def test_denied_before_network(self, request):
        self.prepare()
        with self.assertRaisesRegex(p.ProviderError, 'byte_limit'):
            self.fetch(1)
        for url in ('http://media.example/a', 'https://media.example.evil/a',
                    'https://secret@media.example/a', 'https://media.example:8443/a',
                    'https://media.example/a#secret', 'https://media.example/\rfoo'):
            self.asset['url'] = url
            self.export()
            with self.assertRaises(p.ProviderError):
                self.fetch()
        request.assert_not_called()

    @patch.object(p, '_PublicHTTPS')
    def test_redirect_truncation_and_checksum(self, connection):
        self.prepare()
        for response, code, count in [(Response(b'', 302), 'http_302', 0),
                (Response(b'oversize', length=10000), 'length_mismatch', 0),
                (Response(b'x', length=len(self.data)), 'truncated_original', 1),
                (Response(b'x'*len(self.data)), 'sha256_mismatch', len(self.data))]:
            connection.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(p.ProviderError, code) as err:
                self.fetch()
            self.assertEqual(err.exception.bytes_read, count)
            self.assertFalse(self.destination.exists())
        self.assertEqual(connection.return_value.request.call_count, 4)

    @patch.object(p.socket, 'socket')
    @patch.object(p.socket, 'getaddrinfo')
    def test_dns_checked_once_and_pinned(self, resolve, raw):
        def answer(address):
            return (socket.AF_INET, socket.SOCK_STREAM, 6, '', (address, 443))
        conn = p._PublicHTTPS('media.example')
        for address in ('127.0.0.1', '169.254.169.254', '10.0.0.2', '224.0.0.1', '::1'):
            resolve.return_value = [answer('1.1.1.1'), answer(address)]
            with self.assertRaisesRegex(p.ProviderError, 'non_public'):
                conn.connect()
        raw.assert_not_called()
        resolve.reset_mock()
        resolve.side_effect = [[answer('1.1.1.1')], [answer('127.0.0.1')]]
        with patch.object(conn._context, 'wrap_socket') as tls:
            conn.connect()
            tls.assert_called_once_with(raw.return_value, server_hostname='media.example')
        resolve.assert_called_once()
        raw.return_value.connect.assert_called_once_with(('1.1.1.1', 443))

    @patch.object(p, '_request')
    def test_oauth_only_to_exact_provider(self, request):
        self.prepare()
        os.environ['SWOOSH_MEDIA_HOSTS'] = 'www.googleapis.com,content.dropboxapi.com'
        os.environ['SWOOSH_DRIVE_TOKEN'] = 'test-drive'
        os.environ['SWOOSH_DROPBOX_TOKEN'] = 'test-dropbox'
        for key, value, host, token in [('drive_id', '123', 'www.googleapis.com', 'test-drive'),
                ('dropbox_path', '/abc', 'content.dropboxapi.com', 'test-dropbox')]:
            self.asset = {key:value, 'bytes':len(self.data)}
            self.export()
            request.return_value = Response(self.data)
            self.fetch()
            self.destination.unlink()
            self.assertEqual(request.call_args.args[0], host)
            self.assertEqual(request.call_args.kwargs['headers']['Authorization'], 'Bearer '+token)


if __name__ == '__main__':
    unittest.main()
