"""Cloud worker adapters. Only opaque IDs and stable error codes leave this layer.

VK IDs use owner_id_video_id and the publication Unix timestamp as version.
A trusted private export maps each asset to bytes and exactly one of url,
drive_id, dropbox_path. The worker reserves quota before calling fetch().
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from . import catalog


class ProviderError(ValueError):
    """Safe to show in job logs, even when the upstream error includes credentials."""

    def __init__(self, code):
        super().__init__(code)
        self.bytes_read = 0


class _PublicHTTPS(http.client.HTTPSConnection):
    """Connect to a validated address without a second hostname lookup."""

    def connect(self):
        answers = socket.getaddrinfo(self.host, 443, type=socket.SOCK_STREAM)
        if not answers:
            raise ProviderError('dns_empty')
        for family, _, _, _, addr in answers:
            ip = ipaddress.ip_address(addr[0])
            if (family not in (socket.AF_INET, socket.AF_INET6) or
                    not ip.is_global or ip.is_multicast or ip.is_reserved or
                    (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo))):
                raise ProviderError('non_public_address')
        for family, kind, proto, _, addr in answers:
            raw = socket.socket(family, kind, proto)
            try:
                raw.settimeout(self.timeout)
                raw.connect(addr)
            except OSError:
                raw.close()
                continue
            # Keep the original DNS name for SNI, Host and certificate validation.
            try:
                self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
            except BaseException:
                raw.close()
                raise
            return
        raise ProviderError('connect_failed')


@contextmanager
def _request(host, target, *, body=None, headers=None):
    """One HTTP request, no redirect, proxy, cookies or urllib error containing URLs."""
    conn = _PublicHTTPS(host, timeout=30, context=ssl.create_default_context())
    conn.set_debuglevel(0)
    try:
        conn.request('POST' if body is not None else 'GET', target, body, headers or {})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ProviderError(f'http_{response.status}')
            yield response
    except ssl.SSLError:
        raise ProviderError('tls_failed') from None
    except socket.gaierror:
        raise ProviderError('dns_failed') from None
    except TimeoutError:
        raise ProviderError('timeout') from None
    except (OSError, http.client.HTTPException):
        raise ProviderError('transfer_failed') from None
    finally:
        conn.close()


def _vk(method, token, **params):
    body = urlencode(dict(params, v='5.199', access_token=token)).encode()
    with _request('api.vk.com', '/method/' + method, body=body,
                  headers={'Content-Type': 'application/x-www-form-urlencoded'}) as response:
        limit = 8 * 1024**2
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ProviderError('response_too_large')
    reply = json.loads(data)
    if 'error' in reply:
        # VK may echo request parameters in its error object.
        code = int(reply['error']['error_code'])
        raise ProviderError(f'api_{code}')
    return reply['response']


def _vk_selector(locator, token):
    path = urlsplit(locator).path[1:]
    if path.startswith('@'):
        owner = _vk('utils.resolveScreenName', token, screen_name=path[1:])
        if not owner or owner['type'] not in ('user', 'group', 'page', 'event'):
            raise ProviderError('channel_not_resolved')
        owner_id = int(owner['object_id'])
        if owner_id <= 0:
            raise ProviderError('channel_not_resolved')
        return {'owner_id': owner_id if owner['type'] == 'user' else -owner_id}
    if path.startswith('playlist/'):
        owner, album = path.split('/')[1].split('_')
        return {'owner_id': int(owner), 'album_id': int(album)}
    if re.fullmatch(r'video-?\d+_\d+', path):
        return {'videos': path[5:]}
    raise ProviderError('invalid_locator')


def _vk_item(item):
    date = int(item['date'])
    return dict(id=f"{int(item['owner_id'])}_{int(item['id'])}", version=str(date),
                date=date, duration=item.get('duration', 0),
                live=any(item.get(k) for k in ('live', 'upcoming', 'processing', 'converting')))


def sync_vk(db, source: dict) -> None:
    """Poll newest items first, then resume a bounded scan. Never ingest player URLs."""
    sid = source['id']
    token = os.environ.get('SWOOSH_VK_TOKEN', '').strip()
    if not token:
        catalog.block(db, sid, 'blocked', 'vk_token_required')
        return
    try:
        selector = _vk_selector(source['locator'], token)
        cursor = db.execute('SELECT cursor FROM sources WHERE id=?', (sid,)).fetchone()[0]
        resume = int(cursor or 0)
        offset = 0
        for page in range(10):
            if page or '/@' in source['locator']:
                time.sleep(0.35)
            result = _vk('video.get', token, **selector, offset=offset, count=200)
            items = result['items']
            total = int(result['count'])
            if not isinstance(items, list) or len(items) > 200 or total < 0:
                raise ProviderError('invalid_response')
            if not items and 'videos' in selector:
                raise ProviderError('video_unavailable')
            if not items and offset < total:
                raise ProviderError('incomplete_page')
            rows = [_vk_item(item) for item in items]
            if 'videos' in selector and (len(rows) != 1 or rows[0]['id'] != selector['videos']):
                raise ProviderError('video_id_mismatch')
            following = offset + len(rows)
            if page == 0 and following < resume < total:
                following = resume
            done = following >= total or 'videos' in selector
            catalog.ingest_page(db, sid, rows, cursor=0 if done else following)
            if done:
                return
            offset = following
    except ProviderError as error:
        catalog.block(db, sid, 'blocked', 'vk_' + str(error))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        catalog.block(db, sid, 'blocked', 'vk_invalid_response')


def _asset_request(asset):
    """Never attach OAuth headers to a URL supplied by an inventory."""
    if sum(field in asset for field in ('url', 'drive_id', 'dropbox_path')) != 1:
        raise ProviderError('invalid_asset')
    headers = {}
    body = None
    if 'url' in asset:
        url = asset['url']
        if (not isinstance(url, str) or not re.fullmatch(r'https://[!-~]{1,16384}', url)
                or '#' in url or '\\' in url):
            raise ProviderError('invalid_media_url')
        parts = urlsplit(url)
        host = parts.hostname
        if not host or parts.netloc.lower() not in (host, host + ':443'):
            raise ProviderError('invalid_media_url')
        target = (parts.path or '/') + ('?' + parts.query if parts.query else '')
    else:
        if 'drive_id' in asset:
            file_id = asset['drive_id']
            if not isinstance(file_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,256}', file_id):
                raise ProviderError('invalid_drive_id')
            host = 'www.googleapis.com'
            target = f'/drive/v3/files/{file_id}?alt=media&supportsAllDrives=true'
            provider = 'drive'
        else:
            path = asset['dropbox_path']
            if not isinstance(path, str) or not path.startswith(('/', 'id:')) or len(path) > 1024:
                raise ProviderError('invalid_dropbox_path')
            host = 'content.dropboxapi.com'
            target = '/2/files/download'
            headers['Dropbox-API-Arg'] = json.dumps({'path': path}, ensure_ascii=True)
            body = b''
            provider = 'dropbox'
        token = os.environ.get(f'SWOOSH_{provider.upper()}_TOKEN', '').strip()
        if not token:
            raise ProviderError(provider + '_token_required')
        headers['Authorization'] = 'Bearer ' + token
    allowed = {h.strip().lower() for h in os.environ.get('SWOOSH_MEDIA_HOSTS', '').split(',')}
    if not re.fullmatch(r'[a-z0-9.-]+', host) or host not in allowed:
        raise ProviderError('media_host_denied')
    return _request(host, target, body=body, headers=headers)


def _authorized_asset(directory, source, record):
    doc = catalog.read_inventory(directory, source['manifest'])
    matches = [i for i in doc['items'] if str(i['id']) == record['external_id']
               and str(i['version']) == record['version']]
    if len(matches) != 1:
        raise ProviderError('original_not_listed')
    item = matches[0]
    if (source['id'] != record['source_id'] or not record['process'] or
            item.get('rights', {}).get('process') is not True or item.get('live') or
            item.get('asset') != record['asset'] or item.get('sha256') != record['sha'] or
            item.get('split', 'unassigned') != record['split'] or
            any(record[k] and item['rights'].get(k) is not True for k in ('training', 'public'))):
        raise ProviderError('authorization_changed')
    return doc['assets'][record['asset']]


def fetch(directory: Path, source: dict, record: dict, destination: Path, max_bytes: int,
          *, guard=None) -> int:
    """Read fresh authorization, stream a single verified original to a new private file."""
    received = 0
    created = False
    success = False
    try:
        asset = _authorized_asset(directory, source, record)
        size = asset['bytes']
        if type(size) is not int or size <= 0:
            raise ProviderError('invalid_asset_size')
        if type(max_bytes) is not int or size > max_bytes:
            raise ProviderError('byte_limit')
        digest = hashlib.sha256()
        with _asset_request(asset) as response:
            length = response.getheader('Content-Length')
            if length != str(size) or response.getheader('Transfer-Encoding') is not None:
                raise ProviderError('length_mismatch')
            with open(destination, 'xb', opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
                created = True
                while received < size:
                    if guard is not None:
                        guard()
                    chunk = response.read(min(size - received, 1024**2))
                    if not chunk:
                        raise ProviderError('truncated_original')
                    received += len(chunk)
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != record['sha']:
            raise ProviderError('sha256_mismatch')
        success = True
        return received
    except ProviderError as error:
        error.bytes_read = received
        raise
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError):
        error = ProviderError('invalid_inventory')
        error.bytes_read = received
        raise error from None
    except OSError:
        error = ProviderError('inventory_io_error')
        error.bytes_read = received
        raise error from None
    finally:
        if created and not success:
            destination.unlink(missing_ok=True)
