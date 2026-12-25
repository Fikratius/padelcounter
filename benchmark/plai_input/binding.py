"""Bind a reviewed recording to a preassigned split before Twin extraction."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from .intake import private_path, save_private, SCHEMA


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@dataclass(frozen=True)
class Binding:
    video: Path
    sha: str
    match: str
    group: str
    split: str
    plan_sha: str
    intake_sha: str

    def finish(self, export):
        folder = private_path(export)
        path = private_path(folder / 'manifest.json')
        meta = json.loads(path.read_bytes())
        if (meta.get('match_id') != self.match or meta.get('physicalCapture') is not False
                or meta.get('source') != 'reconstructed_virtual_pixels'
                or meta.get('independentGroundTruth') is not False
                or meta.get('trainingEligible') is not False
                or meta.get('sha256') != digest(private_path(folder/'candidates.npz'))
                or self.sha != digest(self.video)):
            raise ValueError('unexpected export or source changed during extraction')
        extra = dict(group_id=self.group, split=self.split, video_sha256=self.sha,
                     rights=dict(process=True, training=True), intake_sha256=self.intake_sha,
                     plan_sha256=self.plan_sha)
        if meta.keys() & extra.keys():
            raise ValueError('refusing to replace an existing assignment')
        meta.update(extra)
        data = (json.dumps(meta, indent=2) + '\n').encode()
        save_private(path, lambda stream: stream.write(data))


def bind(video, out, intake, plan, match):
    private_path(out)
    video = private_path(video)
    original = digest(video)
    report_bytes = private_path(intake).read_bytes()
    report = json.loads(report_bytes)
    if report.get('schema') != SCHEMA or not any(
            r.get('sha256') == original and r.get('status') in ('visual_review','technical_review')
            for r in report['files']):
        raise ValueError('source missing from successful intake')
    raw = private_path(plan).read_bytes()
    settings = json.loads(raw)
    if not isinstance(settings, dict):
        raise ValueError('expected one plan per recording')
    group, split = settings.get('group_id'), settings.get('split')
    if (settings.get('video_sha256') != original or settings.get('match_id') != match
            or not all(isinstance(s,str) and re.fullmatch(r'[\w.-]{1,128}',s) for s in (match,group))
            or split not in ('train','validation')):
        raise ValueError('invalid source or split assignment')
    rights = settings.get('rights')
    if (settings.get('reviewed') is not True or not isinstance(rights,dict)
            or rights.get('process') is not True or rights.get('training') is not True):
        raise ValueError('review and explicit processing and training permissions required')
    return Binding(video, original, match, group, split, hashlib.sha256(raw).hexdigest(),
                   hashlib.sha256(report_bytes).hexdigest())
