"""Scope the shared judge to one acquisition. Public optical replays stay virtual."""

from contextlib import contextmanager
from contextvars import ContextVar

CLOCK = "physical-net-v1"
_active = ContextVar("net_capture", default=None)


@contextmanager
def acquisition(match_id):
    """Use only while judging an internally produced, validated capture."""
    if not match_id or _active.get() is not None:
        raise ValueError("Expected one acquisition")
    token = _active.set(match_id)
    try:
        yield
    finally:
        _active.reset(token)


def simulated():
    return _active.get() is None


def valid_clock(header, *, training=False):
    if simulated() or training:
        return header.get("clockId") == "twin-pixels"
    return (
        header.get("clockId") == CLOCK
        and header.get("matchId") == _active.get()
        and header.get("fps") == 50
    )


def height_error(z):
    # Bounce models still assume a nominal 760 mm optical centre.
    return abs(z - 0.76) > (0.001 if simulated() else 0.01)
