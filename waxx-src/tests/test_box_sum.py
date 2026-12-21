"""BoxSum's frame pairing (waxx.control.cameras.box_sum): no server, frames put in by hand."""
import time
from types import SimpleNamespace

from waxx.control.cameras.box_sum import BoxSum

T = 8.e-3


def make():
    core = SimpleNamespace(mu_to_seconds=lambda mu: mu * 1e-9)
    return BoxSum(SimpleNamespace(core=core), "1", [0, 0, 4, 4], T)


def put(b, t, value, seq=1, exposure=T):
    with b._cv:
        b._frames.append((t, seq, value, 10., 0, exposure))
        b._cv.notify_all()


def test_a_frame_from_before_the_edge_is_never_returned():
    b = make()
    put(b, time.monotonic(), 111.)
    b._edges.append(time.monotonic())
    assert b._read(0.03) == -1. and b.last is None


def test_the_first_frame_after_the_edge_at_our_exposure():
    b = make()
    t = time.monotonic()
    b._edges.append(t)
    put(b, t + 0.015, 5., seq=2, exposure=1.e-4)        # someone else's edge on the line
    put(b, t + 0.016, 7., seq=3)
    put(b, t + 0.060, 9., seq=4)
    assert b._read(0.05) == 7. and b._seq() == 3. and b._peak() == 10.


def test_read_without_an_edge_has_no_value():
    assert make()._read(0.01) == -1.
