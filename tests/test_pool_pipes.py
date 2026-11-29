"""Each worker sends its results through a pipe of its own, so one that dies mid-message holds nothing up.

From the audit of 2026-11-25 and a user's note of 2026-11-28, which asked for the fix.  The workers
used to share one result queue.  A worker that died while its result was being written left the
collector reading the rest of the message for good, since the other workers kept the pipe open, and
could leave the queue's lock held against every other worker.  ``tests/test_card_worker.py``'s ``Dies``
case hung 41 minutes that way, and CI's slow job twice stalled until its limit.  What must hold:

* a CPU worker that dies in the middle of a message fails the evaluation at once, with the message that
  says to resume, rather than hanging the run,
* a card worker that dies in the middle of a message leaves its card out, and its jobs come back from
  the CPU workers,
* results far past a pipe's buffer come through whole, from several workers at once,
* the pool closes with every pipe.
"""
from __future__ import annotations

import os
import pickle
import struct
import time
import types

import numpy as np
import pytest

from klip_tpe import parallel as P

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="the workers are forked")

BIG = 4_000_000                       # floats: 32 MB, far past a pipe's 64 KiB


class Echo:
    """A reducer that gives back its request's value, or a large array for ``("big", v)``."""

    def reduce(self, req):
        v = req.value
        if isinstance(v, tuple) and v[0] == "big":
            return np.full(BIG, float(v[1]))
        return v


class Card(Echo):
    """A stand-in card, whose ``"boom"`` job gives the result on which the patched post dies."""

    def warm(self):
        return {"name": "stand-in card"}

    def supports(self, req):
        return True

    def reduce(self, req):
        return "die" if req.value == "boom" else super().reduce(req)


def _die_mid_send(real):
    """The worker's post, which for a ``"die"`` result writes a message's length and a piece of its body
    straight into the pipe, then ends the process, as the kernel's OOM killer could mid-send."""
    def post(out, item):
        res = item[2] if item and item[0] == "card" else (item[1] if len(item) == 3 else None)
        if isinstance(res, str) and res == "die":
            body = pickle.dumps(np.zeros(BIG))
            os.write(out.fileno(), struct.pack("!i", len(body)) + body[:1000])
            os._exit(3)
        real(out, item)
    return post


def _req(value, card=False, tag="t"):
    return types.SimpleNamespace(value=value, card=card, tag=tag, threads=None)


def test_a_cpu_worker_dying_mid_message_fails_the_evaluation(monkeypatch):
    monkeypatch.setattr(P, "_post", _die_mid_send(P._post))
    pool = P.ProcessPool({"p": Echo()}, 2)
    try:
        assert pool.map([("p", _req(1)), ("p", _req(2))]) == [1, 2]
        t0 = time.time()
        with pytest.raises(RuntimeError, match="died while .* restart it with  klip-tpe resume"):
            pool.map([("p", _req("die")), ("p", _req(3))])
        assert time.time() - t0 < 30, "the collector waited on the broken message"
    finally:
        pool.close()


def test_a_card_worker_dying_mid_message_leaves_its_card_out(monkeypatch):
    monkeypatch.setattr(P, "_post", _die_mid_send(P._post))
    spec = P.CardSpec({"p": Card()}, share=100.0, workers=1, rule="job")
    pool = P.ProcessPool({"p": Echo()}, 2, card=spec)
    try:
        t0 = time.time()
        got = pool.map([("p", _req("boom", card=True, tag="a")), ("p", _req(5, card=True, tag="b"))])
        assert got == ["boom", 5], "the card's jobs came back from the CPU workers"
        assert time.time() - t0 < 30
        notes = " ".join(pool.take_notes())
        assert "card worker(s) klip-card-0 died" in notes and "goes on without it" in notes, notes
        assert pool.card_summary()["up"] is False
        assert pool.map([("p", _req(7, card=True, tag="c"))]) == [7], "the pool goes on on the CPU"
    finally:
        pool.close()


def test_large_results_come_through_whole():
    pool = P.ProcessPool({"p": Echo()}, 3)
    try:
        got = pool.map([("p", _req(("big", v))) for v in range(6)])
        assert [a.shape for a in got] == [(BIG,)] * 6
        assert [float(a[0]) for a in got] == list(map(float, range(6))) and all(a[-1] == a[0] for a in got)
    finally:
        pool.close()
    assert not pool._readers or all(r.closed for r in pool._readers), "the pipes close with the pool"
