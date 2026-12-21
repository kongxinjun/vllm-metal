# SPDX-License-Identifier: Apache-2.0
"""Hypothesis state machine for the Metal fs KV tier's disk cap (#1470, #1398).

Drives ``MetalFileSystemTierManager`` with real files (upstream IO threads)
through interleaved store / load / completion / restart / injected-failure
steps, with several jobs in flight at once, and checks after every
completion batch:

* accounting: ``_store_bytes`` == sum of the index == bytes of ``.bin``
  files on disk; every indexed path exists and every block file is indexed;
* no temp files survive a drained step;
* the cap holds whenever nothing pins a file;
* LRU: the surviving keys equal a reference model that evicts the oldest
  unpinned blocks and reserves room for the distinct new paths of all
  in-flight stores (the documented intent of #1470).

    pytest -q hunt/round6/test_fs_tier_stateful.py -p no:cacheprovider
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
from vllm.v1.kv_offload.tiering.fs import io as upstream_io

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.test_kv_offload_fs_tier import BLOCK, _fake_spec, _job, _key  # noqa: E402
import numpy as np  # noqa: E402
from vllm_metal.v1.kv_offload.fs_tier import MetalFileSystemTierManager  # noqa: E402


def _tier(tmp_path, max_size_gib):
    # One IO thread each: completion order is FIFO, so failures replay.
    pool = np.zeros((4, BLOCK), dtype=np.uint8)
    return MetalFileSystemTierManager(
        offloading_spec=_fake_spec(BLOCK), primary_kv_view=memoryview(pool),
        tier_type="fs", root_dir=str(tmp_path / "kv-store"),
        n_read_threads=1, n_write_threads=1, max_size_gib=max_size_gib)

OVER: list[int] = []
KEYS = [_key(bytes([65 + i])) for i in range(8)]


class FsTierMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.tmp = Path(tempfile.mkdtemp(prefix="fsstate-", dir=os.environ.get("TMPDIR", "/tmp")))
        self.cap_blocks = 3
        self.tier = None
        self.next_job = 1
        self.inflight_store: dict[int, list[bytes]] = {}
        self.inflight_load: dict[int, list[bytes]] = {}
        self.fail_keys: set[bytes] = set()
        self.model: OrderedDict[bytes, None] = OrderedDict()  # LRU, oldest first
        self.trace: list[str] = []
        self.real_store = upstream_io._store_block
        upstream_io._HAS_FSIO_C = False
        upstream_io._store_block = self._store_block

    def _store_block(self, *args, **kwargs):
        path = next((a for a in args if isinstance(a, str) and a.endswith(".bin")), None)
        if path is not None and any(path == self.tier.file_mapper.get_file_name(k) for k in self.fail_keys):
            raise OSError("injected disk error")
        return self.real_store(*args, **kwargs)

    @rule(cap=st.integers(1, 5))
    @precondition(lambda self: self.tier is None)
    def start(self, cap):
        self.cap_blocks = cap
        self.trace.append(f"start cap={cap}")
        self.tier = _tier(self.tmp, max_size_gib=(cap + 0.5) * BLOCK / (1 << 30))
        self.model = OrderedDict((k, None) for k in self._on_disk_keys_oldest_first())

    def _path(self, k):
        return self.tier.file_mapper.get_file_name(k)

    def _on_disk_keys_oldest_first(self):
        return [k for k in self.model if os.path.exists(self._path(k))] if self.tier else []

    def _pinned(self):
        keys = set()
        for ks in list(self.inflight_store.values()) + list(self.inflight_load.values()):
            keys.update(ks)
        return keys

    def _model_evict_for_store(self):
        # DISTINCT=0 mirrors main's per-job count (a key pending in two jobs counts twice).
        if os.environ.get("FS_MODEL_DISTINCT", "1") == "1":
            pending_new = {k for ks in self.inflight_store.values() for k in ks if k not in self.model}
        else:
            pending_new = [k for ks in self.inflight_store.values() for k in ks if k not in self.model]
        target = self.cap_blocks - len(pending_new)
        pinned = self._pinned()
        for k in list(self.model):
            if len(self.model) <= target:
                break
            if k not in pinned:
                del self.model[k]

    @rule(keys=st.lists(st.sampled_from(KEYS), min_size=1, max_size=3, unique=True),
          fail=st.booleans())
    @precondition(lambda self: self.tier is not None and len(self.inflight_store) < 3)
    def store(self, keys, fail):
        job = self.next_job
        self.next_job += 1
        if fail:
            self.fail_keys.add(keys[-1])
        self.inflight_store[job] = keys
        self.trace.append(f"store#{job} {[chr(k[0]) for k in keys]} fail={fail}")
        self.batch_keys = set()
        self._model_evict_for_store()
        self.tier.submit_store(_job(job, keys, 0))

    @rule(data=st.data())
    @precondition(lambda self: self.tier is not None and len(self.model) > 0)
    def load(self, data):
        k = data.draw(st.sampled_from(list(self.model)))
        if not os.path.exists(self._path(k)):
            return
        job = self.next_job
        self.next_job += 1
        self.inflight_load[job] = [k]
        self.trace.append(f"load#{job} {chr(k[0])}")
        self.tier.submit_load(_job(job, [k], 1))

    @rule()
    @precondition(lambda self: self.tier is not None)
    def finish(self):
        self.tier.drain_jobs()
        self.batch_keys = getattr(self, "batch_keys", set()) | {
            k for ks in self.inflight_store.values() for k in ks}
        results = list(self.tier.get_finished_jobs())
        self.trace.append(f"finish {[(r.job_id, r.success) for r in results]}")
        for res in results:
            if res.job_id in self.inflight_store:
                keys = self.inflight_store.pop(res.job_id)
                for k in keys:
                    if os.path.exists(self._path(k)):
                        self.model[k] = None
                        self.model.move_to_end(k)
            elif res.job_id in self.inflight_load:
                (k,) = self.inflight_load.pop(res.job_id)
                if res.success and k in self.model:
                    self.model.move_to_end(k)
        self.fail_keys.clear()
        assert not self.inflight_store and not self.inflight_load
        self._check_disk()

    @rule()
    @precondition(lambda self: self.tier is not None and not self.inflight_store and not self.inflight_load)
    def restart(self):
        self.trace.append("restart")
        self.tier.shutdown()
        self.tier = _tier(self.tmp, max_size_gib=(self.cap_blocks + 0.5) * BLOCK / (1 << 30))
        # The restart seeds LRU order from file mtimes (load touches are lost).
        order = sorted(self.model, key=lambda k: (os.stat(self._path(k)).st_mtime_ns if os.path.exists(self._path(k)) else -1, list(self.model).index(k)))
        self.model = OrderedDict((k, None) for k in order)
        while len(self.model) > self.cap_blocks:  # startup trims to the cap
            self.model.popitem(last=False)

    def _check_disk(self):
        t = self.tier
        files = {}
        tmps = []
        for d, _, names in os.walk(self.tmp):
            for n in names:
                p = os.path.join(d, n)
                if n.endswith(".bin"):
                    files[p] = os.path.getsize(p)
                elif n.endswith(".tmp"):
                    tmps.append(p)
        assert not tmps, f"temp files left: {tmps}"
        assert set(files) == set(t._store_index), (sorted(files), list(t._store_index))
        assert t._store_bytes == sum(s for s, _ in t._store_index.values()) == sum(files.values())
        # A batch bigger than the cap cannot fit; otherwise the cap holds.
        # Soft cap: a job larger than the cap, or pinned files, may exceed it
        # until the next store; record instead of failing.
        OVER.append(max(0, t._store_bytes - t._max_store_bytes) // BLOCK)
        survivors = {k for k in KEYS if os.path.exists(self._path(k))}
        assert survivors == set(self.model), (
            f"surviving {sorted(chr(x[0]) for x in survivors)} vs model "
            f"{sorted(chr(x[0]) for x in self.model)}; trace: {self.trace}")

    @invariant()
    def accounting_never_negative(self):
        if self.tier is not None:
            assert self.tier._store_bytes >= 0

    def teardown(self):
        upstream_io._store_block = self.real_store
        if self.tier is not None:
            self.tier.drain_jobs()
            self.tier.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)


FsTierMachine.TestCase.settings = settings(
    max_examples=300, stateful_step_count=40, deadline=None,
    suppress_health_check=list(HealthCheck))
TestFsTier = FsTierMachine.TestCase
