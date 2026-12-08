# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only threaded rank simulation of QuickReduce agreement and rollback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wheel"))
from alu_attn.quickreduce.protocol import (
    CollectiveFailure, StageRejected, establish, phase, release,
    validate_members, wire_eligible, select_peer_mode,
)


class RankGroup:
    def __init__(self, world, failure=None):
        self.world = world
        self.failure = failure
        self.votes = [None] * world
        self.barrier = threading.Barrier(world, timeout=5)
        self.rounds = [0] * world
        self.events = []
        self.lock = threading.Lock()

    def gather(self, rank, vote):
        self.votes[rank] = vote
        self.barrier.wait()
        result = list(self.votes)
        self.barrier.wait()
        self.rounds[rank] += 1
        if self.failure == self.rounds[rank]:
            raise TimeoutError("injected transport failure")
        return result

    def record(self, rank, event):
        with self.lock:
            self.events.append((rank, event))

    def run(self, fn):
        def worker(rank):
            try:
                fn(rank, lambda vote: self.gather(rank, vote))
            except (StageRejected, CollectiveFailure) as exc:
                return type(exc)
            return None
        with ThreadPoolExecutor(max_workers=self.world) as pool:
            return list(pool.map(worker, range(self.world)))


class QuickReduceProtocolTests(unittest.TestCase):
    def lifecycle(self, world=4, fail=None, transport=None):
        group = RankGroup(world, transport)

        def rank_fn(rank, gather):
            def step(name):
                group.record(rank, name)
                if fail == (rank, name):
                    raise RuntimeError("injected local failure")
                return f"handle-{rank}"

            def bind(handles):
                self.assertEqual(handles, [f"handle-{i}" for i in range(world)])
                step("bind")

            establish(gather, world, lambda: step("stage"), bind,
                      lambda: step("quiesce"), lambda: step("close"),
                      lambda: step("destroy"))
            release(gather, world, lambda: step("quiesce"),
                    lambda: step("close"), lambda: step("destroy"))

        return group, group.run(rank_fn)

    def assert_order(self, group, first, second):
        a = [i for i, (_, name) in enumerate(group.events) if name == first]
        b = [i for i, (_, name) in enumerate(group.events) if name == second]
        self.assertEqual(len(a), group.world)
        self.assertEqual(len(b), group.world)
        self.assertLess(max(a), min(b))

    def test_tp2_and_tp4_successful_lifecycle(self):
        for world in (2, 4):
            group, result = self.lifecycle(world)
            self.assertEqual(result, [None] * world)
            for a, b in (("stage", "bind"), ("bind", "quiesce"),
                         ("quiesce", "close"), ("close", "destroy")):
                self.assert_order(group, a, b)

    def test_rank_local_disable_is_collective_rejection(self):
        group = RankGroup(2)
        def worker(rank, gather):
            def prepare():
                if rank == 1:
                    raise RuntimeError("disabled or stale binary")
            phase(gather, 2, "prepare", prepare)
            group.record(rank, "stage")
        self.assertEqual(group.run(worker), [StageRejected] * 2)
        self.assertEqual(group.events, [])

    def test_stage_failure_does_not_bind(self):
        group, result = self.lifecycle(fail=(2, "stage"))
        self.assertEqual(result, [StageRejected] * 4)
        self.assertNotIn("bind", [name for _, name in group.events])
        self.assert_order(group, "close", "destroy")

    def test_partial_bind_failure_rolls_back_every_rank(self):
        group, result = self.lifecycle(fail=(1, "bind"))
        self.assertEqual(result, [StageRejected] * 4)
        self.assert_order(group, "bind", "quiesce")
        self.assert_order(group, "quiesce", "close")
        self.assert_order(group, "close", "destroy")

    def test_quiesce_failure_never_closes_or_frees(self):
        group, result = self.lifecycle(fail=(0, "quiesce"))
        self.assertEqual(result, [CollectiveFailure] * 4)
        self.assertFalse({"close", "destroy"} & {name for _, name in group.events})

    def test_close_failure_never_frees_exporter(self):
        group, result = self.lifecycle(fail=(3, "close"))
        self.assertEqual(result, [CollectiveFailure] * 4)
        self.assertNotIn("destroy", [name for _, name in group.events])

    def test_transport_failure_is_fatal_not_local_rollback(self):
        for round_no in (1, 2, 3, 4):
            group, result = self.lifecycle(transport=round_no)
            self.assertEqual(result, [CollectiveFailure] * 4)
            self.assertNotIn("destroy", [name for _, name in group.events])

    def test_member_identity_and_configuration_agreement(self):
        a = ("boot", 4, "0000:01:00.0", 4, 400000, 16384, False)
        b = ("boot", 2, "0000:02:00.0", 4, 400000, 16384, False)
        self.assertEqual(validate_members([a, b], 327680), [4, 2])
        for index, replacement in ((0, "remote"), (1, 4), (2, a[2]),
                                   (3, 3), (4, 327664), (5, 8192), (6, True)):
            bad = list(b)
            bad[index] = replacement
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_members([a, tuple(bad)], 327680)

    def test_peer_policy_requires_unanimous_explicit_opt_in(self):
        for world in (2, 4):
            self.assertFalse(select_peer_mode([False] * world))
            self.assertTrue(select_peer_mode([True] * world))
            for votes in ([False] * (world-1) + [True], [1] * world, []):
                with self.assertRaises(ValueError):
                    select_peer_mode(votes)

    def test_probe_votes_before_activation_and_safe_rejection(self):
        for failure, expected in ((None, None), ("mismatch", StageRejected),
                                  ("launch", CollectiveFailure)):
            group = RankGroup(4)
            def worker(rank, gather):
                def event(name):
                    group.record(rank, name)
                    return name
                def probe(round_no):
                    event(f"probe{round_no}")
                    if rank == 1 and round_no == 2:
                        if failure == "launch":
                            raise RuntimeError("injected device error")
                        if failure == "mismatch":
                            return False
                    return True
                establish(gather, 4, lambda: event("stage"), lambda _: event("bind"),
                          lambda: event("quiesce"), lambda: event("close"),
                          lambda: event("destroy"), probe=probe)
                event("activate")
            self.assertEqual(group.run(worker), [expected] * 4)
            self.assert_order(group, "bind", "probe1")
            self.assert_order(group, "probe1", "probe2")
            names = [name for _, name in group.events]
            if failure is None:
                self.assert_order(group, "probe4", "activate")
                self.assertNotIn("destroy", names)
            else:
                self.assertNotIn("activate", names)
                self.assertNotIn("probe3", names)
                if failure == "mismatch":
                    self.assert_order(group, "probe2", "quiesce")
                    self.assert_order(group, "quiesce", "close")
                    self.assert_order(group, "close", "destroy")
                else:
                    self.assertNotIn("destroy", names)
                    self.assertNotIn("close", names)

    def test_wire_boundary_and_precision(self):
        for n in (8, 16384, 163840):
            self.assertTrue(wire_eligible(n, 2, True, 327680))
        for n in (0, 1, 163841, 163848):
            self.assertFalse(wire_eligible(n, 2, True, 327680))
        self.assertFalse(wire_eligible(8, 2, False, 327680))
        self.assertFalse(wire_eligible(8, 4, True, 327680))

    def test_malformed_votes_are_fatal(self):
        with self.assertRaises(CollectiveFailure):
            phase(lambda _: [(True, None, "")], 2, "prepare", lambda: None)


if __name__ == "__main__":
    unittest.main()
