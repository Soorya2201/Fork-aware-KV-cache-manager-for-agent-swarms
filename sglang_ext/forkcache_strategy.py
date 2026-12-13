"""
SGLang eviction strategies for idle-agent KV (Phase 4.1).

Plugs into SGLang's pluggable radix eviction (mem_cache/evict_policy.py) without
forking it. A node whose KV has been idle for less than its keep threshold is
"pinned": every unpinned node is evicted first (LRU), and pinned nodes go only
when nothing else is left, earliest deadline first. This matches budget mode of
forkcache-sim's ski_rental policy, so simulator and server can be compared.

  FORKCACHE_EVICTION_CONFIG='{"b": 5.1e-5, "c": 1.2e-10, "pool_tokens": 300000}' \
    python -m sglang.launch_server ... --radix-eviction-policy skirental

  FORKCACHE_EVICTION_CONFIG='{"thresholds": [[1024, 12.0], [4096, 30.0], [1e12, 0.0]]}' \
    python -m sglang.launch_server ... --radix-eviction-policy distaware

SGLang (checked against 0.5.10) has no strategy registry and no config flag: the policy
name is matched in RadixCache.__init__. register() adds the two names to the CLI choices
and wraps RadixCache.__init__ (builds the cache as "lru", then swaps in our strategy).
The config comes from the environment variable above.

b, c: prefill curve R(L) = a + bL + cL^2 in seconds (bench/prefill_curve.py; a is unused).
  ... --radix-eviction-policy fadistaware   (config adds "keep": [[L_upper, fraction], ...])
  ... --radix-eviction-policy continuum | ttl  (config {"ttl": s, "b", "c", "pool_tokens"}; baselines)

pool_tokens: KV pool size (SGLang logs it as max_total_num_tokens); sets c_mem = 1/pool_tokens.
thresholds: [[L_upper, theta_seconds], ...] fitted offline (theta 0 = never pin).
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import os
import sys
import time
from typing import Tuple

from sglang.srt.mem_cache.evict_policy import EvictionStrategy


def _prefix_len(node) -> int:
    """Tokens from the root to the end of this node (the context an idle agent holds)."""
    n, total = node, 0
    while n is not None and n.key is not None:
        total += len(n.key)
        n = n.parent
    return total


class SkiRentalStrategy(EvictionStrategy):
    """Pin for tau(L) = R(L) / (c_mem L) after the last access, then plain LRU."""

    def __init__(self, b: float, c: float = 0.0, pool_tokens: int = 1, a: float = 0.0):
        self.b, self.c, self.pool = float(b), float(c), float(pool_tokens)

    def tau(self, L: int) -> float:
        if L <= 0:
            return 0.0
        return (self.b * L + self.c * L * L) * self.pool / L   # = (b + cL) * pool_tokens

    def get_priority(self, node) -> Tuple[int, float]:
        deadline = node.last_access_time + self.tau(_prefix_len(node))
        if time.monotonic() < deadline:
            return (1, deadline)          # pinned: evicted last, earliest deadline first
        return (0, node.last_access_time)  # expired: LRU


class DistAwareStrategy(EvictionStrategy):
    """Pin for a fitted threshold theta(L) looked up from an offline table."""

    def __init__(self, thresholds):
        rows = sorted((float(u), float(t)) for u, t in thresholds)
        self.uppers = [u for u, _ in rows]
        self.thetas = [t for _, t in rows]

    def theta(self, L: int) -> float:
        i = bisect.bisect_left(self.uppers, L)
        return self.thetas[min(i, len(self.thetas) - 1)]

    def get_priority(self, node) -> Tuple[int, float]:
        th = self.theta(_prefix_len(node))
        deadline = node.last_access_time + th
        if th > 0 and time.monotonic() < deadline:
            # Furthest predicted return evicted first among pinned (per-agent Belady).
            return (1, -deadline)
        return (0, node.last_access_time)


class TTLStrategy(EvictionStrategy):
    """Baseline: Continuum-style time-to-live (Li et al. 2025; our reimplementation, not their code).

    Continuum pins a paused agent's KV for a TTL taken from the profiled pause length, and only
    when pinning is cheaper than recomputing (rent x TTL < recompute cost). SGLang's radix tree
    has no agent ids, so the TTL is one profiled value (1.25 x the mean pause in the trace) rather
    than a per-agent online estimate. gate=False drops the cost check (pin every context for the
    TTL): the stronger variant under a fixed pool. Pinned nodes go furthest deadline first.
    """

    def __init__(self, ttl: float, b: float = 0.0, c: float = 0.0, pool_tokens: int = 1, gate: bool = True, a: float = 0.0):
        self.ttl, self.gate = float(ttl), bool(gate)
        self.ski = SkiRentalStrategy(b, c, pool_tokens)

    def get_priority(self, node) -> Tuple[int, float]:
        if self.gate and self.ttl >= self.ski.tau(_prefix_len(node)):
            return (0, node.last_access_time)          # keeping costs more than recomputing
        deadline = node.last_access_time + self.ttl
        if time.monotonic() < deadline:
            return (1, -deadline)
        return (0, node.last_access_time)


class ForkAwareDistAware(DistAwareStrategy):
    """distaware + fork point (paper/model.md 5.3): keep only the prefix the next call reuses.

    The app rebuilds a windowed history every turn, so the next prompt reuses only the first
    ~30-55% of an idle agent's context. When a request finishes, its path in the radix tree is
    split at keep(L) x L (keep = largest reused fraction seen for that length bucket, + 2%) and
    the part after the split is marked dead: it is evicted before anything else. The kept prefix
    is pinned like distaware. A dead node that a later request touches is live again.
    """

    def __init__(self, thresholds, keep):
        super().__init__(thresholds)
        rows = sorted((float(u), float(k)) for u, k in keep)
        self.k_up = [u for u, _ in rows]
        self.k_frac = [k for _, k in rows]

    def keep_frac(self, L: int) -> float:
        i = bisect.bisect_left(self.k_up, L)
        return self.k_frac[min(i, len(self.k_frac) - 1)]

    def get_priority(self, node) -> Tuple[int, float]:
        dead_at = getattr(node, "_fc_dead_at", None)
        if dead_at is not None and node.last_access_time <= dead_at:
            return (-1, node.last_access_time)          # past the fork point: goes first
        L = getattr(node, "_fc_L", None) or _prefix_len(node)
        th = self.theta(L)
        deadline = node.last_access_time + th
        if th > 0 and time.monotonic() < deadline:
            return (1, -deadline)
        return (0, node.last_access_time)

    def mark_tail(self, cache, key) -> int:
        """Split the finished request's path at the fork point; mark the rest dead. Returns kept tokens."""
        L = len(key)
        ps = max(1, int(getattr(cache, "page_size", 1) or 1))
        keep = int(self.keep_frac(L) * L) // ps * ps
        now = time.monotonic()
        node, pos, k = cache.root_node, 0, key
        while len(k):
            child = node.children.get(cache.get_child_key_fn(k))
            if child is None:
                break
            n = cache.key_match_fn(child.key, k)
            if n < len(child.key):
                break
            if pos >= keep:
                child._fc_dead_at = now
            elif pos + n > keep:
                cut = (keep - pos) // ps * ps
                if cut > 0:
                    child = cache._split_node(child.key, child, cut)   # child = kept part now
                    n = cut
                else:
                    child._fc_dead_at = now
            if getattr(child, "_fc_dead_at", None) is None or child.last_access_time > child._fc_dead_at:
                child._fc_L = L
            pos += n
            k = k[n:]
            node = child
        return keep


CONFIG_ENV = "FORKCACHE_EVICTION_CONFIG"
POLICIES = ("skirental", "distaware", "fadistaware", "continuum", "ttl")


def make_strategy(name: str, cfg: dict | None = None) -> EvictionStrategy:
    cfg = json.loads(os.environ.get(CONFIG_ENV, "{}")) if cfg is None else cfg
    if name == "skirental":
        return SkiRentalStrategy(**cfg)
    if name == "distaware":
        return DistAwareStrategy(cfg["thresholds"])
    if name == "fadistaware":
        return ForkAwareDistAware(cfg["thresholds"], cfg["keep"])
    if name == "continuum":
        return TTLStrategy(**{**cfg, "gate": True})
    if name == "ttl":
        return TTLStrategy(**{**cfg, "gate": False})
    raise ValueError(name)


def register() -> None:
    """Make --radix-eviction-policy skirental|distaware work in an unmodified SGLang."""
    import sglang.srt.server_args as sa
    new = [n for n in POLICIES if n not in sa.RADIX_EVICTION_POLICY_CHOICES]
    if hasattr(sa, "add_radix_eviction_policy_choices"):
        sa.add_radix_eviction_policy_choices(new)
    else:
        sa.RADIX_EVICTION_POLICY_CHOICES.extend(new)

    from sglang.srt.mem_cache import radix_cache as rc
    orig = rc.RadixCache.__init__
    if getattr(orig, "_forkcache", False):
        return

    def __init__(self, params, *a, **kw):
        name = (getattr(params, "eviction_policy", None) or "lru").lower()
        if name not in POLICIES:
            return orig(self, params, *a, **kw)
        orig(self, dataclasses.replace(params, eviction_policy="lru"), *a, **kw)
        self.eviction_policy = name
        self.eviction_strategy = make_strategy(name)
        print(f"[forkcache] radix eviction policy {name}: {os.environ.get(CONFIG_ENV, '{}')}",
              file=sys.stderr, flush=True)

    __init__._forkcache = True
    rc.RadixCache.__init__ = __init__

    # fork-aware: after a finished request is inserted, split its path at the fork point
    orig_finish = rc.RadixCache.cache_finished_req

    def cache_finished_req(self, req, *a, **kw):
        if not isinstance(getattr(self, "eviction_strategy", None), ForkAwareDistAware):
            return orig_finish(self, req, *a, **kw)
        self._fc_finishing = True
        try:
            return orig_finish(self, req, *a, **kw)
        finally:
            self._fc_finishing = False

    orig_insert = rc.RadixCache.insert

    def insert(self, params, *a, **kw):
        res = orig_insert(self, params, *a, **kw)
        if getattr(self, "_fc_finishing", False) and not self.disable:
            try:
                self.eviction_strategy.mark_tail(self, params.key)
            except Exception as e:      # never break serving over the optimisation
                print(f"[forkcache] mark_tail failed: {e!r}", file=sys.stderr, flush=True)
        return res

    rc.RadixCache.cache_finished_req = cache_finished_req
    rc.RadixCache.insert = insert
