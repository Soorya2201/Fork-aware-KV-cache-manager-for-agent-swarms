"""Logic test for the SGLang strategies with fake tree nodes (no SGLang or GPU needed).

  uv run python sglang_ext/test_strategy.py
On CARC, with SGLang installed, it imports the real EvictionStrategy base class instead.
"""
import os, sys, time, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import sglang.srt.mem_cache.evict_policy  # noqa: F401  real base class (CARC)
    REAL = True
except Exception:
    REAL = False
    from abc import ABC, abstractmethod
    class EvictionStrategy(ABC):
        @abstractmethod
        def get_priority(self, node): ...
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        sys.modules[name] = types.ModuleType(name)
    m = types.ModuleType("sglang.srt.mem_cache.evict_policy")
    m.EvictionStrategy = EvictionStrategy
    sys.modules[m.__name__] = m

from forkcache_strategy import DistAwareStrategy, SkiRentalStrategy, _prefix_len

def node(parent, n, age):
    return types.SimpleNamespace(key=[0] * n, parent=parent, last_access_time=time.monotonic() - age)

root = types.SimpleNamespace(key=None, parent=None, last_access_time=0)
a = node(root, 1000, 0); b = node(a, 500, 5.0); c = node(a, 500, 50.0)
assert _prefix_len(b) == 1500
s = SkiRentalStrategy(b=1e-4, c=0.0, pool_tokens=100_000)        # tau = b * pool = 10 s
pb, pc = s.get_priority(b), s.get_priority(c)
assert pb[0] == 1 and pc[0] == 0, (pb, pc)                        # idle 5 s pinned, 50 s expired
assert min(pb, pc) == pc                                          # expired evicted first
d = DistAwareStrategy([[1200, 0.0], [1e12, 30.0]])
assert d.get_priority(a)[0] == 0 and d.get_priority(b)[0] == 1 and d.get_priority(c)[0] == 0
print(f"strategy logic ok (base class: {'real SGLang' if REAL else 'stand-in'})")

if REAL:
    # End to end inside the installed SGLang: CLI choice, cache construction, eviction order.
    import json
    import torch
    import forkcache_strategy as fs
    import sglang.srt.server_args as sa
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, EvictParams
    fs.register(); fs.register()                                   # idempotent
    assert {"skirental", "distaware"} <= set(sa.RADIX_EVICTION_POLICY_CHOICES)

    class Alloc:
        device = torch.device("cpu")
        freed = []
        def free(self, idx): self.freed.extend(idx.tolist())

    def build(policy, cfg):
        os.environ[fs.CONFIG_ENV] = json.dumps(cfg)
        al = Alloc()
        c = RadixCache(CacheInitParams(disable=False, req_to_token_pool=None,
                                       token_to_kv_pool_allocator=al, page_size=1, eviction_policy=policy))
        return c, al

    for policy, cfg, cls in [("skirental", {"b": 1e-4, "c": 0.0, "pool_tokens": 100_000}, SkiRentalStrategy),
                             ("distaware", {"thresholds": [[1e12, 30.0]]}, DistAwareStrategy)]:
        cache, al = build(policy, cfg)
        assert isinstance(cache.eviction_strategy, cls), type(cache.eviction_strategy)
        # two idle agents: A idle 5 s (inside its keep window), B idle 100 s (expired)
        cache.insert(InsertParams(key=RadixKey(list(range(0, 50))), value=torch.arange(0, 50)))
        cache.insert(InsertParams(key=RadixKey(list(range(1000, 1050))), value=torch.arange(50, 100)))
        now = time.monotonic()
        for ch in cache.root_node.children.values():
            ch.last_access_time = now - (5.0 if ch.key.token_ids[0] == 0 else 100.0)
        cache.evict(EvictParams(num_tokens=10))
        assert al.freed and min(al.freed) >= 50, (policy, al.freed[:5])  # expired B goes first
        print(f"SGLang RadixCache + {policy}: built, expired agent evicted first")
    lru, _ = build("lru", {})
    assert type(lru.eviction_strategy).__name__ == "LRUStrategy"
    print("SGLang end-to-end ok")
