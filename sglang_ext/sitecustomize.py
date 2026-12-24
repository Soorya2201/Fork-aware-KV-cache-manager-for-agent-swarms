# Loaded automatically by every Python process started with PYTHONPATH=sglang_ext,
# including SGLang's scheduler subprocesses, so the strategies are registered everywhere.
try:
    import forkcache_strategy
    forkcache_strategy.register()
except Exception as e:  # never break interpreter start-up
    import sys
    print(f"[forkcache] eviction strategies not registered: {e}", file=sys.stderr)

# --attention-backend forkquant (sglang_ext/forkquant_backend.py). The backend module imports
# the Triton backend, so it is loaded only when a server actually picks forkquant.
try:
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
    from sglang.srt.server_args import add_attention_backend_choices

    def _create_forkquant(runner):
        from forkquant_backend import ForkQuantAttnBackend
        return ForkQuantAttnBackend(runner)

    if "forkquant" not in ATTENTION_BACKENDS:
        add_attention_backend_choices(["forkquant"])
        ATTENTION_BACKENDS["forkquant"] = _create_forkquant
except Exception as e:
    import sys
    print(f"[forkquant] attention backend not registered: {e}", file=sys.stderr)
