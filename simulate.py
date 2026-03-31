"""
Privacy Budget Cost of Cache Misses in Multi-Client DP Workloads
Extension of cache-locality-simulation — Harish Yerraguntla

Motivation:
  Turbo (Kostopoulou et al., SOSP 2023) proposes effective caching for
  differentially-private databases. Its key insight is that cache hits are
  effectively "free" from a privacy-budget perspective: answering from cache
  avoids spending additional epsilon. Cache misses are expensive because each
  miss triggers a new DP query and consumes privacy budget.

  This extension studies how those caching ideas behave under multi-client
  workloads where clients have partially disjoint hot query sets and therefore
  interfere with one another through a shared cache.

Research question:
  How does client count affect privacy-budget lifetime in shared DP caches, and
  what cache design best preserves locality, minimizes privacy-budget
  consumption, and avoids interference between clients?

Cache designs studied:
  1. NO_CACHE         — baseline, every request is a DP query
  2. SHARED_LRU       — single shared cache (Turbo-like shared-cache baseline)
  3. PARTITIONED      — dedicated cache partition per client
  4. CLIENT_AFFINITY  — key-hash routing: same key always hits same shard

Important note:
  This is a simulation intended to explore multi-client workload effects. It is
  not a measured implementation of Turbo, nor a claim about Turbo's exact
  behavior under deployment.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Privacy budget model
# ─────────────────────────────────────────────────────────────────────────────

EPSILON_TOTAL = 1.0     # total privacy budget per client
EPSILON_PER_QUERY = 0.01  # per-query privacy cost on cache miss

# Simulated latency model (milliseconds)
LATENCY_HIT_BASE = 1.0    # cache hit — serve from memory
LATENCY_MISS_BASE = 22.0  # cache miss — backend DP query (noise + evaluation)
LATENCY_NOCACHE = 22.0    # no cache — every request hits backend
LATENCY_NOISE_STD = 3.0   # standard deviation for latency jitter


# ─────────────────────────────────────────────────────────────────────────────
# LRU Cache
# ─────────────────────────────────────────────────────────────────────────────

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = max(1, capacity)
        self.cache: OrderedDict[int, bool] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: int) -> bool:
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        self.cache[key] = True
        return False

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Workload generator
# ─────────────────────────────────────────────────────────────────────────────

def zipfian_probs(n_keys: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, n_keys + 1, dtype=np.float64)
    probs = 1.0 / ranks ** alpha
    return probs / probs.sum()


def multi_client_stream(
    n_requests: int,
    n_keys: int,
    alpha: float,
    n_clients: int,
    hot_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an interleaved multi-client request stream.

    Each client issues 70% of requests from a private hot subset and 30% from a
    shared Zipfian tail. Interleaving the client streams creates the shared
    workload seen by all cache policies.
    """
    rng = np.random.default_rng(seed)
    hot_size = max(1, int(n_keys * hot_fraction))
    global_probs = zipfian_probs(n_keys, alpha)
    all_requests: List[np.ndarray] = []
    all_clients: List[int] = []
    per_client = n_requests // n_clients

    for c in range(n_clients):
        offset = (c * hot_size) % n_keys
        hot_keys = np.arange(offset, offset + hot_size) % n_keys
        hot_probs = zipfian_probs(len(hot_keys), alpha)
        n_hot = int(per_client * 0.70)
        n_global = per_client - n_hot
        hot_req = rng.choice(hot_keys, size=n_hot, p=hot_probs)
        global_req = rng.choice(n_keys, size=n_global, p=global_probs)
        client_reqs = np.concatenate([hot_req, global_req])
        rng.shuffle(client_reqs)
        all_requests.append(client_reqs)
        all_clients.extend([c] * len(client_reqs))

    combined = list(zip(np.concatenate(all_requests), all_clients))
    rng.shuffle(combined)
    return (
        np.array([r for r, _ in combined]),
        np.array([c for _, c in combined]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# DP budget simulation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DPResult:
    config: str
    n_clients: int
    cache_size: int
    alpha: float
    mean_budget_remaining: float
    min_budget_remaining: float
    exhausted_clients: int
    mean_queries_until_exhaustion: float
    global_hit_rate: float
    miss_rate_at_cache_size: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mean_latency_ms: float


def _sample_latency(rng: np.random.Generator, is_hit: bool) -> float:
    base = LATENCY_HIT_BASE if is_hit else LATENCY_MISS_BASE
    return max(0.1, base + rng.normal(0, LATENCY_NOISE_STD))


def simulate_dp_budget(
    config: str,
    n_requests: int,
    n_keys: int,
    alpha: float,
    cache_size: int,
    n_clients: int,
    hot_fraction: float = 0.05,
    seed: int = 42,
) -> DPResult:
    """Simulate privacy budget consumption and latency under four cache designs.

    All policies are evaluated on the same interleaved multi-client workload.
    """
    requests, client_ids = multi_client_stream(
        n_requests, n_keys, alpha, n_clients, hot_fraction, seed
    )
    rng = np.random.default_rng(seed + 9999)

    client_budgets = {c: EPSILON_TOTAL for c in range(n_clients)}
    client_exhaustion_query = {c: None for c in range(n_clients)}
    client_request_count = {c: 0 for c in range(n_clients)}
    latencies: List[float] = []

    if config == "NO_CACHE":
        for _, client_id in zip(requests, client_ids):
            client_request_count[client_id] += 1
            if client_budgets[client_id] <= 0:
                continue
            client_budgets[client_id] -= EPSILON_PER_QUERY
            if client_budgets[client_id] <= 0 and client_exhaustion_query[client_id] is None:
                client_exhaustion_query[client_id] = client_request_count[client_id]
            latencies.append(_sample_latency(rng, False))
        hit_rate = 0.0

    elif config == "SHARED_LRU":
        cache = LRUCache(capacity=cache_size)
        for key, client_id in zip(requests, client_ids):
            client_request_count[client_id] += 1
            if client_budgets[client_id] <= 0:
                continue
            hit = cache.get(int(key))
            if not hit:
                client_budgets[client_id] -= EPSILON_PER_QUERY
                if client_budgets[client_id] <= 0 and client_exhaustion_query[client_id] is None:
                    client_exhaustion_query[client_id] = client_request_count[client_id]
            latencies.append(_sample_latency(rng, hit))
        hit_rate = cache.hit_rate

    elif config == "PARTITIONED":
        # Naive isolation baseline: each client gets a dedicated cache slice.
        # This may reduce interference but can also fragment capacity.
        node_cap = max(1, cache_size // n_clients)
        caches = [LRUCache(capacity=node_cap) for _ in range(n_clients)]
        total_hits, total_reqs = 0, 0
        for key, client_id in zip(requests, client_ids):
            client_request_count[client_id] += 1
            if client_budgets[client_id] <= 0:
                continue
            hit = caches[int(client_id)].get(int(key))
            total_reqs += 1
            if hit:
                total_hits += 1
            else:
                client_budgets[client_id] -= EPSILON_PER_QUERY
                if client_budgets[client_id] <= 0 and client_exhaustion_query[client_id] is None:
                    client_exhaustion_query[client_id] = client_request_count[client_id]
            latencies.append(_sample_latency(rng, hit))
        hit_rate = total_hits / total_reqs if total_reqs > 0 else 0.0

    elif config == "CLIENT_AFFINITY":
        # Route by key hash so identical keys map to the same shard. This is an
        # alternative to per-client partitioning that preserves sharing by key.
        n_shards = min(n_clients, 8)
        shard_cap = max(1, cache_size // n_shards)
        shards = [LRUCache(capacity=shard_cap) for _ in range(n_shards)]
        total_hits, total_reqs = 0, 0
        for key, client_id in zip(requests, client_ids):
            client_request_count[client_id] += 1
            if client_budgets[client_id] <= 0:
                continue
            shard_id = int(key) % n_shards
            hit = shards[shard_id].get(int(key))
            total_reqs += 1
            if hit:
                total_hits += 1
            else:
                client_budgets[client_id] -= EPSILON_PER_QUERY
                if client_budgets[client_id] <= 0 and client_exhaustion_query[client_id] is None:
                    client_exhaustion_query[client_id] = client_request_count[client_id]
            latencies.append(_sample_latency(rng, hit))
        hit_rate = total_hits / total_reqs if total_reqs > 0 else 0.0

    else:
        raise ValueError(f"Unknown config: {config}")

    exhausted = sum(1 for budget in client_budgets.values() if budget <= 0)
    exhaustion_queries = [v for v in client_exhaustion_query.values() if v is not None]
    mean_until_exhaustion = (
        float(np.mean(exhaustion_queries))
        if exhaustion_queries
        else float(n_requests // n_clients)
    )

    lat_arr = np.array(latencies) if latencies else np.array([LATENCY_NOCACHE])

    return DPResult(
        config=config,
        n_clients=n_clients,
        cache_size=cache_size,
        alpha=alpha,
        mean_budget_remaining=round(float(np.mean(list(client_budgets.values()))), 4),
        min_budget_remaining=round(float(np.min(list(client_budgets.values()))), 4),
        exhausted_clients=exhausted,
        mean_queries_until_exhaustion=round(mean_until_exhaustion, 1),
        global_hit_rate=round(hit_rate, 4),
        miss_rate_at_cache_size=round(1.0 - hit_rate, 4),
        p50_latency_ms=round(float(np.percentile(lat_arr, 50)), 2),
        p95_latency_ms=round(float(np.percentile(lat_arr, 95)), 2),
        p99_latency_ms=round(float(np.percentile(lat_arr, 99)), 2),
        mean_latency_ms=round(float(np.mean(lat_arr)), 2),
    )


# ─────────────────────────────────────────────────────────────────────────────
# MRC by client count
# ─────────────────────────────────────────────────────────────────────────────

def mrc_budget_impact(
    n_requests: int,
    n_keys: int,
    alpha: float,
    client_counts: List[int],
    cache_size_fractions: List[float],
    seed: int = 42,
) -> Dict[str, Dict[str, List[float]]]:
    results: Dict[str, Dict[str, List[float]]] = {}
    for nc in client_counts:
        requests, _ = multi_client_stream(n_requests, n_keys, alpha, nc, 0.05, seed)
        miss_rates: List[float] = []
        budget_lifetimes: List[float] = []
        for frac in cache_size_fractions:
            cap = max(1, int(n_keys * frac))
            cache = LRUCache(capacity=cap)
            for key in requests:
                cache.get(int(key))
            mr = 1.0 - cache.hit_rate
            per_client_requests = n_requests // nc
            budget_lifetime = (
                min(EPSILON_TOTAL / (mr * EPSILON_PER_QUERY), per_client_requests)
                if mr > 0 else per_client_requests
            )
            miss_rates.append(round(mr, 4))
            budget_lifetimes.append(round(budget_lifetime, 1))
        results[str(nc)] = {
            "miss_rates": miss_rates,
            "budget_lifetimes": budget_lifetimes,
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("Privacy Budget Cost of Cache Misses — DP Extension")
    print("Harish Yerraguntla | Inspired by Turbo (Geambasu et al., SOSP 2023)")
    print("=" * 70)

    N_REQ = 20000
    N_KEYS = 5000
    CACHE = 500
    ALPHA = 1.3
    CLIENTS = [1, 2, 5, 10, 20, 50]
    CONFIGS = ["NO_CACHE", "SHARED_LRU", "PARTITIONED", "CLIENT_AFFINITY"]

    print("\n[1/3] Budget consumption + latency vs client count × cache design")
    print(f"      cache={CACHE} ({CACHE / N_KEYS:.0%} of space), alpha={ALPHA}")
    print(f"      epsilon_total={EPSILON_TOTAL}, epsilon_per_query={EPSILON_PER_QUERY}\n")

    dp_results = []
    for nc in CLIENTS:
        for cfg in CONFIGS:
            r = simulate_dp_budget(cfg, N_REQ, N_KEYS, ALPHA, CACHE, nc)
            dp_results.append(r.__dict__)
            print(
                f"  {cfg:18s} | clients={nc:2d} | "
                f"hit={r.global_hit_rate:.1%} | "
                f"exhausted={r.exhausted_clients:2d}/{nc} | "
                f"q_until_exhaust={r.mean_queries_until_exhaustion:6.0f} | "
                f"p99={r.p99_latency_ms:.1f}ms"
            )

    print("\n[2/3] MRC + budget lifetime by client count")
    cache_fracs = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    mrc_data = mrc_budget_impact(N_REQ, N_KEYS, ALPHA, CLIENTS, cache_fracs)

    print("\n  Cache :  " + "  ".join(f"{int(f * 100):3d}%" for f in cache_fracs))
    for nc in CLIENTS:
        mrs = mrc_data[str(nc)]["miss_rates"]
        print(f"  {nc:2d} cli:  " + "  ".join(f"{m:.3f}" for m in mrs))

    print("\n[3/3] Key finding summary")
    idx10 = cache_fracs.index(0.10)
    mr_1 = mrc_data["1"]["miss_rates"][idx10]
    mr_20 = mrc_data["20"]["miss_rates"][idx10]
    bl_1 = mrc_data["1"]["budget_lifetimes"][idx10]
    bl_20 = mrc_data["20"]["budget_lifetimes"][idx10]

    print("\n  At 10% cache size:")
    print(f"    1  client:  miss={mr_1:.1%} → budget lasts ~{int(bl_1):,} requests")
    print(f"    20 clients: miss={mr_20:.1%} → budget lasts ~{int(bl_20):,} requests")
    print(f"    Budget depletes {bl_1 / max(bl_20, 1):.1f}x faster with 20 clients")

    output = {
        "metadata": {
            "paper": "Turbo: Effective Caching in Differentially-Private Databases (SOSP 2023)",
            "extension": (
                "Multi-client locality fragmentation, privacy budget cost, and tail latency"
            ),
            "note": (
                "Simulation inspired by Turbo's cache-hit-is-free intuition; not a measured "
                "implementation of Turbo."
            ),
            "epsilon_total": EPSILON_TOTAL,
            "epsilon_per_query": EPSILON_PER_QUERY,
            "n_keys": N_KEYS,
            "cache_size": CACHE,
            "alpha": ALPHA,
            "configs": CONFIGS,
        },
        "dp_budget_results": dp_results,
        "mrc_budget_impact": mrc_data,
        "key_finding": {
            "miss_rate_1_client": mr_1,
            "miss_rate_20_clients": mr_20,
            "budget_lifetime_1_client": bl_1,
            "budget_lifetime_20_clients": bl_20,
            "budget_depletion_speedup": round(bl_1 / max(bl_20, 1), 1),
        },
    }

    out_path = Path(__file__).with_name("results.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {out_path}")
