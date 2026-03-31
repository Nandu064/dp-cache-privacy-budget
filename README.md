# Multi-Client Locality Fragmentation in Differentially Private Caching Systems

An empirical simulation study of how concurrent client workloads fragment cache locality, accelerate privacy budget depletion, and increase tail latency in shared DP caching infrastructure.

**Harish Yerraguntla** · [Portfolio](https://nandu064.github.io/portfolio/) · [GitHub](https://github.com/Nandu064)

---

## What this is

[Turbo (Kostopoulou et al., SOSP 2023)](https://dl.acm.org/doi/10.1145/3600006.3613174) proposes an effective caching layer for differentially-private databases. Its core insight: cache hits are "free" from a privacy perspective — only cache misses spend epsilon from a client's finite privacy budget. Turbo shows 1.7–15.9× budget savings over simpler cache designs.

**But Turbo evaluates single-tenant workloads.**

This study asks: what happens when multiple clients with different query patterns share the same DP cache? And how do different cache architectures compare on privacy budget preservation, hit rate, and tail latency under real multi-tenant conditions?

---

## Research question

> How can we design caching systems for multi-tenant DP environments that preserve locality, minimize privacy budget consumption, and avoid interference between clients — without increasing deployment complexity?

---

## Cache designs studied

| Config | Description |
|---|---|
| `NO_CACHE` | Baseline — every request is a fresh DP query |
| `SHARED_LRU` | Single global LRU cache (Turbo's implicit baseline) |
| `PARTITIONED` | Cache split into per-client dedicated partitions |
| `CLIENT_AFFINITY` | Key-hash routing — same key always hits the same shard |

---

## Key findings

At 10% cache size (consistent with Turbo's evaluation range), Zipfian α = 1.3, ε_total = 1.0, ε/miss = 0.01:

### Privacy budget lifetime (Shared LRU)

| Clients | Miss rate | Budget lifetime | vs 1 client |
|---|---|---|---|
| 1  | 4.1%  | ~2,424 requests | — |
| 2  | 5.7%  | ~1,754 requests | 1.4× faster |
| 5  | 12.4% | ~807 requests   | 3.0× faster |
| 10 | 19.2% | ~522 requests   | 4.6× faster |
| 20 | 27.9% | ~359 requests   | **6.8× faster** |
| 50 | 26.9% | ~371 requests   | plateaus |

**Budget depletes 6.8× faster with 20 clients than with 1 client — at the same cache size, same total traffic, same ε parameters.**

### Cache design comparison at 20 clients (10% total cache)

| Config | Hit rate | Queries until exhaustion | P99 latency |
|---|---|---|---|
| NO_CACHE        | 0%    | 100  | ~28 ms |
| SHARED_LRU      | 72.0% | 357  | ~27 ms |
| CLIENT_AFFINITY | 71.7% | 353  | ~27 ms |
| PARTITIONED     | 56.1% | 228  | ~28 ms |

**CLIENT_AFFINITY routing matches Shared LRU on aggregate hit rate** while routing the same key deterministically to the same shard — reducing cross-client pollution without the per-shard capacity penalty of strict partitioning. PARTITIONED degrades sharply as N grows because each client's shard shrinks proportionally.

---

## The mechanism: working set expansion

Each client has a private hot query subset (5% of keys, Zipfian-distributed). When N clients share a global LRU, the cache must cover all N disjoint hot subsets simultaneously. As client count grows:

1. Hot subsets compete for the same LRU slots
2. Eviction frequency rises
3. Miss rate increases
4. Each client burns ε faster

At 1 client, a 10% cache captures 95.9% of requests. At 20 clients, the same 10% cache captures only 72.1%. This locality fragmentation is structural — it cannot be fixed by simply adding more cache; the working set grows with client count.

---

## Why this matters for Turbo

PMW-Bypass's effectiveness depends directly on cache hit rate. In multi-client deployments, hit rate degrades as client count grows — the locality structure Turbo relies on fragments as the shared working set expands. A partition-aware or key-affinity extension of Turbo would preserve per-client locality and extend budget lifetime significantly without changing the DP accounting model.

**Open questions this raises:**

1. Can Turbo's PMW-Bypass be extended to multi-tenant settings with per-client budget accounting in shared shards?
2. Given total cache C and N clients, what partition strategy maximizes aggregate budget lifetime under Zipfian workloads?
3. Does the 6.8× depletion speedup hold under Rényi DP composition (Turbo's actual accounting), or does tighter composition change the crossover?
4. How does this interact with Privacy Budget Scheduling (OSDI 2021)? If the scheduler knows clients share a cache, can it optimize query ordering to reduce fragmentation?

---

## Connection to prior work

- **Turbo (SOSP 2023)** — caching for DP databases, single-tenant evaluation. This study surfaces the multi-tenant gap in budget lifetime.
- **Cookie Monster (SOSP 2024)** — on-device DP budget management. This study shows the backend cache architecture affects how fast that budget is consumed in shared infrastructure.
- **Packing Privacy Budget Efficiently (EuroSys 2025)** — efficient budget packing. Cache miss rate is a direct input to how much budget needs packing per client.
- **Privacy Budget Scheduling (OSDI 2021)** — schedules queries across time. This study shows cache design determines the query rate that scheduling must handle.
- **Cache locality simulation** — [github.com/Nandu064/cache-locality-simulation](https://github.com/Nandu064/cache-locality-simulation) — base simulation this work extends, connecting to Ding et al. TOMPECS 2025.

---

## Honest scope

This is a simulation study using simple additive composition (each miss costs ε_per_query = 0.01, total budget = ε_total = 1.0). Real DP systems use Rényi DP or moments accountant, which give tighter bounds. The qualitative finding — more clients = faster budget depletion — holds under any additive model. Exact multipliers would differ with tighter accounting.

Latency values are modeled (1 ms cache hit / 22 ms backend DP query baseline + Gaussian jitter). Real backend latency depends on PMW evaluation cost and dataset size.

**Next step:** Integrate with Turbo's open-source PMW-Bypass code ([github.com/columbia/turbo](https://github.com/columbia/turbo)) and replay CitiBike/Covid traces with N synthetic client streams to measure real budget lifetime under Turbo's DP accounting.

---

## Running it

```bash
pip install -r requirements.txt
python simulate.py
# writes results.json
open dashboard.html   # interactive dashboard (no server needed — data is embedded)
```

## Files

```
simulate.py      simulation engine — 4 cache configs + latency model
dashboard.html   interactive dashboard — all data embedded inline, opens locally
results.json     raw simulation output (also embedded in dashboard)
requirements.txt    numpy only
```

## Citation

If this work is useful, please also cite:

```
Kostopoulou et al., "Turbo: Effective Caching in Differentially-Private Databases,"
SOSP 2023. https://dl.acm.org/doi/10.1145/3600006.3613174
```
