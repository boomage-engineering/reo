# `engine/` — Real-Time Heuristics, Classical ML & HDBSCAN TLS Clusterer

Runs in userspace (`< 2 ms` per 30 s window) to evaluate versioned heuristics (`H1..Hk` with threshold margins), leakage-checked LightGBM/RF classifiers, and unsupervised HDBSCAN TLS flow clusters, pushing progressive enforcement rules back to eBPF maps.
