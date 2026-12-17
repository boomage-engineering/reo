# `collector/` — Ringbuf Consumer & Feature Aggregator

Consumes eBPF ringbuf events (or replay fixtures), computes Crypto-Aegis directional packet-size/IAT statistics (`arXiv:1910.09272`) and port-agnostic TLS handshake/payload features (`arXiv:2109.03878`), and emits canonical `TelemetryWindow` records matching [`../schemas/telemetry_window.schema.json`](../schemas/telemetry_window.schema.json).
