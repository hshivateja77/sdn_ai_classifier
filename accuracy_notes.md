# Layer 2 QoS Accuracy Improvement Plan
# Current Accuracy: 91.70%

## Confusion Matrix Analysis (What is Going Wrong)

From the confusion matrix output:

| True Class | Being Confused With | Count | Fix |
|----------|-------------------|-------|-----|
| BROWSING | STREAMING        |    55 | Add `iat_std` ratio — STREAMING has very regular IAT  |
| BROWSING | FT               |    84 | Add `active_window_count` feature — FT stays active longer |
| BROWSING | CHAT             |    58 | Min packet threshold already helps; improve IAT features |
| FT       | P2P              |    82 | Add `bwd_fwd_byte_ratio` — P2P has symmetric traffic |
| STREAMING | P2P             |    12 | Add `idle_window_count` — Streaming has fewer idle gaps |
| CHAT vs BROWSING | each other | high | TCP port feature would separate these cleanly |
