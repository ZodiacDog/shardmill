# shardmill SCRAWL Policy Layer (ROSETTA v1.5.0)

Deterministic policy gates compiled to compact `.syn` frames and verified for
100% exhaustive 3-way parity across **SCRAWL**, **Python** (`shardmill/policy.py`),
and **Rust** (`rust/src/policy.rs`):

| Program | Domain | Purpose |
| --- | --- | --- |
| `curation_gate.scrawl` | 64 states | Document admission (DROP/KEEP) & quality tier (REJECT/STANDARD/HIGH_SIGNAL) |
| `pack_policy.scrawl` | 48 states | Sequence packing action (SKIP/PACK_BFD/SPLIT_AND_PACK/ISOLATE_BLOCK) & shard flush |
| `curriculum_gate.scrawl` | 48 states | Online high-signal sample weighting & adaptive gradient clipping |

Total exhaustive parity states: **160 / 160**.

```bash
python3 scrawl/check_scrawl.py --rust rust/target/release/shardmill-rs
```
