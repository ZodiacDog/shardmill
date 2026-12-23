# Training-loop support in shardmill

Author and lead: Michael L. McKnight (ML), ML Innovations Research Lab.
Contributor: Korg (AI assistant, Grok Bot).

`shardmill/training.py` sits after packing and shard writing. It is pure
Python standard library; NumPy and PyTorch are optional. It does not train a
model itself. It prepares batches, orders data, watches step health, and
reports how much compute padding would have wasted, so it can be wired into an
existing training loop.

## Zero-waste packing and boundary isolation

Packing puts several documents into one fixed-length block instead of padding
each document on its own. To keep documents from influencing each other, every
`PackedBlock` records the boundaries:

| Field | Meaning |
| --- | --- |
| `tokens` | Token ids, length `seq_len`, padded at the end |
| `doc_ids` | Source document index for each position; `-1` for padding |
| `cu_seqlens` | Cumulative segment offsets, e.g. `[0, 120, 512]`, in the layout used by variable-length attention kernels |
| `loss_mask` | `1` where the position contributes to the loss, `0` for padding (and, optionally, for the first token of each document via `mask_first_token_per_doc`) |
| `attention_boundaries` | `(start, end)` span of each document segment inside the block |

`build_block_diagonal_mask(block)` builds the explicit causal
block-diagonal attention mask: position `q` may attend to position `k`
only when `k <= q` and both positions belong to the same document segment.
Padding positions attend to nothing. It is O(seq_len squared) and meant for
checking correctness or small sequences; in a real model, pass `cu_seqlens`
or `doc_ids` to an attention implementation that supports packed sequences.

Documents longer than `seq_len` are split into consecutive chunks, and each
chunk is packed like a separate segment. With `boundary_mode=True`, every
document gets its own block.

## Dynamic curriculum gating

Two pieces work together:

- `CurriculumSampler` orders blocks by difficulty. Without explicit
  difficulties it uses unique-token density as a proxy. Modes are
  `easy_to_hard`, `hard_to_easy`, and `high_signal_first` (mid-high
  difficulty first). Ordering is deterministic, with block index as the
  tie-breaker.
- The SCRAWL `curriculum_gate` decides, for each step, a sample weight
  (skip, normal, or high signal) and a clip mode from the loss-ratio bucket,
  gradient-norm bucket, warmup flag, and online-filter flag. The same gate is
  implemented in Python, Rust, and SCRAWL with exhaustive parity.

## Stability watchdog

`StabilityWatchdog` watches loss and gradient norm at every step.

- Non-finite loss or gradient norm: the step is skipped and the learning-rate
  scale is multiplied by `lr_backoff_factor` (down to `min_lr_scale`).
- During the first `warmup_steps` steps the gate runs in warmup mode.
- After warmup, a robust MAD z-score compares the loss with the rolling median
  of the last `window_size` losses. A z-score at or above
  `mad_spike_threshold` combined with an elevated gradient norm counts as a
  spike.
- A skipped spike or a skipped step with a severe gradient halves the
  learning-rate scale. Spike losses are not added to the rolling window, so
  they do not move the baseline.
- On healthy steps the scale recovers multiplicatively by
  `lr_recovery_rate` until it reaches 1.0.

Each step returns a `StepDecision` with the sample weight, clip mode,
whether to skip, the learning-rate scale, the loss ratio, buckets, the MAD
z-score, and a reason string. The watchdog can be saved and restored with
`state_dict` / `load_state_dict`.

`simulate_training_loop(blocks, loss_fn=..., naive_blocks_equiv=...)` runs
the watchdog over packed blocks with a deterministic synthetic loss curve (or
your own `loss_fn` returning `(loss, grad_norm)`) and returns
`TrainingTelemetry`: steps executed and skipped, high-signal steps,
learning-rate backoffs, and, when `naive_blocks_equiv` is set to
`packing_result.stats.naive_blocks`, the wasted-FLOP reduction compared
with naive padded training.

## Batching and token budgets

- `compute_grad_accum(target_tokens_per_step=..., seq_len=..., micro_batch_size=..., world_size=...)`
  returns the gradient accumulation steps needed to reach a global token
  budget, and the effective tokens per step.
- `TokenBudgetBatcher(max_tokens_per_batch)` groups blocks into
  micro-batches that respect a token budget.

## Checkpointable ShardStream

`ShardStream(blocks)` walks packed blocks in order and supports
`next_block`, `next_batch(batch_size)`, and `remaining()`.
`state_dict()` returns `{"epoch", "cursor", "total"}`, and
`load_state_dict` restores the cursor, so a resumed run continues at the
same block. Save it next to the model and optimizer state.

For shards on disk, `ShardReader.iter_blocks(start_shard=..., start_block=...)`
resumes reading from a shard and block offset, verifying each shard as it goes.

## Optional NumPy and PyTorch integration

`ShardStream.to_numpy_batch(batch)` returns `input_ids`, `doc_ids`,
and `loss_mask` as NumPy arrays; `to_torch_batch(batch)` returns the
same fields as tensors. Both import the library only when called, and shardmill
does not install either one. Install NumPy with `pip install "shardmill[numpy]"`.

## Example

```python
from shardmill import pack_sequences, simple_tokenize, ShardStream, StabilityWatchdog

docs = ["...", "..."]
packed = pack_sequences([simple_tokenize(d) for d in docs], seq_len=2048)
stream = ShardStream(packed.blocks)
watchdog = StabilityWatchdog()

batch = stream.next_batch(4)
# feed batch tokens, doc_ids / cu_seqlens, and loss_mask to your model
decision = watchdog.observe(loss=2.4, grad_norm=0.8)
if decision.should_skip:
    ...  # skip the optimizer step
checkpoint = {"stream": stream.state_dict(), "watchdog": watchdog.state_dict()}
```
