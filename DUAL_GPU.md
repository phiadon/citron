# Dual Radeon HTTP inference

This branch merges gdexkarma's RDNA4 layout changes with upstream ad5f81d.
Use the normal build and a Q8_0 DFlash2 model with BF16 selector tables.
For a two-card RX 9060 XT setup, start the HTTP server with

```sh
CITRON_SPLIT_GROUP=3 CITRON_DRAFT_GPU=1 bin/citron --gpu 0 --listen 127.0.0.1:8080 \
  --model "$target" --draft "$draft" --context-size 131072 --prefill-batch 512
```

Group numbers start at zero. Groups before the boundary run on GPU 0.
GPU 1 runs the remaining groups, output head and private draft graph.
A Vulkan queue wait completes the producer readback before a host copy
and upload to the consumer. The draft graph reads five target taps via
host memory. This trades synchronization and a private head for lower VRAM
pressure. Each device needs enough space for its groups and scratch.

Use ordinary, non-looped inference. With drafting, set both variables and
use a prefill batch no greater than 2048. Omit both variables for the
original device placement. A split of zero disables target splitting.
The separate draft GPU option applies to the HTTP prompt cache only.
The group boundary depends on the graph and context size. Check the
arena sizes logged on first inference before tuning it.

## Experimental HTTP optimisations

With a private DFlash2 GPU and non-looped inference, the server retains the trunk, draft graph and initial output head. Two more output heads are cached by candidate count and penalties. Reusing an existing head avoids reloading weights. New heads each need approximately 415 MiB on the final target GPU for this model. Set `CITRON_HEAD_CACHE=0` before launch to use the old full-rebuild path. Batch changes still rebuild the graph.

Split Vulkan submissions now group restore and checkpoint commands per queue. The independent second-device prefix may run concurrently with the first device. The residual copy still waits for GPU 0, and dependent GPU 1 computation remains ordered after the copy.

- `CITRON_DRAFT_STATS=1` emits JSON prefixed by citron_draft to stderr for completed speculative generations. The widths array is indexed by proposal count 0 through 7. Each tuple contains round count, accepted proposals and total elapsed seconds. Counts include work done on the last round before output truncation.
- `CITRON_LEARN_COSTS=1` uses graph-local greedy round timings to initialise later adaptive windows. It needs eight observations each at width one and the corresponding measured width. Unobserved costs retain the original seed. Confidence estimates restart each request. This option defaults off pending comparisons.

Run `rake test` and compile `cc test/split_schedule.c -lvulkan -o /tmp/split_schedule` to test mocked queue ordering without a GPU. Hardware verification is required before production use.
