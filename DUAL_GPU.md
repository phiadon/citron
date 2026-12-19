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
