# Cactus native probe files

`handoff_probe.bin` is the released probe in Cactus's native format;
`handoff_probe.json` records its layer (28), feature dim (1536), and pooling
width. Cactus ≥ 2.0.1 bundles ship these inside the model bundle for
`Cactus-Compute/gemma-4-e2b-it-hybrid`; they are kept here as the source of truth for
bundle builds and for adding the probe to older cached bundles.

The runtime-neutral checkpoint (same weights, NumPy format) lives at
`src/cactus_hybrid/assets/gemma_e2b_probe.npz` and is what every other engine
integration derives from.
