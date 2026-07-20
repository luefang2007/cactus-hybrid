# Probe asset

`gemma_e2b_probe.npz` is the released Gemma 4 E2B v10.1 single-query probe.
It is trained for layer 28 and scores at most the first 1,024 generated-token
activations. Gemma model use remains subject to the Gemma terms.

`handoff_probe.bin` contains the same weights in Cactus's native format;
`handoff_probe.json` records its layer and dimensions.
