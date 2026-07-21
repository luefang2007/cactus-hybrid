#!/usr/bin/env python3
"""Fabricate a tiny random-weight gemma-4-e2b-it-hybrid GGUF for smoke testing.

The model is NOT meaningful: 4 layers, hidden 1536, 4 heads, random weights.
Only two things are real:
  - the tokenizer, copied (truncated) from upstream/models/ggml-vocab-gemma-4.gguf
  - the handoff-probe tensors, taken from gemma_e2b_probe.npz

probe_layer is set to 2 (the KV drives the runtime; the real converter
writes 28) so the probe path executes end to end:

  llama-cli -m tiny-gemma-4-e2b-it-hybrid.gguf -p "hi" -n 8 -st
  llama-server -m tiny-gemma-4-e2b-it-hybrid.gguf  ->  "confidence" in responses

Usage (venv with numpy + upstream gguf-py on sys.path):
  python3 make_test_gguf.py [-o tiny-gemma-4-e2b-it-hybrid.gguf]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'upstream', 'gguf-py'))

import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter

ARCH       = "gemma-4-e2b-it-hybrid"
VOCAB_SRC  = os.path.join(HERE, 'upstream', 'models', 'ggml-vocab-gemma-4.gguf')
PROBE_NPZ  = os.path.join(HERE, '..', '..', 'src', 'cactus_hybrid', 'assets', 'gemma_e2b_probe.npz')

N_VOCAB     = 16384
N_LAYER     = 4
N_EMBD      = 1536
N_FF        = 256
N_HEAD      = 4
N_HEAD_KV   = 1
HEAD_DIM    = 64
N_SWA       = 512
SWA_PATTERN = [True, True, False, True]  # layer 2 is full-attention
PROBE_LAYER = 2


def load_vocab(path: str, n_vocab: int):
    r = GGUFReader(path)
    f = r.fields
    tokens = f['tokenizer.ggml.tokens'].contents()
    scores = f['tokenizer.ggml.scores'].contents()
    types  = f['tokenizer.ggml.token_type'].contents()
    merges = f['tokenizer.ggml.merges'].contents()

    tokens = tokens[:n_vocab]
    scores = scores[:n_vocab]
    types  = types[:n_vocab]

    # keep only merges whose parts and result are all inside the kept vocab
    kept = set(tokens)
    merges_kept = []
    for m in merges:
        pos = m.find(' ', 1)
        if pos < 0:
            continue
        a, b = m[:pos], m[pos + 1:]
        if a in kept and b in kept and (a + b) in kept:
            merges_kept.append(m)

    special = {}
    for key in ('bos_token_id', 'eos_token_id', 'unknown_token_id', 'padding_token_id', 'mask_token_id'):
        fld = f.get(f'tokenizer.ggml.{key}')
        if fld is not None:
            tid = int(fld.contents())
            assert tid < n_vocab, f'{key}={tid} outside truncated vocab'
            special[key] = tid

    return tokens, scores, types, merges_kept, special


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', '--output', default=os.path.join(HERE, 'tiny-gemma-4-e2b-it-hybrid.gguf'))
    args = ap.parse_args()

    rng = np.random.default_rng(42)

    def w2(shape, scale=0.02):
        return (rng.standard_normal(shape) * scale).astype(np.float16)

    def norm1(n):
        return np.ones(n, dtype=np.float32)

    print(f'loading vocab from {VOCAB_SRC}')
    tokens, scores, types, merges, special = load_vocab(VOCAB_SRC, N_VOCAB)
    print(f'  {len(tokens)} tokens, {len(merges)} merges kept, special = {special}')

    probe = np.load(PROBE_NPZ)

    w = GGUFWriter(args.output, ARCH)

    w.add_type('model')
    w.add_name('tiny-gemma-4-e2b-it-hybrid-test')
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    w.add_quantization_version(2)

    w.add_uint32 (f'{ARCH}.block_count',        N_LAYER)
    w.add_uint32 (f'{ARCH}.context_length',     4096)
    w.add_uint32 (f'{ARCH}.embedding_length',   N_EMBD)
    w.add_uint32 (f'{ARCH}.feed_forward_length', N_FF)
    w.add_uint32 (f'{ARCH}.attention.head_count',    N_HEAD)
    w.add_uint32 (f'{ARCH}.attention.head_count_kv', N_HEAD_KV)
    w.add_float32(f'{ARCH}.attention.layer_norm_rms_epsilon', 1e-6)
    w.add_uint32 (f'{ARCH}.attention.key_length',       HEAD_DIM)
    w.add_uint32 (f'{ARCH}.attention.value_length',     HEAD_DIM)
    w.add_uint32 (f'{ARCH}.attention.key_length_swa',   HEAD_DIM)
    w.add_uint32 (f'{ARCH}.attention.value_length_swa', HEAD_DIM)
    w.add_uint32 (f'{ARCH}.attention.sliding_window',   N_SWA)
    w.add_array  (f'{ARCH}.attention.sliding_window_pattern', SWA_PATTERN)
    w.add_uint32 (f'{ARCH}.attention.shared_kv_layers', 0)
    w.add_uint32 (f'{ARCH}.embedding_length_per_layer_input', 0)
    w.add_float32(f'{ARCH}.rope.freq_base',     1000000.0)
    w.add_float32(f'{ARCH}.rope.freq_base_swa', 10000.0)
    w.add_uint32 (f'{ARCH}.rope.dimension_count',     HEAD_DIM)
    w.add_uint32 (f'{ARCH}.rope.dimension_count_swa', HEAD_DIM)

    w.add_probe_layer(PROBE_LAYER)
    w.add_probe_tokens_max(1024)

    # tokenizer
    w.add_tokenizer_model('gemma4')
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_token_merges(merges)
    for key, tid in special.items():
        w.add_uint32(f'tokenizer.ggml.{key}', tid)
    w.add_add_space_prefix(False)
    w.add_add_bos_token(True)

    # tensors (numpy shape (rows, cols) -> gguf ne (cols, rows))
    w.add_tensor('token_embd.weight', w2((N_VOCAB, N_EMBD)))
    w.add_tensor('output_norm.weight', norm1(N_EMBD))

    # full-attention rope: partial_rotary_factor 0.25 -> 8 rotated dim pairs
    n_rot_pairs = int(HEAD_DIM * 0.25 / 2)
    rope_freqs = np.array([1.0] * n_rot_pairs + [1e30] * (HEAD_DIM // 2 - n_rot_pairs), dtype=np.float32)
    w.add_tensor('rope_freqs.weight', rope_freqs)

    for i in range(N_LAYER):
        w.add_tensor(f'blk.{i}.attn_norm.weight', norm1(N_EMBD))
        w.add_tensor(f'blk.{i}.attn_q.weight',      w2((N_HEAD * HEAD_DIM, N_EMBD)))
        w.add_tensor(f'blk.{i}.attn_k.weight',      w2((N_HEAD_KV * HEAD_DIM, N_EMBD)))
        w.add_tensor(f'blk.{i}.attn_v.weight',      w2((N_HEAD_KV * HEAD_DIM, N_EMBD)))
        w.add_tensor(f'blk.{i}.attn_output.weight', w2((N_EMBD, N_HEAD * HEAD_DIM)))
        w.add_tensor(f'blk.{i}.attn_q_norm.weight', norm1(HEAD_DIM))
        w.add_tensor(f'blk.{i}.attn_k_norm.weight', norm1(HEAD_DIM))
        w.add_tensor(f'blk.{i}.post_attention_norm.weight', norm1(N_EMBD))
        w.add_tensor(f'blk.{i}.ffn_norm.weight', norm1(N_EMBD))
        w.add_tensor(f'blk.{i}.ffn_gate.weight', w2((N_FF, N_EMBD)))
        w.add_tensor(f'blk.{i}.ffn_up.weight',   w2((N_FF, N_EMBD)))
        w.add_tensor(f'blk.{i}.ffn_down.weight', w2((N_EMBD, N_FF)))
        w.add_tensor(f'blk.{i}.post_ffw_norm.weight', norm1(N_EMBD))

    # real handoff-probe tensors (always F32)
    w.add_tensor('probe.norm.weight',  probe['norm.weight'].astype(np.float32))
    w.add_tensor('probe.norm.bias',    probe['norm.bias'].astype(np.float32))
    w.add_tensor('probe.proj.weight',  probe['proj.weight'].astype(np.float32))
    w.add_tensor('probe.proj.bias',    probe['proj.bias'].astype(np.float32))
    w.add_tensor('probe.attn_q.weight', probe['attn_query'].astype(np.float32))
    w.add_tensor('probe.head0.weight', probe['head.0.weight'].astype(np.float32))
    w.add_tensor('probe.head0.bias',   probe['head.0.bias'].astype(np.float32))
    w.add_tensor('probe.head1.weight', probe['head.2.weight'].astype(np.float32))
    w.add_tensor('probe.head1.bias',   probe['head.2.bias'].astype(np.float32))
    w.add_tensor('probe.head2.weight', probe['head.4.weight'].astype(np.float32))
    w.add_tensor('probe.head2.bias',   probe['head.4.bias'].astype(np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    print(f'wrote {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
