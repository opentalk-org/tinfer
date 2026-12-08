"""Names and sizes shared by the codec language model export, its reference dump and its voice import."""

from __future__ import annotations

LAYERS = 36
HIDDEN = 2560
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
CODEBOOKS = 8
# Codes of one codebook: 1024 audio codes, then the begin and end codes of the delay pattern.
CODEBOOK_SIZE = 1026
BEGIN_CODE = 1024
END_CODE = 1025
ROPE_THETA = 1_000_000.0
NORM_EPSILON = 1e-6
SAMPLE_RATE = 24_000

BODY = "body."
TEXT_EMBEDDING = "tied.embedding.text_embedding.weight"
AUDIO_EMBEDDING = "tied.embedding.modality_embeddings.0.embedding.weight"
CODEC = "tied.embedding.modality_embeddings.0.model."
# The codec's decode path; its encoder only runs when a voice is made.
CODEC_PARTS = ("acoustic_decoder.", "quantizer.", "fc2.")

SPECIAL_TOKENS = ("<|tts|>", "<|ref_text|>", "<|ref_audio|>", "<|text|>", "<|audio|>")
