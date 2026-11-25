"""The embedding model on Keras + TensorFlow: Qwen3 backbone, mean pooling, dense projection, L2 normalization."""
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from .config import CFG

M = CFG["model"]


class Embedder:
    def __init__(self) -> None:
        import keras_hub
        import tensorflow as tf
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)  # allocate as needed instead of taking the whole GPU
        self.tf = tf
        self.tok = Tokenizer.from_file(hf_hub_download(M["repo"], "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(M["max_length"])
        self.pad_id = self.tok.token_to_id("<|endoftext|>")
        self.backbone = keras_hub.models.Qwen3Backbone.from_preset(f"hf://{M['repo']}", dtype=M["dtype"])
        dense = load_file(hf_hub_download(M["repo"], "2_Dense/model.safetensors"))
        w, b = dense["linear.weight"], dense["linear.bias"]  # (out, in), (out,)
        self.w = tf.constant(w.T, tf.float32)
        self.b = tf.constant(b, tf.float32)
        self.dim = int(w.shape[0])

        @tf.function(jit_compile=True)  # XLA: one compilation per padded shape, all done in warmup()
        def forward(ids, mask):
            h = tf.cast(self.backbone({"token_ids": ids, "padding_mask": mask}), tf.float32)
            m = tf.cast(mask, tf.float32)[:, :, None]
            pooled = tf.reduce_sum(h * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)
            return tf.math.l2_normalize(pooled @ self.w + self.b, axis=1)

        self.forward = forward

    def _batch_rows(self, width: int) -> int:
        return max(1, int(M["batch_tokens"]) // width)

    def warmup(self) -> None:
        """Run every padded shape the service can see, largest first, so that all XLA compilations and the memory peak happen at startup."""
        top = -(-int(M["max_length"]) // 64) * 64
        for width in range(top, 0, -64):
            n = self._batch_rows(width)
            ids = self.tf.constant(np.full((n, width), self.pad_id, np.int32))
            self.forward(ids, self.tf.constant(np.ones((n, width), np.bool_))).numpy()

    def gpu_mib(self) -> dict:
        """GPU memory held by TensorFlow right now and at its peak, in MiB."""
        m = self.tf.config.experimental.get_memory_info("GPU:0")
        return {"current": round(m["current"] / 2**20), "peak": round(m["peak"] / 2**20)}

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalized embeddings, float16, shape (len(texts), dim), in input order."""
        enc = [e.ids for e in self.tok.encode_batch(texts)]
        order = sorted(range(len(texts)), key=lambda i: -len(enc[i]))  # similar lengths together: little padding
        out = np.zeros((len(texts), self.dim), np.float16)
        i = 0
        while i < len(order):
            width = -(-max(len(enc[order[i]]), 1) // 64) * 64  # padded length, a multiple of 64 to limit retracing
            n = self._batch_rows(width)
            idx = order[i:i + n]
            ids = np.full((n, width), self.pad_id, np.int32)  # always n rows, so a width has exactly one shape
            mask = np.zeros((n, width), np.bool_)
            mask[:, 0] = True  # filler rows keep one visible token, so no row is fully masked
            for r, j in enumerate(idx):
                ids[r, :len(enc[j])] = enc[j]
                mask[r, :len(enc[j])] = True
            out[idx] = self.forward(self.tf.constant(ids), self.tf.constant(mask)).numpy()[:len(idx)].astype(np.float16)
            i += n
        return out
