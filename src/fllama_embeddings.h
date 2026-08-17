#ifndef FLLAMA_EMBEDDINGS_H
#define FLLAMA_EMBEDDINGS_H

#include <stdlib.h>
#include <stddef.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#if _WIN32
#define FFI_PLUGIN_EXPORT __declspec(dllexport)
#else
#define FFI_PLUGIN_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct fllama_embeddings_request {
  char *input;        // Required: text to embed.
  char *model_path;   // Required: the embedding .gguf (e.g. bge-m3).
  int n_gpu_layers;   // 0 = CPU (recommended on iPhone alongside the router).
};

// Embeds request.input and writes the pooled, L2-normalized sentence vector into
// [out] (caller-allocated, capacity [out_capacity] floats). Returns the number
// of floats written (the embedding dimension, e.g. 1024 for bge-m3), or -1 on
// error. Standalone + synchronous, mirroring fllama_tokenize: it loads the model
// in a DEDICATED embedding context (embeddings=true, CLS pooling — bge-m3) and
// frees it before returning, so the embedder never stays resident alongside the
// generation model.
EMSCRIPTEN_KEEPALIVE FFI_PLUGIN_EXPORT int
fllama_embed(struct fllama_embeddings_request request, float *out,
             int out_capacity);

#ifdef __cplusplus
}
#endif
#endif // FLLAMA_EMBEDDINGS_H
