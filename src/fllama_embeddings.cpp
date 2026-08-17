#include "fllama_embeddings.h"

#include <string>
#include <vector>

#include "llama.cpp/common/common.h"
#include "llama.cpp/ggml/include/ggml.h"
#include "llama.cpp/include/llama.h"

// Standalone, synchronous single-text embedding. Mirrors fllama_tokenize's
// shape, but loads the FULL weights (not vocab_only) into a dedicated context
// configured for embeddings (CLS pooling — bge-m3), following llama.cpp's own
// examples/embedding/embedding.cpp: add every token to one sequence with
// logits=true, llama_decode, then read the pooled sequence embedding and
// L2-normalize (embd_norm=2) to match the server's bge-m3 vectors.
EMSCRIPTEN_KEEPALIVE FFI_PLUGIN_EXPORT extern "C" int
fllama_embed(struct fllama_embeddings_request request, float *out,
             int out_capacity) {
  // Silence the ~50 lines of model-config log spam per call.
  llama_log_set([](enum ggml_log_level, const char *, void *) {}, NULL);

  llama_backend_init();

  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = request.n_gpu_layers;
  mparams.use_mmap = true;
  llama_model *model =
      llama_model_load_from_file(request.model_path, mparams);
  if (model == nullptr) {
    return -1;
  }

  const int n_ctx = 1024; // memories are short; small ctx = minimal KV memory
  llama_context_params cparams = llama_context_default_params();
  cparams.embeddings = true;
  cparams.pooling_type = LLAMA_POOLING_TYPE_CLS; // bge-m3 (MEAN → wrong vectors)
  cparams.n_ctx = n_ctx;
  cparams.n_batch = n_ctx;
  // Non-causal pooling requires the whole sequence in ONE ubatch.
  cparams.n_ubatch = n_ctx;
  llama_context *ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr) {
    llama_model_free(model);
    return -1;
  }

  const llama_vocab *vocab = llama_model_get_vocab(model);
  std::vector<llama_token> tokens =
      common_tokenize(vocab, std::string(request.input), true, false);
  if (tokens.empty()) {
    llama_free(ctx);
    llama_model_free(model);
    return -1;
  }
  if ((int)tokens.size() > n_ctx) {
    tokens.resize(n_ctx); // truncate over-long input
  }

  llama_batch batch = llama_batch_init((int)tokens.size(), 0, 1);
  for (size_t i = 0; i < tokens.size(); i++) {
    common_batch_add(batch, tokens[i], (llama_pos)i, {0}, true);
  }

  int rc = 0;
  if (llama_decode(ctx, batch) < 0) {
    rc = -1;
  }

  int n_embd = 0;
  if (rc == 0) {
    n_embd = llama_model_n_embd(model);
    const float *emb = llama_get_embeddings_seq(ctx, 0);
    if (emb == nullptr || n_embd <= 0 || n_embd > out_capacity) {
      rc = -1;
    } else {
      common_embd_normalize(emb, out, n_embd, 2); // L2, matches the server
    }
  }

  llama_batch_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  return rc == 0 ? n_embd : -1;
}
