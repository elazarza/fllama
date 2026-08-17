import 'dart:async';
import 'dart:ffi';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:fllama/io/fllama_bindings_generated.dart';
import 'package:fllama/fllama_io.dart';
import 'package:fllama/fllama_universal.dart';

// Caller-allocated output buffer size; >= any embedding dim (bge-m3 = 1024).
const int _kEmbdCapacity = 4096;

class _IsolateEmbedRequest {
  final int id;
  final FllamaEmbeddingsRequest request;
  _IsolateEmbedRequest(this.id, this.request);
}

class _IsolateEmbedResponse {
  final int id;
  final Float32List? result;
  _IsolateEmbedResponse(this.id, this.result);
}

int _nextEmbedRequestId = 0;
final Map<int, Completer<Float32List?>> _isolateEmbedRequests =
    <int, Completer<Float32List?>>{};

Future<SendPort> _helperEmbedIsolateSendPort = (() async {
  final completer = Completer<SendPort>();
  final receivePort = ReceivePort();
  await Isolate.spawn(_fllamaEmbedIsolate, receivePort.sendPort);
  receivePort.listen((dynamic data) {
    if (data is SendPort) {
      completer.complete(data);
    } else if (data is _IsolateEmbedResponse) {
      _isolateEmbedRequests.remove(data.id)?.complete(data.result);
    }
  });
  return completer.future;
}());

/// Embeds [request.input] with the embedding model at [request.modelPath],
/// returning a pooled, L2-normalized vector (e.g. 1024-d for bge-m3), or null on
/// failure. Runs on a background isolate (model load + decode are heavy).
Future<Float32List?> fllamaEmbed(FllamaEmbeddingsRequest request) async {
  final SendPort helperIsolateSendPort = await _helperEmbedIsolateSendPort;
  final requestId = _nextEmbedRequestId++;
  final completer = Completer<Float32List?>();
  _isolateEmbedRequests[requestId] = completer;
  helperIsolateSendPort.send(_IsolateEmbedRequest(requestId, request));
  return completer.future;
}

void _fllamaEmbedIsolate(SendPort mainIsolateSendPort) {
  final helperReceivePort = ReceivePort();
  mainIsolateSendPort.send(helperReceivePort.sendPort);

  helperReceivePort.listen((dynamic data) {
    if (data is _IsolateEmbedRequest) {
      final native = calloc<fllama_embeddings_request>();
      native.ref.input = data.request.input.toNativeUtf8().cast<Char>();
      native.ref.model_path =
          data.request.modelPath.toNativeUtf8().cast<Char>();
      native.ref.n_gpu_layers = data.request.numGpuLayers;
      final out = calloc<Float>(_kEmbdCapacity);
      Float32List? result;
      try {
        final n = fllamaBindings.fllama_embed(native.ref, out, _kEmbdCapacity);
        if (n > 0) {
          // Copy out of native memory into a Dart-owned list before freeing.
          result = Float32List.fromList(out.asTypedList(n));
        }
      } finally {
        calloc.free(native.ref.input);
        calloc.free(native.ref.model_path);
        calloc.free(native);
        calloc.free(out);
      }
      mainIsolateSendPort.send(_IsolateEmbedResponse(data.id, result));
    }
  });
}
