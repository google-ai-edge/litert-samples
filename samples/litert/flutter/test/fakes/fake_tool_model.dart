// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import 'dart:async';
import 'dart:convert';

import 'package:flutter_edge_ai/engine.dart'
    show ChatRequest, ResolvedChatRequest, SessionRequest;
import 'package:flutter_edge_ai/flutter_edge_ai.dart' hide ModelSpec;

/// One generation the fake session plays when it is asked for a response.
sealed class ScriptedTurn {
  const ScriptedTurn({this.gate});

  /// When set, the turn waits for it before its first token (a slow
  /// prefill: a stop can land while nothing streams yet).
  final Completer<void>? gate;
}

/// A Gemma 4 tool-call turn as LiteRT-LM delivers it: the `tool_calls`
/// JSON streamed as text (core swallows it: the SDK-passthrough branch of
/// `InferenceChat.generateChatResponseAsync`) and the same JSON as the
/// session's `lastRawResponse`.
final class ToolCallTurn extends ScriptedTurn {
  const ToolCallTurn(this.name, this.args, {super.gate, this.midGate});

  final String name;
  final Map<String, Object?> args;

  /// When set, the JSON stops halfway until it completes (a stop can land
  /// mid tool-call generation).
  final Completer<void>? midGate;

  String get rawJson => jsonEncode({
    'role': 'assistant',
    'tool_calls': [
      {
        'type': 'function',
        'function': {'name': name, 'arguments': args},
      },
    ],
  });
}

/// A Gemma 4 turn that starts with prose and then calls a tool, as
/// LiteRT-LM delivers it: the prose tokens, then the call's `tool_calls`
/// JSON as a chunk of its own (one token), and the same JSON as
/// `lastRawResponse`. Since flutter_edge_ai 2.4.0 core takes that chunk out
/// of the text (`isSdkToolCallChunk`): only the prose streams, and the call
/// it parses from `lastRawResponse` runs at the end of the stream (the
/// SDK-passthrough branch of `InferenceChat.generateChatResponseAsync`).
final class ProseThenToolCallTurn extends ToolCallTurn {
  const ProseThenToolCallTurn(this.prose, super.name, super.args, {super.gate});

  final List<String> prose;
}

/// A plain answer, streamed token by token.
final class TextTurn extends ScriptedTurn {
  const TextTurn(this.tokens, {super.gate});

  final List<String> tokens;
}

/// A native decode error mid-turn.
final class FailTurn extends ScriptedTurn {
  const FailTurn(this.error, {super.gate});

  final Object error;
}

/// A `{`-leading turn whose tool call the SDK could not parse: the JSON
/// streams as text and `lastRawResponse` holds no `tool_calls`, so core
/// surfaces the swallowed text as one TextResponse (the swallowed-tool-call
/// fallback of `InferenceChat.generateChatResponseAsync`).
final class UnparsedToolCallTurn extends ScriptedTurn {
  const UnparsedToolCallTurn(this.raw, {super.gate});

  final String raw;
}

abstract base class _SessionBase extends InferenceModelSession {}

/// The `.litertlm` FFI session for an agent chat: it buffers queries,
/// plays [script] one turn per `getResponseAsync`, and exposes
/// `lastRawResponse` like the real one. [stopGeneration] cancels natively
/// only while a reply streams and ends that stream cleanly; with
/// [closeOnCancel] false the test ends it with [finish].
base class FakeToolSession extends _SessionBase with RawSdkResponseSession {
  FakeToolSession(this._script, {this.tools = const []});

  final List<ScriptedTurn> _script;

  /// The tool declarations the session was created with (what the runtime
  /// declares to the model).
  final List<Tool> tools;
  final List<Message> queries = [];
  int responseRequests = 0;
  int stopCalls = 0;
  int nativeCancels = 0;
  bool closed = false;
  bool closeOnCancel = true;

  /// [stopGeneration] returns only after the cut reply's end has reached its
  /// listener (core, then the agent loop), as a native stop may: what the
  /// loop decides about the cut generation then depends on whether the stop
  /// flag was up before the native stop was asked for.
  bool stopReturnsAfterTheEnd = false;
  int nativeInputTokens = 0;
  int nativeOutputTokens = 0;

  StreamController<String>? _reply;
  bool _streaming = false;
  String? _lastRaw;

  @override
  String? get lastRawResponse => _lastRaw;

  bool get streaming => _streaming;

  /// User turns and tool responses, as the session received them.
  List<Message> get toolResponses => [
    for (final m in queries)
      if (m.type == MessageType.toolResponse) m,
  ];

  /// When set, [addQueryChunk] waits for it (a stop can land after the
  /// prompt is staged but before the first generation).
  Completer<void>? queryGate;

  @override
  Future<void> addQueryChunk(Message message) async {
    if (closed) throw StateError('Session is closed');
    await queryGate?.future;
    queries.add(message);
  }

  @override
  Stream<String> getResponseAsync() {
    responseRequests++;
    _lastRaw = null;
    final reply = StreamController<String>(
      onListen: () => _streaming = true,
      onCancel: () => _streaming = false,
    );
    _reply = reply;
    if (_script.isNotEmpty) unawaited(_play(reply, _script.removeAt(0)));
    return reply.stream;
  }

  Future<void> _play(StreamController<String> reply, ScriptedTurn turn) async {
    await Future<void>.delayed(Duration.zero); // listened by now
    await turn.gate?.future;
    if (!identical(_reply, reply)) return; // stopped meanwhile
    switch (turn) {
      case ProseThenToolCallTurn(:final prose, :final rawJson):
        for (final token in [...prose, rawJson]) {
          if (!identical(_reply, reply)) return;
          reply.add(token);
          await Future<void>.delayed(Duration.zero);
        }
        if (!identical(_reply, reply)) return;
        _lastRaw = rawJson;
      case ToolCallTurn(:final rawJson, :final midGate):
        final half = rawJson.length ~/ 2;
        reply.add(rawJson.substring(0, half));
        if (midGate != null) {
          await midGate.future;
          if (!identical(_reply, reply)) return;
        }
        reply.add(rawJson.substring(half));
        _lastRaw = rawJson;
      case FailTurn(:final error):
        _reply = null;
        _streaming = false;
        reply.addError(error);
        unawaited(reply.close());
        return;
      case UnparsedToolCallTurn(:final raw):
        reply.add(raw);
        _lastRaw = '{"role":"assistant","content":"garbled"}';
      case TextTurn(:final tokens):
        for (final token in tokens) {
          if (!identical(_reply, reply)) return;
          reply.add(token);
          await Future<void>.delayed(Duration.zero);
        }
        if (!identical(_reply, reply)) return;
        _lastRaw = jsonEncode({
          'role': 'assistant',
          'content': [
            {'type': 'text', 'text': tokens.join()},
          ],
        });
    }
    nativeOutputTokens += 8;
    finish();
  }

  /// Ends the current reply normally.
  void finish() {
    final reply = _reply;
    if (reply == null) return;
    _reply = null;
    _streaming = false;
    unawaited(reply.close());
  }

  @override
  Future<void> stopGeneration() async {
    stopCalls++;
    final reply = _reply;
    if (!_streaming || reply == null) return;
    nativeCancels++;
    if (!closeOnCancel) return;
    _reply = null;
    _streaming = false;
    if (!stopReturnsAfterTheEnd) {
      unawaited(reply.close());
      return;
    }
    await reply.close();
    for (var i = 0; i < 20; i++) {
      await Future<void>.delayed(Duration.zero);
    }
  }

  @override
  Future<String> getResponse() => throw UnimplementedError();

  /// Every text [sizeInTokens] counted, in order.
  final List<String> counted = [];

  @override
  Future<int> sizeInTokens(String text) async {
    counted.add(text);
    return (text.length / 4).ceil();
  }

  @override
  SessionMetrics getSessionMetrics() => SessionMetrics(
    inputTokens: nativeInputTokens,
    outputTokens: nativeOutputTokens,
    totalTokens: nativeInputTokens + nativeOutputTokens,
  );

  @override
  Future<void> closeSession() async {
    closed = true;
    _streaming = false;
    await _reply?.close();
    _reply = null;
  }
}

/// What one `openChat` call asked for.
final class const ChatArgs({
  required final List<Tool> tools,
  required final bool? supportsFunctionCalls,
  required final ModelType? modelType,
  required final bool? supportImage,
  required final String? systemInstruction,

  /// Null in fakes built before audio: the plain and agent chats always pass
  /// it.
  final bool? supportAudio,
  required final ToolChoice toolChoice,
  required final double? temperature,
  required final int? topK,
});

/// An [InferenceModel] without an engine whose sessions play [script] (one
/// list for the model: a rebuilt chat continues where the last one
/// stopped). One session slot, like the FFI model.
base class FakeToolModel extends InferenceModel {
  /// [maxTokens]: the context window (a small-context NPU build has 1280).
  /// [activeBackend]: where the engine runs (a stopped turn is rewound in
  /// place on the GPU and the CPU, rebuilt from text on the NPU).
  FakeToolModel({
    this.maxTokens = 4096,
    this.activeBackend = PreferredBackend.gpu,
  });

  final List<ScriptedTurn> script = [];
  final List<FakeToolSession> created = [];
  final List<ChatArgs> chats = [];
  FakeToolSession get lastSession =>
      created.isEmpty ? throw StateError('No session yet') : created.last;

  @override
  final PreferredBackend? activeBackend;

  @override
  final int maxTokens;

  @override
  ModelFileType get fileType => ModelFileType.litertlm;

  /// The legacy singleton lane is never used: the app opens its chats and
  /// sessions with `openChat` / `openSession`.
  @override
  InferenceModelSession? get session => null;

  @override
  Future<InferenceModelSession> createSession({
    double? temperature,
    int? randomSeed,
    int? topK,
    double? topP,
    String? loraPath,
    bool? enableVisionModality,
    bool? enableAudioModality,
    String? systemInstruction,
    bool enableThinking = false,
    List<Tool> tools = const [],
    int? maxOutputTokens,
  }) => throw UnsupportedError('createSession: use openSession');

  @override
  List<InferenceModelSession> get engineSessions =>
      created.where((s) => !s.closed).toList();

  /// Records what each `openChat` asked for; like the FFI model, a chat with
  /// no type gets the installed one (Gemma 4).
  @override
  ResolvedChatRequest resolveChatRequest(ChatRequest request) {
    chats.add(
      ChatArgs(
        tools: request.tools,
        supportsFunctionCalls: request.supportsFunctionCalls,
        modelType: request.modelType,
        supportImage: request.supportImage,
        supportAudio: request.supportAudio,
        systemInstruction: request.systemInstruction,
        toolChoice: request.toolChoice,
        temperature: request.temperature,
        topK: request.topK,
      ),
    );
    return super.resolveChatRequest(
      ChatRequest(
        temperature: request.temperature,
        randomSeed: request.randomSeed,
        topK: request.topK,
        topP: request.topP,
        tokenBuffer: request.tokenBuffer,
        loraPath: request.loraPath,
        supportImage: request.supportImage,
        supportAudio: request.supportAudio,
        tools: request.tools,
        supportsFunctionCalls: request.supportsFunctionCalls,
        enableThinking: request.enableThinking,
        modelType: request.modelType ?? ModelType.gemma4,
        toolChoice: request.toolChoice,
        maxFunctionBufferLength: request.maxFunctionBufferLength,
        systemInstruction: request.systemInstruction,
        maxOutputTokens: request.maxOutputTokens,
        visualTokenBudget: request.visualTokenBudget,
        thinkingTokenBudget: request.thinkingTokenBudget,
        repetitionPenalty: request.repetitionPenalty,
        responseFormat: request.responseFormat,
      ),
    );
  }

  @override
  Future<InferenceModelSession> openEngineSession(
    SessionRequest request,
  ) async {
    final session = FakeToolSession(script, tools: request.tools);
    created.add(session);
    return session;
  }

  @override
  Future<void> closeModel() async {}
}
