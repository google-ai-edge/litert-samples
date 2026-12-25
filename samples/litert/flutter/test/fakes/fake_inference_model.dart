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

import 'package:flutter_edge_ai/engine.dart'
    show ChatRequest, ResolvedChatRequest, SessionRequest;
import 'package:flutter_edge_ai/flutter_edge_ai.dart' hide ModelSpec;

/// [InferenceModelSession] driven by the test. It mimics the `.litertlm` FFI
/// session: the prompt is buffered until [getResponseAsync] is listened to,
/// and [stopGeneration] cancels natively only while a reply is streaming —
/// the stream then closes cleanly, like native `CANCELLED`.
base class FakeInferenceSession extends InferenceModelSession {
  final List<Message> queries = [];
  StreamController<String>? _reply;
  bool _streaming = false;
  int responseRequests = 0;
  int stopCalls = 0;
  int nativeCancels = 0;
  bool closed = false;
  double? nativeTokensPerSecond;

  /// LiteRT-LM's prefill and decode counts for this conversation, as
  /// `getSessionMetrics` reports them (the test moves them).
  int nativeInputTokens = 0;
  int nativeOutputTokens = 0;

  /// False: a native cancel lets already-queued chunks through and the test
  /// ends the stream with [finish], like late native callbacks.
  bool closeOnCancel = true;

  /// When set, [addQueryChunk] waits for it, so a test can land a stop after
  /// the turn began but before native generation started.
  Completer<void>? queryGate;

  StreamController<String> get _activeReply =>
      _reply ?? (throw StateError('No reply is streaming'));

  /// Whether a reply stream is being listened to.
  bool get streaming => _streaming;

  void emit(String token) => _activeReply.add(token);

  /// Ends the reply normally.
  void finish() {
    final reply = _activeReply;
    _reply = null;
    _streaming = false;
    unawaited(reply.close());
  }

  /// Ends the reply with a native error.
  void failWith(Object error) {
    final reply = _activeReply;
    _reply = null;
    _streaming = false;
    reply.addError(error);
    unawaited(reply.close());
  }

  @override
  Future<void> addQueryChunk(Message message) async {
    if (closed) throw StateError('Session is closed');
    await queryGate?.future;
    queries.add(message);
  }

  @override
  Stream<String> getResponseAsync() {
    responseRequests++;
    _reply = StreamController<String>(
      onListen: () => _streaming = true,
      onCancel: () => _streaming = false,
    );
    return _activeReply.stream;
  }

  @override
  Future<void> stopGeneration() async {
    stopCalls++;
    final reply = _reply;
    if (!_streaming || reply == null) return; // nothing in flight: no-op
    nativeCancels++;
    if (!closeOnCancel) return;
    _reply = null;
    _streaming = false;
    // Not awaited: the consumer may call this from inside its await-for body,
    // where the done event cannot be delivered until the body returns.
    unawaited(reply.close());
  }

  @override
  Future<String> getResponse() => throw UnimplementedError();

  /// When set, [sizeInTokens] waits for it: a test lands a stop while the
  /// budget guard counts, before anything is sent.
  Completer<void>? sizeGate;

  @override
  Future<int> sizeInTokens(String text) async {
    await sizeGate?.future;
    return (text.length / 4).ceil();
  }

  @override
  SessionMetrics getSessionMetrics() => SessionMetrics(
    tokensPerSecond: nativeTokensPerSecond,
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

/// [InferenceModel] without an engine. Like the FFI model it has one session
/// slot: a new session closes the previous one. Chats get `ModelType.gemma4`.
base class FakeInferenceModel extends InferenceModel {
  /// [maxTokens]: the context window (a small-context NPU build has 1280).
  FakeInferenceModel({
    this.activeBackend = PreferredBackend.gpu,
    this.activeVisionBackend,
    this.activeAudioBackend,
    this.maxTokens = 4096,
  });

  @override
  final PreferredBackend? activeBackend;

  /// Where the engine put each encoder; null: none loaded.
  @override
  final PreferredBackend? activeVisionBackend;
  @override
  final PreferredBackend? activeAudioBackend;

  final List<FakeInferenceSession> created = [];
  final List<({double? temperature, int? topK, int? maxOutputTokens})>
  sessionSettings = [];
  int chatsCreated = 0;
  int closeCalls = 0;

  /// When set, opening a session waits for it, like a slow conversation
  /// create.
  Completer<void>? createGate;
  int _creating = 0;

  /// Most session opens ever in flight at once.
  int maxConcurrentCreates = 0;
  double? nativeTokensPerSecond;
  FakeInferenceSession get lastSession =>
      created.isEmpty ? throw StateError('No session yet') : created.last;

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

  @override
  Future<InferenceModelSession> openEngineSession(
    SessionRequest request,
  ) async {
    _creating++;
    if (_creating > maxConcurrentCreates) maxConcurrentCreates = _creating;
    try {
      await createGate?.future;
    } finally {
      _creating--;
    }
    final session = FakeInferenceSession()
      ..nativeTokensPerSecond = nativeTokensPerSecond;
    created.add(session);
    sessionSettings.add((
      temperature: request.temperature,
      topK: request.topK,
      maxOutputTokens: request.maxOutputTokens,
    ));
    return session;
  }

  /// Counts each `openChat`; like the FFI model, a chat with no type gets the
  /// installed one (Gemma 4).
  @override
  ResolvedChatRequest resolveChatRequest(ChatRequest request) {
    chatsCreated++;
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
  Future<void> closeModel() async => closeCalls++;
}
