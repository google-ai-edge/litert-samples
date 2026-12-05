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
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart'
    show ModelType, PreferredBackend;
import 'package:flutter_edge_ai_agent/flutter_edge_ai_agent.dart'
    show TextSkillExecutor, parseSkillMd;
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_edge_demos/config/model_catalog.dart';
import 'package:litert_edge_demos/data/repositories/conversation/history_mirror.dart';
import 'package:litert_edge_demos/data/repositories/conversation_repository_edge_ai.dart';
import 'package:litert_edge_demos/data/services/llm/llm_service.dart';
import 'package:litert_edge_demos/domain/models/assistant_event.dart';
import 'package:litert_edge_demos/domain/models/chat_model_config.dart';
import 'package:litert_edge_demos/domain/models/conversation_history.dart';
import 'package:litert_edge_demos/utils/result.dart';
import 'package:litert_edge_demos/utils/wav.dart';

import '../../fakes/fake_inference_model.dart';
import '../../fakes/fake_tool_model.dart';

/// Lets queued microtasks and zero-length timers run.
Future<void> settle() => Future<void>.delayed(Duration.zero);

/// One `ask` stream, collected.
final class _Turn {
  _Turn(Stream<AssistantEvent> stream) {
    done = stream.listen(events.add).asFuture<void>();
  }

  final List<AssistantEvent> events = [];
  late final Future<void> done;
}

/// Gemma 4 E2B with its audio encoder (and no tools: the plain path).
const _audioGemma = ChatModelConfig(
  name: 'Gemma 4 E2B',
  modelType: ModelType.gemma4,
  llm: LlmConfig(
    maxTokens: 8192,
    backend: PreferredBackend.gpu,
    maxNumImages: 1,
    supportImage: true,
    supportAudio: true,
  ),
  tools: false,
);

/// The conversation's text mirror on the real repository over the fake
/// engine session: what each turn records, the transcript that arrives
/// later, and the rebuilds that replay it instead of the engine's own text
/// history.
void main() {
  _agentPath();

  late FakeInferenceModel model;
  late EdgeAiConversationRepository repo;
  late List<String> log;
  late DebugPrintCallback originalDebugPrint;

  // 1 s of a 16 kHz mono PCM16 recording.
  final wav = wavFromPcm16(
    Uint8List.fromList(List.generate(32000, (i) => i % 7)),
    sampleRate: 16000,
  );

  FakeInferenceSession session() => model.lastSession;

  Future<_Turn> answer(
    String prompt, {
    Uint8List? audioWav,
    String? historyText,
    int? turn,
    String reply = 'Ok.',
  }) async {
    final t = _Turn(
      repo.ask(
        prompt,
        audioWav: audioWav,
        historyText: historyText,
        turn: turn,
      ),
    );
    await settle();
    session()
      ..emit(reply)
      ..finish();
    await t.done;
    return t;
  }

  /// Asks, streams one chunk, stops, and lets native end the stream.
  Future<_Turn> stopped(
    String prompt, {
    Uint8List? audioWav,
    String? historyText,
    int? turn,
  }) async {
    final t = _Turn(
      repo.ask(
        prompt,
        audioWav: audioWav,
        historyText: historyText,
        turn: turn,
      ),
    );
    await settle();
    session().emit('Once upon');
    await settle();
    await repo.stop();
    await t.done;
    return t;
  }

  /// The repository over an engine on [backend], with the voice chat open.
  Future<void> build(PreferredBackend backend) async {
    model = FakeInferenceModel(activeBackend: backend);
    final llm = LlmService(loadModel: (_) async => model);
    expect(await llm.load(_audioGemma), isA<Ok<LlmInfo>>());
    repo = EdgeAiConversationRepository(
      llm: llm,
      stopTimeout: const Duration(seconds: 2),
    );
    expect(await repo.open(kVoiceChatProfile), isA<Ok<void>>());
  }

  /// flutter_edge_ai_litertlm rebuilds a stopped conversation from text on
  /// the NPU (on the GPU and the CPU it rewinds it in place).
  Future<void> onNpu() async {
    await repo.close();
    await build(PreferredBackend.npu);
  }

  setUp(() async {
    log = [];
    originalDebugPrint = debugPrint;
    debugPrint = (message, {wrapWidth}) => log.add(message ?? '');
    await build(PreferredBackend.gpu);
  });

  tearDown(() async {
    await repo.close();
    debugPrint = originalDebugPrint;
  });

  test('a text turn records the question it is given, not the prompt with '
      'its excerpts, and the reply as it streamed', () async {
    await answer(
      'Excerpts…\n\nQuestion: What is LiteRT?',
      historyText: 'What is LiteRT?',
      turn: 1,
      reply: 'A runtime.',
    );

    expect(repo.history, hasLength(1));
    final t = repo.history.single;
    expect(
      (t.user, t.assistant, t.turn, t.audio),
      ('What is LiteRT?', 'A runtime.', 1, false),
    );
  });

  test('without a history text the prompt is what the history keeps (the '
      'camera\'s turns)', () async {
    await answer('Describe the frame.');
    expect(repo.history.single.user, 'Describe the frame.');
    expect(repo.history.single.turn, isNull);
  });

  test('an audio turn records the placeholder; its transcript replaces it '
      'later by the turn\'s number', () async {
    await answer(
      PromptBuilderLike.spoken,
      audioWav: wav,
      historyText: kSpokenQuestionPlaceholder,
      turn: 3,
      reply: 'Paris.',
    );
    expect(repo.history.single.user, kSpokenQuestionPlaceholder);
    expect(repo.history.single.audio, isTrue);

    expect(repo.setHistoryText(3, 'What is the capital of France?'), isTrue);
    expect(repo.history.single.user, 'What is the capital of France?');
    expect(repo.history.single.assistant, 'Paris.');
    expect(repo.setHistoryText(4, 'never asked'), isFalse);
  });

  test('a turn refused before it reaches the model is not recorded', () async {
    final busy = _Turn(repo.ask('first'));
    await settle();
    final refused = await repo.ask('second', historyText: 'second').toList();
    expect(refused.single, isA<AssistantFailed>());
    session()
      ..emit('Ok.')
      ..finish();
    await busy.done;
    expect(repo.history.map((t) => t.user), ['first']);
  });

  test('open and reset start an empty history', () async {
    await answer('Hi', historyText: 'Hi');
    expect(repo.history, isNotEmpty);
    expect(await repo.reset(ifCurrent: kVoiceChatProfile), isA<Ok<void>>());
    expect(repo.history, isEmpty);
    await answer('Hello', historyText: 'Hello');
    expect(await repo.open(kCameraProfile), isA<Ok<void>>());
    expect(repo.history, isEmpty);
  });

  test('a stop with an audio turn in the live chat (the GPU rewinds it in '
      'place): the next turn runs on the same native conversation, which '
      'keeps both recordings, and nothing is replayed', () async {
    await answer(
      PromptBuilderLike.spoken,
      audioWav: wav,
      historyText: kSpokenQuestionPlaceholder,
      turn: 1,
      reply: 'Paris.',
    );
    repo.setHistoryText(1, 'What is the capital of France?');
    await stopped(
      PromptBuilderLike.spoken,
      audioWav: wav,
      historyText: kSpokenQuestionPlaceholder,
      turn: 2,
    );
    final stoppedSession = session();
    final queries = stoppedSession.queries.length;

    final next = await answer('And Germany?', historyText: 'And Germany?');

    expect(session(), same(stoppedSession), reason: 'no clearHistory');
    expect(stoppedSession.closed, isFalse);
    expect(stoppedSession.queries, hasLength(queries + 1));
    expect(stoppedSession.queries.last.text, 'And Germany?');
    expect(repo.liveChat!.fullHistory.where((m) => m.hasAudio), hasLength(2));
    expect(log.where((l) => l.contains('the text history')), isEmpty);
    expect(next.events.whereType<AssistantContextReset>(), isEmpty);
    expect((next.events.last as AssistantDone).metrics.contextReset, isFalse);
  });

  test(
    'a stop with an audio turn in the live chat on the NPU: litertlm_dart '
    'rebuilds the native conversation with both recordings, so the next '
    'turn runs on the same chat and session and the app replays nothing',
    () async {
      await onNpu();
      await answer(
        PromptBuilderLike.spoken,
        audioWav: wav,
        historyText: kSpokenQuestionPlaceholder,
        turn: 1,
        reply: 'Paris.',
      );
      repo.setHistoryText(1, 'What is the capital of France?');
      await stopped(
        PromptBuilderLike.spoken,
        audioWav: wav,
        historyText: kSpokenQuestionPlaceholder,
        turn: 2,
      );
      final chats = model.chatsCreated;
      final stoppedSession = session();
      final queries = stoppedSession.queries.length;

      final next = await answer('And Germany?', historyText: 'And Germany?');

      expect(model.chatsCreated, chats);
      expect(session(), same(stoppedSession), reason: 'no clearHistory');
      expect(stoppedSession.closed, isFalse);
      expect(stoppedSession.queries, hasLength(queries + 1));
      expect(repo.liveChat!.fullHistory.where((m) => m.hasAudio), hasLength(2));
      expect(log.where((l) => l.contains('the text history')), isEmpty);
      expect(next.events.whereType<AssistantContextReset>(), isEmpty);
    },
  );

  test('a stopped text turn leaves the recovery to litertlm_dart (a rewind, '
      'or a rebuild from the full messages): no clearHistory', () async {
    await answer('What is LiteRT?', historyText: 'What is LiteRT?');
    await stopped('Tell me more', historyText: 'Tell me more');
    final created = model.created.length;
    await answer('Thanks', historyText: 'Thanks');
    expect(model.created.length, created);
    expect(session().queries.last.text, 'Thanks');
    expect(
      log.where((l) => l.contains('the text history')),
      isEmpty,
      reason: 'no replay of the mirror',
    );
  });

  test(
    'a budget reset gives the fresh chat the newest turns that fit the '
    'replay share, oldest dropped, and the reset says how many it kept',
    () async {
      // Each reply ~250 tokens (1000 characters at the fake's 4 per token):
      // 3 of them do not fit the replay share of the 3840-token limit (960).
      for (var i = 1; i <= 5; i++) {
        await answer('Q$i', historyText: 'Q$i', reply: 'x' * 1000);
      }
      session().nativeInputTokens = 3700;

      final turn = await answer('Q6', historyText: 'Q6', reply: 'Six.');

      final reset = turn.events.whereType<AssistantContextReset>().single;
      expect(reset.reason, ContextResetReason.budget);
      expect(reset.keptTurns, 3);
      expect(reset.droppedTurns, 2, reason: 'Q1 and Q2 did not fit');
      final replay = session().queries.first.text;
      expect(replay, startsWith(HistoryMirror.replayHeader));
      expect(replay, isNot(contains('User: Q2')));
      expect(replay, contains('User: Q3'));
      expect(replay, contains('User: Q5'));
      expect(session().queries.last.text, 'Q6');
      expect(
        log.any((l) => l.contains('replayed the text history: 3 turns')),
        isTrue,
      );
      expect(log.any((l) => l.contains('2 older turns dropped')), isTrue);
      expect(repo.history, hasLength(6), reason: 'the mirror keeps every turn');
    },
  );

  test('a budget reset that replays a spoken question still waiting for its '
      'words says so: the reset counts the kept turns that are only the '
      'placeholder', () async {
    for (var i = 1; i <= 5; i++) {
      await answer(
        i == 4 ? PromptBuilderLike.spoken : 'Q$i',
        audioWav: i == 4 ? wav : null,
        historyText: i == 4 ? kSpokenQuestionPlaceholder : 'Q$i',
        turn: i,
        reply: 'x' * 1000,
      );
    }
    session().nativeInputTokens = 3700;

    final turn = await answer('Q6', historyText: 'Q6', reply: 'Six.');

    final reset = turn.events.whereType<AssistantContextReset>().single;
    expect(reset.reason, ContextResetReason.budget);
    expect(reset.keptTurns, 3);
    expect(reset.wordlessTurns, 1, reason: 'turn 4 had no transcript yet');
  });

  test(
    'a transcript that arrives after a reset replayed its placeholder '
    'reaches the model: the next turn rebuilds the chat with the words; one '
    'for a question the chat still holds as audio rebuilds nothing',
    () async {
      for (var i = 1; i <= 5; i++) {
        await answer(
          i == 4 ? PromptBuilderLike.spoken : 'Q$i',
          audioWav: i == 4 ? wav : null,
          historyText: i == 4 ? kSpokenQuestionPlaceholder : 'Q$i',
          turn: i,
          reply: 'x' * 1000,
        );
      }
      session().nativeInputTokens = 3700;
      await answer('Q6', historyText: 'Q6', reply: 'Six.');
      bool rebuilt(String l) =>
          l.contains('rebuilt the chat from the text history');
      expect(log.where(rebuilt), isEmpty);

      expect(repo.setHistoryText(4, 'Capital of Spain?'), isTrue);
      final replayedSession = session();
      await answer('Q7', historyText: 'Q7', reply: 'Seven.');

      expect(log.where(rebuilt), hasLength(1));
      expect(replayedSession.closed, isTrue, reason: 'cleared and rebuilt');
      final replay = session().queries.first.text;
      expect(replay, startsWith(HistoryMirror.replayHeader));
      expect(replay, contains('User: Capital of Spain?\n'));
      expect(replay, isNot(contains(kSpokenQuestionPlaceholder)));
      expect(session().queries.last.text, 'Q7');

      await answer(
        PromptBuilderLike.spoken,
        audioWav: wav,
        historyText: kSpokenQuestionPlaceholder,
        turn: 8,
      );
      expect(repo.setHistoryText(8, 'Is that all?'), isTrue);
      await answer('Bye', historyText: 'Bye');
      expect(log.where(rebuilt), hasLength(1), reason: 'held as audio');
    },
  );
}

/// The agent path (an agent chat over Gemma 4 with audio): an audio turn
/// is recorded the same way, a turn after a stopped audio turn rebuilds
/// the same chat from the text history, and the fresh chat after an
/// interrupted skill call gets every turn that fits back.
void _agentPath() {
  group('agent chat', () {
    late FakeToolModel model;
    late EdgeAiConversationRepository repo;
    late List<String> log;
    late DebugPrintCallback originalDebugPrint;
    final wav = wavFromPcm16(Uint8List(16000), sampleRate: 16000);

    /// The agent chat over an engine on [backend].
    Future<void> build(PreferredBackend backend) async {
      model = FakeToolModel(activeBackend: backend);
      final llm = LlmService(loadModel: (_) async => model);
      expect(
        await llm.load(
          const ChatModelConfig(
            name: 'Gemma 4 E2B',
            modelType: ModelType.gemma4,
            llm: LlmConfig(
              maxTokens: 8192,
              backend: PreferredBackend.gpu,
              maxNumImages: 1,
              supportImage: true,
              supportAudio: true,
            ),
            tools: true,
          ),
        ),
        isA<Ok<LlmInfo>>(),
      );
      repo = EdgeAiConversationRepository(
        llm: llm,
        stopTimeout: const Duration(seconds: 2),
        executors: [TextSkillExecutor()],
      );
      final skill = parseSkillMd(
        File('assets/seed_skills/current-time/SKILL.md').readAsStringSync(),
      );
      expect(
        await repo.open(kVoiceChatProfile, skills: [skill]),
        isA<Ok<void>>(),
      );
      expect(repo.hasSkills, isTrue);
    }

    setUp(() async {
      log = [];
      originalDebugPrint = debugPrint;
      debugPrint = (message, {wrapWidth}) => log.add(message ?? '');
      await build(PreferredBackend.gpu);
    });

    /// An audio turn answered, then a second one stopped at its first words;
    /// returns the stopped turn's reply as the history records it.
    Future<String> audioThenStopped() async {
      model.script.add(const TextTurn(['Paris.']));
      await repo
          .ask(
            PromptBuilderLike.spoken,
            audioWav: wav,
            historyText: kSpokenQuestionPlaceholder,
            turn: 1,
          )
          .drain<void>();
      repo.setHistoryText(1, 'Capital of France?');
      model.script.add(
        const TextTurn(['Once ', 'upon ', 'a ', 'time ', 'there ', 'was.']),
      );
      final cut = <AssistantEvent>[];
      var stopping = false;
      await repo
          .ask(
            PromptBuilderLike.spoken,
            audioWav: wav,
            historyText: kSpokenQuestionPlaceholder,
            turn: 2,
          )
          .map((e) {
            cut.add(e);
            if (e is AssistantTextDelta && !stopping) {
              stopping = true;
              unawaited(repo.stop());
            }
            return e;
          })
          .drain<void>();
      expect((cut.last as AssistantDone).metrics.stopped, isTrue);
      expect(
        repo.liveChat!.fullHistory.where((m) => m.hasAudio),
        hasLength(2),
        reason: 'the chat keeps both recordings',
      );
      final stoppedReply = repo.history[1].assistant;
      expect(stoppedReply, isNotEmpty);
      expect(stoppedReply, isNot('Once upon a time there was.'));
      return stoppedReply;
    }

    test('an audio turn, a stop mid-reply, the next turn on the GPU: the same '
        'session goes on (rewound in place), both recordings stay, nothing '
        'is replayed', () async {
      await audioThenStopped();
      final sessions = model.created.length;
      final queries = model.lastSession.queries.length;

      model.script.add(const TextTurn(['Berlin.']));
      final next = await repo
          .ask('And Germany?', historyText: 'And Germany?')
          .toList();

      expect(next.last, isA<AssistantDone>());
      expect(next.whereType<AssistantContextReset>(), isEmpty);
      expect(model.created.length, sessions, reason: 'no clearHistory');
      expect(model.lastSession.queries, hasLength(queries + 1));
      expect(model.lastSession.queries.last.text, 'And Germany?');
      expect(repo.liveChat!.fullHistory.where((m) => m.hasAudio), hasLength(2));
      expect(log.where((l) => l.contains('the text history')), isEmpty);
    });

    tearDown(() async {
      await repo.close();
      debugPrint = originalDebugPrint;
    });

    test('an audio turn records the placeholder and the reply; the '
        'transcript replaces it', () async {
      model.script.add(const TextTurn(['Paris.']));
      final events = await repo
          .ask(
            PromptBuilderLike.spoken,
            audioWav: wav,
            historyText: kSpokenQuestionPlaceholder,
            turn: 1,
          )
          .toList();
      expect(events.last, isA<AssistantDone>());
      expect(model.lastSession.queries.single.audioBytes, same(wav));
      expect(repo.history.single.user, kSpokenQuestionPlaceholder);
      expect(repo.history.single.assistant, 'Paris.');
      expect(repo.history.single.audio, isTrue);
      expect(repo.setHistoryText(1, 'Capital of France?'), isTrue);
      expect(repo.history.single.user, 'Capital of France?');
    });

    test('an audio turn, a stop mid-reply, the next turn on the NPU: the same '
        'agent chat and session go on (litertlm_dart rebuilt the native '
        'conversation with the recording), nothing is replayed, and the '
        'tools are still declared', () async {
      await repo.close();
      await build(PreferredBackend.npu);
      await audioThenStopped();
      final chats = model.chats.length;
      final sessions = model.created.length;
      final declared = [for (final t in model.lastSession.tools) t.name];
      expect(declared, hasLength(2));

      model.script.add(const TextTurn(['Berlin.']));
      final next = await repo
          .ask('And Germany?', historyText: 'And Germany?')
          .toList();

      expect(next.last, isA<AssistantDone>());
      expect(next.whereType<AssistantContextReset>(), isEmpty);
      expect(model.chats.length, chats);
      expect(model.created.length, sessions, reason: 'no new session');
      expect(model.lastSession.queries.last.text, 'And Germany?');
      expect(
        repo.liveChat!.fullHistory.where((m) => m.hasAudio),
        hasLength(2),
        reason: 'both recordings stay',
      );
      expect(
        log.where((l) => l.startsWith('[Conversation] rebuilt the chat')),
        isEmpty,
      );
      expect([for (final t in model.lastSession.tools) t.name], declared);
    });

    test('an interrupted skill call\'s fresh chat gets every turn that fits '
        'beside the next one back, not only a budget reset\'s share', () async {
      // Six replies of ~250 tokens: over a budget reset's share (960 of the
      // 3840-token limit), well within the room the fresh chat has.
      for (var i = 1; i <= 6; i++) {
        model.script.add(TextTurn(['x' * 1000]));
        final events = await repo.ask('Q$i', historyText: 'Q$i').toList();
        expect(events.whereType<AssistantContextReset>(), isEmpty);
        expect(events.last, isA<AssistantDone>());
      }
      // A skill call that fails mid-turn leaves input staged: the next turn
      // starts on a fresh chat.
      model.script.addAll([
        const ToolCallTurn('loadSkill', {'skillName': 'current-time'}),
        FailTurn(StateError('decode failed')),
      ]);
      final failed = await repo
          .ask('What time is it?', historyText: 'What time is it?')
          .toList();
      expect(failed.last, isA<AssistantFailed>());
      final chats = model.chats.length;
      model.script.add(const TextTurn(['Hello.']));

      final next = await repo.ask('Hi', historyText: 'Hi').toList();

      expect(model.chats.length, chats + 1, reason: 'a fresh chat');
      final reset = next.whereType<AssistantContextReset>().single;
      expect(reset.reason, ContextResetReason.interruptedSkill);
      expect(reset.keptTurns, 6);
      expect(reset.droppedTurns, 0, reason: 'every turn fit');
      final replay = model.lastSession.queries.first.text;
      for (var i = 1; i <= 6; i++) {
        expect(replay, contains('User: Q$i\n'), reason: 'Q$i kept');
      }
      expect(
        log.any((l) => l.contains('replayed the text history: 6 turns')),
        isTrue,
      );
      expect(log.any((l) => l.contains('older turns dropped')), isFalse);
      expect(
        model.engineSessions,
        hasLength(1),
        reason: 'the interrupted chat\'s session was closed',
      );
    });
  });
}

/// The spoken question's prompt as the responder builds it without excerpts.
abstract final class PromptBuilderLike {
  static const spoken = 'Answer the question asked in this audio.';
}
