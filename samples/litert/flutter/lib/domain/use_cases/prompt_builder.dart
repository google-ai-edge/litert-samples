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

import '../../utils/citations.dart';
import '../models/knowledge.dart';

/// Builds a Demo 1 turn's prompt from the question and the excerpts that
/// cleared the gate, and reads the citations back out of the
/// reply. One place owns the `[n]` format both ways.
///
/// On an agent chat the turn hints name the chat's skills, taken from the
/// skills its system prompt lists (`skills`: their names), and nothing else:
/// no intent, no topic, no tool to call. A skill the app has never seen
/// (dropped into the skills folder at run time) is worded exactly like a
/// bundled one, and a skill is always reached through `loadSkill` and its
/// own instructions.
abstract final class PromptBuilder {
  /// ` (a, b, c)`: the skill names for a hint; empty without any.
  static String _named(List<String> skills) =>
      skills.isEmpty ? '' : ' (${skills.join(', ')})';

  /// On an agent chat, the instruction of a turn with excerpts, typed or
  /// spoken (after "The question is in this audio."): a question about this
  /// app, the machine it runs on or this moment goes to the matching one of
  /// [skills], anything else is answered from the excerpts without a tool
  /// call. A run-time skill outside those three is not invited on a turn
  /// with excerpts; on a turn without them it is, as before. The prompt says
  /// it because `AgentSession` has no per-turn tool restriction
  /// (flutter_edge_ai_agent 0.5.0; `InferenceChat` takes `allowedTools` per
  /// message, but the agent loop does not pass it).
  ///
  /// It names the skills, from the chat's own list, and no intent: named
  /// skills are followed better than a generic "use your skills". Its three
  /// scopes are the trade-off: a skill about the here and now stays
  /// reachable when its question clears the gate, any other skill waits for
  /// a turn without excerpts.
  /// Spoken device questions can clear the audio gate against the
  /// accelerator, backend and memory docs, so they reach this instruction
  /// with excerpts. Without any instruction a knowledge question can be
  /// pulled into a `runIntent` call: a detour with a failed step on screen.
  /// With any wording a turn can end with an empty reply, most often right
  /// after a `loadSkill`.
  ///
  /// The excerpts come first as general documentation and a skill only for
  /// a question about this app, the machine it runs on or this moment (no
  /// topic of a bundled skill is named): measured on
  /// Gemma 4 E2B (LiteRT-LM 0.20, GPU), the earlier "If the request matches
  /// one of your skills (…), load it and follow it instead of the excerpts"
  /// loaded a skill for "Which entitlements does an iPhone app need to load a
  /// big model?" on 16 of 20 seeds (greedy too), at times `current-time`;
  /// this wording, decoded greedily as the app does ([kSampler]), loads none
  /// for knowledge questions (five tried) and still loads
  /// `device-info` for "How much memory does this device have?" and
  /// `current-time` for "What time is it?".
  static String excerptSkills(List<String> skills) =>
      'These excerpts are general documentation. Answer from them with no '
      'tool call, unless the question is about this app, the machine it runs '
      'on, or this moment right now; then load the matching one of your '
      'skills${_named(skills)} and follow it instead. ';

  /// Appended to an image turn on an agent chat that is not a question the
  /// app recognizes: the picture alone takes no tool, a request one of
  /// [skills] serves still does.
  ///
  /// Without any hint the model tends to call `runIntent` (with an invented
  /// intent) for photo questions; a hint that says no tool is needed would
  /// silence every skill on a picture turn.
  static String directAnswerHint(List<String> skills) =>
      '\n\n(A picture is attached. Use one of your skills${_named(skills)} '
      'only when the request matches its description; otherwise answer about '
      'the picture directly with no tool call.)';

  /// [question] unchanged without [passages]; otherwise the excerpts
  /// numbered from 1, the instruction, then the question.
  ///
  /// [skills]: the names of the agent chat's skills (empty: a plain chat).
  /// With some, the excerpts are framed as general documentation and a skill
  /// is for a question about this app, the machine it runs on or this moment
  /// ([excerptSkills]).
  static String build(
    String question,
    List<Passage> passages, {
    List<String> skills = const [],
  }) {
    if (passages.isEmpty) return question;
    final agent = skills.isNotEmpty;
    final prompt = StringBuffer(
      agent
          ? 'Reference excerpts from the knowledge base (general '
                'documentation):\n\n'
          : 'Excerpts from the knowledge base:\n\n',
    );
    for (var i = 0; i < passages.length; i++) {
      prompt.write('[${i + 1}] ${passages[i].content}\n\n');
    }
    prompt
      ..write(
        '${agent ? excerptSkills(skills) : 'Answer the question. '}Use the '
        'excerpts only if they are relevant and cite each one you use as '
        '${_markers(passages.length)}.\n',
      )
      ..write(
        'If they do not contain the answer, say so briefly and answer '
        'without citations.\n\n',
      )
      ..write('Question: $question');
    return prompt.toString();
  }

  /// A spoken question's prompt (audio mode): the question is the recording
  /// that goes with it, so the prompt carries only the excerpts and the
  /// instruction, never empty (a rebuilt chat replays text, and this is the
  /// text an audio turn has).
  ///
  /// Without [passages]: [spokenQuestion] (on an agent chat
  /// [spokenQuestionWithSkills]). With them: the excerpts numbered from 1, then
  /// the instruction. On an agent chat ([skills]: the names of its skills) a
  /// spoken question cannot be routed before the reply (there are no words
  /// yet), so the excerpts leave the skills of [excerptSkills]'s three
  /// scopes reachable. [image]: a
  /// picture goes with the turn ([spokenImageHint] on an agent chat).
  static String buildSpoken(
    List<Passage> passages, {
    List<String> skills = const [],
    bool image = false,
  }) {
    final agent = skills.isNotEmpty;
    final hint = agent && image ? spokenImageHint : '';
    if (passages.isEmpty) {
      return '${agent ? spokenQuestionWithSkills(skills) : spokenQuestion}'
          '$hint';
    }
    final prompt = StringBuffer(
      agent
          ? 'Reference excerpts from the knowledge base (general '
                'documentation):\n\n'
          : 'Excerpts from the knowledge base:\n\n',
    );
    for (var i = 0; i < passages.length; i++) {
      prompt.write('[${i + 1}] ${passages[i].content}\n\n');
    }
    prompt
      ..write('The question is in this audio. ')
      ..write(agent ? excerptSkills(skills) : 'Answer it. ')
      ..write(
        'Use the excerpts only if they are relevant and cite each one you use '
        'as ${_markers(passages.length)}.\n',
      )
      ..write(
        'If they do not contain the answer, say so briefly and answer '
        'without citations.',
      )
      ..write(hint);
    return prompt.toString();
  }

  /// A spoken question's whole prompt when no excerpt cleared the gate.
  static const spokenQuestion = 'Answer the question asked in this audio.';

  /// [spokenQuestion] on an agent chat: the request may be a task as well as
  /// a question, one of [skills] is used only when the request matches its
  /// description, and everything else takes no tool.
  ///
  /// A generic "Use a skill only if …" lets the model call `runIntent` with
  /// invented intents (`storytelling`, `geographical_capital`) for a story,
  /// a generation each before the first word; saying when a skill applies
  /// and that everything else takes no tool keeps them out. This one says
  /// that against each skill's own description: naming the bundled skills
  /// and what each is for would keep a skill added at run time out.
  static String spokenQuestionWithSkills(List<String> skills) =>
      'Answer the question asked in this audio, or do what it asks. Use one '
      'of your skills${_named(skills)} only when the request matches its '
      'description; otherwise reply directly with no tool call.';

  /// Appended to a spoken question with a picture on an agent chat: like
  /// [directAnswerHint] it leaves the skills open, because the question has
  /// not been routed.
  static const spokenImageHint =
      '\n\n(A picture is attached. Unless the question needs a skill, answer '
      'about it directly with no tool call.)';

  /// The excerpt numbers [reply] cites: `[2]`, `[1, 3]` and ranges such as
  /// `[1-3]` count when every number in the group is in 1..[count] and the
  /// group is not inside backticks (a tensor shape such as `[1, 3, 640,
  /// 640]` is not a citation; see [findCitations]).
  static Set<int> citedNumbers(String reply, int count) => {
    for (final marker in findCitations(reply, count: count)) ...marker.numbers,
  };

  /// `[1]`, `[1] or [2]`, `[1], [2] or [3]`: never invites a number that is
  /// not in the prompt.
  static String _markers(int count) {
    final markers = [for (var i = 1; i <= count; i++) '[$i]'];
    if (markers.length == 1) return markers.single;
    return '${markers.sublist(0, markers.length - 1).join(', ')} or '
        '${markers.last}';
  }
}
