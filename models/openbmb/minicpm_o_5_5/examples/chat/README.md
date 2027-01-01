# Chat in the Terminal

Set `MODEL` as in the [quick start](../README.md#quick-start). Then:

```bash
python3 -m models.openbmb.minicpm_o_5_5.examples.chat.chat "$MODEL" \
  --generate_audio
```

Type               | To
:----------------- | :----------------------------------------
`/image photo.jpg` | Ask about a picture with the next message
`/audio voice.wav` | Send a recording with the next message
`/voice on`, `off` | Get answers as WAV files too, or not
`/remember ...`    | Save a note that later answers can use
`/memories`        | List the notes
`/reset`           | Start a new conversation, keep the notes
`/quit`            | Exit

`--memory_path=notes.jsonl` keeps the notes for the next time.

## Other modes

-   `--mode=turn --prompt="What is this?" --image=photo.jpg` asks one question.
-   `--mode=showcase` runs examples of notes, tools, pictures and speech.

## Tools

The model can look up a note, read the opening hours of a sample store, get the
time and calculate. These tools only read. They are in `omni_client/tools.py`.
