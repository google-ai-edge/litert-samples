# Ask About the Screen

Set `MODEL` as in the [quick start](../README.md#quick-start). On a Mac, this
answers questions about what is on the screen, and reads the answers aloud:

```bash
python3 -m models.openbmb.minicpm_o_5_5.examples.screen_assistant.screen_assistant "$MODEL" \
  --generate_audio \
  --auto_play_audio
```

macOS asks once to let the terminal record the screen. Then type a question.
`/snap` looks at the screen now, `/memories` lists what the assistant has seen,
and `/quit` exits.

## Watch for a while

With `--mode=continuous`, the assistant looks every `--interval_sec` seconds and
notes what has changed.

On other systems, or to repeat a test, it can read pictures from a directory:

```bash
python3 -m models.openbmb.minicpm_o_5_5.examples.screen_assistant.screen_assistant "$MODEL" \
  --mode=continuous \
  --capture_source=replay_dir \
  --replay_dir=/path/to/screenshots \
  --max_frames=5
```
