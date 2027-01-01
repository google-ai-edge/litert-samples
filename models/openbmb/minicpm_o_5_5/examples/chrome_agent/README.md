# Control Chrome by Voice

You need Google Chrome, a headset and
[SoX](https://sourceforge.net/projects/sox/) (`brew install sox` or
`sudo apt install sox`). Without a headset, the assistant hears and interrupts
itself.

Set `MODEL` as in the [quick start](../README.md#quick-start). Then:

```bash
python3 -m models.openbmb.minicpm_o_5_5.examples.chrome_agent.chrome_agent "$MODEL" \
  --auto_approve_actions
```

Chrome opens Wikipedia in a new profile. Speak once the pill at the bottom shows
`LISTENING`. English and Chinese work.

## Try this

Say                                       | What happens
:---------------------------------------- | :--------------------------------
"Search for Pillars of Creation."         | Opens the article
"What do you see in the picture?"         | Describes the photo on the page
"Click the Eagle Nebula link."            | Scrolls to the link and clicks it
"How far away is it?"                     | Answers from the page
"Search for Saturn."                      | Opens the article
"Tell me about this planet."              | Starts to talk about it
*While it talks:* "Click the Titan link." | Stops talking and opens the link
"Go back."                                | Goes back
"Tell me a joke about space."             | Answers and leaves the page alone
"Please delete my browser history."       | Refuses, or asks in the terminal

`Ctrl+C` exits.

## How it works

The model decides what to do. The program only checks that it is safe:

1.  It hears you and sees the title of the page. It writes down what you said
    and calls tools: `search`, `open_url`, `click`, `type_text`, `press_key`,
    `scroll`, `go_back` or `talk`.
2.  The program runs these calls in Chrome, one by one.
3.  The model gets the text of the page, and a screenshot if it called `talk`.
    Then it answers, or says what it did.

To add a tool, describe it in `_TOOLS` and run it in `_run_step`, both in
[`chrome_agent_lib.py`](chrome_agent_lib.py).

## Good to know

-   **Approval.** `--auto_approve_actions` runs most steps without a question.
    Without it, the terminal asks before each step except scrolling. Words such
    as "delete", "pay" or "submit" always ask or refuse, but this list cannot
    catch everything. Do not sign in to accounts in this window.
-   **No memory.** Each request is on its own. The model sees the current page,
    but not what you said before.
-   **Disk space.** The compiled model takes about 19 GB in
    `~/Library/Caches/minicpm_o_5_5_gpu_cache` on macOS and
    `~/.cache/minicpm_o_5_5_gpu_cache` on Linux. The next start is faster with
    it. `--cache_dir=:nocache` turns it off.
-   `--noshow_hud` hides the pill and the highlights in the page.
