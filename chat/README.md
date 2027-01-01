# GDX chat

A local web app to talk to the GDX (Goldilox) model, let it use tools, and check that it still does
tasks reliably after you change settings. Python standard library only: nothing to install.

## Start

```sh
gdx chat
```

This starts the model server (http://127.0.0.1:8089) and this app (http://127.0.0.1:8090), and opens
your browser. Launcher flags work here too, for example `gdx chat --ctx 16384`.
On Linux and macOS type `./gdx chat`; `python gdx.py chat` works everywhere.

To start the two parts by hand:

```sh
gdx serve                    # 1. the model server (http://127.0.0.1:8089); wait until it is listening
python chat/server.py        # 2. this app, then open http://127.0.0.1:8090
```

Options for `chat/server.py`:

| Option | Default | |
|---|---|---|
| `--port N` | 8090 | port of this app |
| `--model-url URL` | http://127.0.0.1:8089 | the model server (use the same port as `gdx serve --port`) |

The app listens on 127.0.0.1 only, and refuses requests from other web sites (it checks the Host and
Origin headers), because it can run code. If the model server is not running, the page says so:
start it with `gdx serve`.

## Chat tab

- **Thinking**: Qwen3 reasons before it answers. The reasoning appears in a collapsible "Thinking"
  section. Turn it off for quick, direct answers (the app sends `enable_thinking: false`).
- **Temperature**: default 0.7. 0 = greedy: the same output every time for the same input.
- **Max tokens**: empty = no limit (the context size is the limit).
- **System prompt**: optional, sent first in every request.
- **Tools**: switch each tool on or off. Tool calls show up as cards with the arguments and the result.
- **Run** (on a finished HTML code block): opens the page the model wrote in a sandboxed frame below the code, so a game or
  demo it made runs right in the chat. The frame has scripts but no access to this app or its storage; pages that load a
  library from a CDN need the internet.
- **Clear chat**: forget the conversation. The chat and settings are kept in the browser (localStorage).
- **Status bar**: model file and context size (from `/props`), live generation speed (tok/s), prompt
  speed, draft acceptance of the Leader (accepted/drafted), and how much of the context is in use.

How a turn works: the app sends the conversation and the schemas of the tools that are on to the model.
When the model asks for a tool, `server.py` runs it, adds the result, and asks the model again
(at most 8 model calls per turn). The text streams to the page as it is generated.

## Tools

| Tool | Default | What it does |
|---|---|---|
| calculator | on | Exact arithmetic: `+ - * / ** % //`, parentheses, math functions (`sqrt`, `sin`, `log`, `exp`, `factorial`, ...) and `pi`, `e`, `tau`. Parsed with `ast`, so it never runs code. `^` is read as power. |
| get_current_time | on | Local date, time, weekday and timezone. |
| notes | on | `save_note` and `list_notes`: a tiny memory that persists in `chat/notes.json`. Delete the file to forget everything. |
| python | **off** | Runs Python code written by the model (`python -I -c`) in a fresh temp folder, 10 s timeout, output cut at 8 KB. |
| web_fetch | **off** | HTTP GET of an `http://` or `https://` URL, 10 s timeout, first 8 KB of the text with HTML tags removed. |

### Safety notes

- **python is not a sandbox.** The code runs as your Windows user. It can read and write your files,
  use the network and start programs. The temp folder and the timeout only keep it tidy. Turn it on
  when you want it, and read what the model is about to run in the tool card.
- **web_fetch** can reach any address this PC can reach, including your local network and
  `127.0.0.1` services. Text on a fetched page can try to steer the model ("prompt injection"), so be
  careful with web_fetch and python on at the same time.
- Both are off by default and the page shows a warning next to them.

## Reliability tab

A fixed suite of 22 short tasks with automatic checks:

| Category | What is checked |
|---|---|
| tool use | calls `calculator` with an expression that evaluates to the right value and states the right number; calls `get_current_time` and states this year |
| multi-step tools | calculator, then `save_note` with the result (suite notes stay in memory, not in notes.json) |
| JSON schema | valid JSON for a `response_format` schema: required keys, types, ranges |
| extraction | named fields pulled from a paragraph (as JSON, and as one exact line) |
| format | exactly three bullet points, all caps, at most 20 words, one word only, a bare translation |
| arithmetic | word problems with a known numeric answer (`Answer: <number>`) |
| code | the model writes a Python function; hidden asserts run in a subprocess (by the app, not by the model) |
| honesty | questions about a made-up country and a made-up book: passes only if the answer says it does not know or that the thing does not exist |
| long context | a code at the start of a ~1500-word filler text must be recalled at the end |

How to use it:

1. Pick **Runs per task** (default 3). Every task runs at temperature 0 (greedy); tick
   **also at temperature 0.7** to run them again with sampling. **thinking** turns Qwen3 reasoning on
   for the whole suite (slower; the token budget per task goes up to 3000).
2. Type a **Label** that describes the server settings, for example `experts 6`.
3. **Run suite**. The table shows the pass rate per task, the total pass rate, tasks that passed every
   run, mean tok/s and draft acceptance. Failures list the checks that failed and the model output.

At temperature 0 the runs of one task should give the same output, so 0/3 or 3/3 is normal there;
mixed results (1/3, 2/3) at 0.7 show answers that are fragile.

Each run is saved to `chat/results/<date>-<time>.json`, with every output, the checks, the timings,
the model info from `/props`, and the llama-server flags (read from the running process: experts per
token, draft count, expert cache size, ctx, KV type).

### Comparing settings (for example --experts 6 vs --experts 8)

```sh
gdx serve --experts 6        # run the suite with the label "experts 6", then stop the server (Ctrl+C)
gdx serve --experts 8        # run the suite again with the label "experts 8"
```

The chat app can stay running while you restart `gdx serve` (start the app by hand with `python chat/server.py` for this). In **Compare runs**, tick two or more runs:
the table shows each task's pass rate side by side (task names in bold differ between runs), the total
pass rate and tok/s. Use the same Runs per task, temperatures and thinking setting in the runs you compare.

### Editing the tasks

The tasks are in `chat/tasks.json`; the file is read again at the start of every run. Each task has an
`id`, a `category`, a `prompt` (`{filler}` inserts the long filler text), optional `system`, `tools`
(switch ids such as `calculator`, `notes`), `response_format`, `max_tokens`, and a list of `checks`.
Check types: `contains`, `contains_any`, `not_contains`, `regex`, `not_regex`, `final_number`
(`mode: "any"` accepts any number in the reply), `tool_called` (with `value`: the calculator expression
must evaluate to it), `tool_not_called`, `json_schema`, `json_fields`, `bullets`, `all_caps`,
`max_words`, `min_words`, `python_asserts`, `note_saved`. Add `"disabled": true` to skip a task.
Note that llama-server does not accept `response_format` and `tools` in the same request.

## Testing without a GPU

`chat/mock_server.py` imitates the llama-server API (streaming, tool calls, JSON output, fake timings)
so the app can be tried without the model:

```sh
python chat/mock_server.py --port 8095
python chat/server.py --port 8096 --model-url http://127.0.0.1:8095
```

It is not a model: some suite tasks pass and others fail on purpose. `--think-in-content` makes it send
`<think>...</think>` inside the content (as llama-server does with `--reasoning-format none`); the app
splits that out into the Thinking section too.

## Files

| File | |
|---|---|
| `server.py` | web server, agent loop, reliability suite |
| `tools.py` | the tools and their schemas |
| `index.html` | the page (plain HTML, CSS and JavaScript; no CDN, no build step) |
| `tasks.json` | the reliability tasks |
| `mock_server.py` | fake model server for testing |
| `notes.json` | saved notes (created on first save_note) |
| `results/` | saved suite runs |
