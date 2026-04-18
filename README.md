# Ollama Coder

A small local coding agent that treats the LLM as a planner, not an executor.

The loop is intentionally strict:

1. Ask Ollama for one JSON action.
2. Validate the action.
3. Execute only whitelisted tools inside the project sandbox.
4. Feed the result back to the model.
5. Keep looping until the model returns a valid final answer or the step limit is hit.
6. Retry invalid output instead of interpreting it.

## Quick Start

```bash
python -m ollama_coder
```

This opens an interactive terminal prompt:

```text
ollama-coder:edit> inspect this project and summarize it
```

You can still run one task directly:

```bash
python -m ollama_coder "inspect this project and summarize it"
```

By default the agent uses `qwen2.5-coder` through Ollama at
`http://localhost:11434/v1`.
The current working directory is passed to the model as the project root, so
phrases like "this repo" and "this project" refer to the active sandbox.
For repo overview questions, Ollama Coder automatically lists the project root
and reads common project metadata such as `README.md` before asking the model to
answer.
If Ollama returns an HTTP error or does not respond before `--timeout`, the CLI
prints the error instead of sitting silently.
If the model returns invalid JSON too many times, the CLI prints the last
validation error and retries with that feedback in context.

Useful options:

```bash
python -m ollama_coder "add a hello.txt file" --model qwen2.5:7b
python -m ollama_coder "run tests" --root /path/to/project
python -m ollama_coder "fix the bug" --max-steps 30
python -m ollama_coder "summarize the repo" --quiet
python -m ollama_coder --mode ask "what does this project do?"
python -m ollama_coder --mode plan "plan a test runner integration"
python -m ollama_coder --model qwen3.5 --timeout 10 "what does this repo do?"
python -m ollama_coder --show-thinking "fix the failing tests"
```

By default the CLI prints each tool call and result as the agent works, similar
to Claude Code or Qwen Code. Use `--quiet` when you only want the final message.
In interactive mode, type `/ask`, `/plan`, or `/edit` to switch modes. Type
`/thinking` to toggle the model decision trace, `/context` to see what the agent
remembers, `/compact` to compact it manually, `/clear` to clear that session
context, and `/exit` or `/quit` to leave.

`--show-thinking` and `/thinking` show the model's visible action proposals and
the control loop's accept/reject decisions. This is a decision trace, not hidden
chain-of-thought.

## Modes

- `ask`: read-only mode for questions. The agent can list, read, and search files.
- `plan`: read-only mode for implementation planning. The agent can inspect files and must return a concrete plan.
- `edit`: coding mode. The agent can read, search, create new files, patch existing files with FIM, and run guarded shell commands.

Mode restrictions are enforced during action validation, so the model cannot
write files or run commands in `ask` or `plan` mode.

## Questions And Plans

The model can ask a question when it needs a missing detail:

```json
{"type":"question","question":"Which test command should I use?"}
```

In interactive mode, Ollama Coder prompts for an answer and then continues the
same agent run with that answer in context.

Plan mode has a structured plan response:

```json
{"type":"plan","steps":["Inspect the CLI.","Add the tool.","Cover it with tests."],"files":["ollama_coder/__main__.py"],"edits":[{"file":"ollama_coder/__main__.py","intent":"Add a test runner flag","location_hint":"build_parser"}]}
```

The CLI renders this as readable plan output instead of treating it like a
generic final message.

## Context

Interactive sessions keep a compact rolling context of recent user requests and
agent results. That context is included in future prompts so follow-up requests
have enough continuity without dumping the full transcript into the model.
Older context is compacted automatically as the session grows, so users do not
need to remember to clean it up during longer sessions.

Commands:

- `/context`: print the current compact session context.
- `/compact`: manually compact older session context now.
- `/clear`: clear the compact session context.

## Tools

The model may request only these actions:

```json
{"type":"tool","tool":"read_file","input":{"path":"README.md"}}
{"type":"tool","tool":"fim_edit","input":{"path":"app.py","prefix":"def run():\n","middle":"    return 1\n","suffix":"\n"}}
{"type":"tool","tool":"write_file","input":{"path":"new_file.txt","content":"hello"}}
{"type":"tool","tool":"list_files","input":{"path":"."}}
{"type":"tool","tool":"search_files","input":{"query":"TODO"}}
{"type":"tool","tool":"run_command","input":{"cmd":"python -m unittest"}}
{"type":"final","message":"Task completed"}
```

Existing files must be changed with `fim_edit`, which requires exact `prefix`
and `suffix` boundaries and applies only the supplied `middle`. `write_file`
is create-only and rejects existing paths to avoid accidental full-file rewrites.

Invalid JSON, unknown tools, unsafe paths, and blocked shell commands are
rejected and sent back to the model as feedback. If the model exhausts its
retry budget for a step, the failure becomes an observation and the agent keeps
working until the max-step guard is reached.

## Safety Model

- File access is limited to the configured project root.
- Shell commands run from the project root with a short timeout.
- Common destructive commands are blocked.
- The agent keeps only the current task plus recent tool results in context.
