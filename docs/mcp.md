# MCP server (`gbench-mcp`)

`gbench-mcp` lets [Model Context Protocol](https://modelcontextprotocol.io) clients (Claude Code,
Claude Desktop, Cursor, Codex and others) look up gBench's benchmarks and read the runs already
in a results directory. It is read-only: it starts no run, writes no file, loads no eval plugin
and opens no network connection. Runs are started with the `gbench` CLI or
[`gbench-web`](web-ui.md).

[Back to the README](../README.md)

## Install and connect

```bash
pip install -e ".[mcp]"
```

The client starts the server itself, over stdio. Give it the directory your runs are written to
(`gbench --results-dir`) as an absolute path, since the client chooses the working directory.

Claude Code:

```bash
claude mcp add gbench -- gbench-mcp --results-dir /absolute/path/to/results
```

Clients configured with JSON (Claude Desktop, Cursor):

```json
{
  "mcpServers": {
    "gbench": {
      "command": "/absolute/path/to/venv/bin/gbench-mcp",
      "args": ["--results-dir", "/absolute/path/to/results"]
    }
  }
}
```

A desktop application does not see the virtual environment of your shell, so `command` is the
absolute path that `which gbench-mcp` prints. `python -m gbench.mcp_server` is the same command.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--results-dir` | `./results` | The results directory to read. |
| `--version` | | Print the version and exit. |

## Tools

| Tool | Arguments | Answer |
| :--- | :--- | :--- |
| `list_benchmarks` | `pillar`, `query`, `names`, `detail` | Without arguments, the suite names by pillar. With a filter or `detail`, each suite with its categories, `--evals` groups, `requires`, license tier and guide. |
| `list_runs` | `model`, `suite`, `limit` (1 to 100, default 20), `offset` | The runs, newest first: models, suites with a result, failed suites, records by status, gBench commit. |
| `get_run_summary` | `run_id`, `benchmark_type`, `name` | One run's records, failures included, and its `conditions`: the `scaffold_id` and `subject_id` of each pillar, model and format. |
| `compare_runs` | `run_ids` (2 to 10), `benchmark_type`, `name` | `comparable` and `divergences` as `gbench-web` decides them, and `rows`: one per configuration, with a cell for each result. |

`requires` lists what gBench's registries declare: `docker_image`, `docker_network_per_task`,
`gated_dataset_access`, `gemini_api_key`, `completions_logprobs` and `tool_calling`. It is not
every prerequisite: the guide it links has the rest.

## Example questions

- "Which eval suites can run the coding pillar?" calls `list_benchmarks` with `pillar: "coding"`.
  The answer includes matching suite names and, when details are requested, their prerequisites.
- "Show the latest three runs of model `org/model-a`" calls `list_runs` with `model: "org/model-a"`
  and `limit: 3`. The response contains `total` and a `runs` array with run IDs, suite names and
  record status counts.
- "What failed in run `05-02-100000`?" calls `get_run_summary` with that `run_id`. The response
  includes failed records, their reasons and withheld metric explanations.
- "Can I compare runs `05-01-100000` and `05-02-100000`?" calls `compare_runs` with both IDs. The
  response says whether they are comparable, lists any divergences and gives side by side result
  rows.

Use the IDs returned by `list_runs` for summaries and comparisons. The server omits the results
directory path and assigns an opaque ID to run names that match the `sk-` key pattern or start
with the reserved `mcp-id-` prefix. It masks
known secrets, credential assignments, bearer tokens and recognizable `sk-` keys in tool responses.
Other sensitive text may still appear in saved errors. Only share trusted results directories.

The server ignores malformed JSON and malformed record collections.
It reads metadata and summaries only inside the configured results directory.
It skips symlinked metadata and summary files.

## Records

Every pillar's records have the same shape:

| Field | Holds |
| :--- | :--- |
| `config` | What was measured: the suite and thinking mode, or the batch size and lengths, or the speculative decoding setting. Two results with the same `config` share a row in `compare_runs`. |
| `subject` | The model, its format and `subject_id`. |
| `status`, `failed`, `reason` | gBench's status. `failed` marks a harness problem, not a verdict on the model. |
| `metrics` | The headline metrics, the primary one first, under gBench's own field names, with `unit` and `higher_is_better`. |
| `provenance` | `scaffold_id`, `leaderboard_comparable` and its reason, `repeatability_valid`, `eval_limit` and `served_model_id`, when the record has them (Golden Set and serving records have no `scaffold_id`: read the run's `conditions`). |

A metric whose `value` is `null` was withheld and has a `withheld_reason`; it is never a score
of 0. See [Results](results.md) for the fields and [Scaffold versioning](scaffold-versioning.md)
for what makes two results comparable.
