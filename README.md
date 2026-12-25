# Voice support assistant

A voice assistant that answers customer questions from a document knowledge base: you speak, it finds the right help articles, and it answers out loud in about a second. It holds a multi-turn conversation, can be interrupted, and opens a support ticket after you confirm it.

Built on [LiveKit Agents](https://docs.livekit.io/agents/). The knowledge base is 247 real help center articles about Wix plans, billing, refunds, business email and domains, taken from the public [WixQA](https://huggingface.co/datasets/Wix/WixQA) dataset. This is an unofficial demo, not affiliated with Wix.

- [Architecture](docs/architecture.md): how it works, key decisions, latency, tool calling, workflows
- [Measurements](docs/metrics.md): latency, answer quality, model choices

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a free [LiveKit Cloud](https://cloud.livekit.io) project. LiveKit is the only account: speech, language and voice models all run through LiveKit Inference with the same key.

1. Install the dependencies. uv also installs Python 3.12 if it is missing.

   ```shell
   uv sync
   ```

2. Copy `.env.example` to `.env.local` and fill in the URL, key and secret from your project's **Settings → API keys**.

3. Start the agent and wait for `registered worker`. The first start downloads a 190 MB embedding model.

   ```shell
   uv run python -m voice_agent.main start
   ```

4. In a second terminal, start the web page and open <http://127.0.0.1:8090>.

   ```shell
   uv run python -m voice_agent.web
   ```

Press **Talk** and speak, or type a question. A headset works best.

To talk in the terminal instead, run `uv run python -m voice_agent.main console`; no web page is needed.

## Things to try

| Say | What it shows |
|---|---|
| "Can I get a refund for a domain I bought yesterday?" | An answer grounded in one article |
| "And what about my Premium plan?" | A follow-up that only makes sense in context, with the opposite answer |
| "How do I add a CNAME record to my domain?" | Technical terms, and a long procedure cut down for speech |
| Start talking while it answers | Interruption |
| "Who won the football match yesterday?" | An honest "I don't have that information" |
| "Open a support ticket, I want a refund for my plan." Then "Yes, submit it." | Tool calling with a confirmation |

### The support workflow

By default the agent searches the documentation and answers. The `support` workflow also looks the caller up in a CRM and a billing API (both are stand-ins), so the same question gets a different answer:

```shell
WORKFLOW=support CUSTOMER_ID=C-100 uv run python -m voice_agent.main start   # bought 5 days ago
WORKFLOW=support CUSTOMER_ID=C-200 uv run python -m voice_agent.main start   # bought 40 days ago
```

In PowerShell, set the variables first: `$env:WORKFLOW = "support"; $env:CUSTOMER_ID = "C-200"`. Then ask "Can I still get a refund for my plan?". The workflow itself is [workflows/support.yaml](workflows/support.yaml).

## Settings

Set these in the environment or in `.env.local`.

| Variable | Default | Meaning |
|---|---|---|
| `WORKFLOW` | `default` | A file name from `workflows/` |
| `CUSTOMER_ID` | `C-100` | The caller, for the support workflow |
| `STT_MODEL`, `LLM_MODEL`, `TTS_MODEL` | see [config.py](src/voice_agent/config.py) | Any LiveKit Inference model |
| `PORT` | `8090` | Port of the web page |

## Tests and evaluation

| Command | What it checks | Cost |
|---|---|---|
| `uv run pytest` | Everything that does not need a model, including full conversations with a scripted one | Free, offline |
| `uv run python -m eval.retrieval` | Whether search finds the right article for real questions | Free, offline |
| `uv run pytest -m live` | Key conversations with the real models | A few cents |
| `uv run python -m eval.answers` | Answers to 183 questions, graded by a second model | About $0.40 |
| `WORKFLOW=support lk agent simulate audio --scenarios eval/calls.yaml src/voice_agent/main.py` | Spoken calls with interruptions; needs the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/) | 60 free turns a month, plus a few cents |
| `uv run python -m voice_agent.metrics.report` | Latency per stage for the calls you made, from `runs/` | Free |

The free LiveKit plan includes $2.50 of model usage a month, enough for about 50 calls of eight turns. When it runs out, the agent says that it has a technical problem, and the log explains why.

## Project layout

```
src/voice_agent/
  main.py, session.py   entry point; models, turn-taking, outages
  agent.py              the agent: runs the workflow before every reply
  conversation.py       what the caller said, and what they heard
  retrieval/            articles, index, hybrid search, query rewriting
  workflow/             YAML workflow: validation, runner, nodes
  tools/                tool registry, tickets, CRM and billing stand-ins
  metrics/              per-turn latency and cost
  web.py                the local web page and its access tokens
kb/                     articles and the prebuilt search index
workflows/              default.yaml, support.yaml
eval/                   questions and evaluation scripts
```

`retrieval`, `workflow` and the tools themselves do not depend on LiveKit. To rebuild the knowledge base from the dataset, run `uv run python -m scripts.build_kb`.

## Limitations

- English only: the end-of-turn model and the articles are both English.
- The CRM, the billing API and the ticket system are stand-ins, and nothing is stored between calls.
- Background noise as loud as the caller's voice can drown them completely. The agent then says that it cannot hear them.
- The web page is for local use. It gives an access token to anyone who can open it, so it listens on 127.0.0.1 only.
- The dependencies have no build for Macs with an Intel processor.

The articles are under the MIT license, see [kb/LICENSE](kb/LICENSE).
