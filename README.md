# Voice support assistant

A voice assistant that answers customer questions from a document knowledge base: you speak, it finds the right help articles, and it answers out loud in about a second. It holds a multi-turn conversation, can be interrupted, and opens a support ticket after you confirm it.

Built on [LiveKit Agents](https://docs.livekit.io/agents/). The knowledge base is 247 real help center articles about Wix plans, billing, refunds, business email and domains, taken from the public [WixQA](https://huggingface.co/datasets/Wix/WixQA) dataset. This is an unofficial demo, not affiliated with Wix.

- [Architecture](docs/architecture.md): how it works, key decisions, latency, tool calling, workflows
- [Measurements](docs/metrics.md): latency, answer quality, model choices

## Run it

You need [Docker](https://docs.docker.com/get-started/get-docker/) and a free [LiveKit Cloud](https://cloud.livekit.io) project. LiveKit is the only account: speech, language and voice models all run through LiveKit Inference with the same key.

1. Copy `.env.example` to `.env.local` and fill in the URL, key and secret from your project's **Settings → API keys**.

2. Build and start everything. The first build takes a few minutes, because it downloads a 190 MB embedding model into the image.

   ```shell
   docker compose up --build
   ```

3. Open <http://127.0.0.1:8090>. Press **Start talking**, or pick one of the example questions, or type your own. A headset works best.

If port 8090 is taken, set `PORT` in your shell before step 2.

### Without Docker

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python 3.12 if it is missing, and fill in `.env.local` as above. Then run the agent and the web page in two terminals:

```shell
uv sync
uv run python -m voice_agent.main start   # wait for "registered worker"
uv run python -m voice_agent.web
```

To talk in the terminal instead of the browser, run `uv run python -m voice_agent.main console`.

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

By default the agent searches the documentation and answers. The `support` workflow also looks the caller up in a CRM and a billing API (both are stand-ins), so the same question gets a different answer. Add this to `.env.local` and start the agent again. With Docker, use `docker compose up`, because `restart` keeps the old settings:

```
WORKFLOW=support
CUSTOMER_ID=C-200
```

`C-200` bought a plan 40 days ago, and `C-100` bought one 5 days ago. Then ask "Can I still get a refund for my plan?". The workflow itself is [workflows/support.yaml](workflows/support.yaml).

### Vector database (optional)

Off by default: the article vectors stay in memory. For 247 articles that is the better choice. Comparing a question with all 584 vectors takes 0.2 ms in memory and about 5 ms in a database, the whole search about 30 ms and 40 ms, and there is no extra service that can fail.

The same search also runs on [Qdrant](https://qdrant.tech/), and one command switches it on:

```shell
docker compose -f compose.yaml -f compose.qdrant.yaml up --build
```

The first start uploads the vectors, and <http://127.0.0.1:6333/dashboard> shows them. Without Docker, run Qdrant yourself and set `QDRANT_URL`; Docker ignores that setting. A database starts to pay off with a knowledge base hundreds of times larger, with articles that change all the time, or with a separate knowledge base for every customer.

Why Qdrant: it runs as one container without an account, and its Python client has an in-memory mode, so the tests need no server. With PostgreSQL already in place, pgvector would be the simpler choice.

## Settings

Set these in `.env.local` and start the agent again. Only the three LiveKit values are required.

| Variable | | Default | Possible values |
|---|---|---|---|
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | **required** | | From your LiveKit project, **Settings → API keys** |
| `WORKFLOW` | optional | `default` | `default`: search and answer. `support`: also check the caller's plan in the CRM and billing. Or the name of your own file in `workflows/` |
| `CUSTOMER_ID` | optional | `C-100` | Used by `support` only. `C-100`: bought a plan 5 days ago. `C-200`: 40 days ago. Anything else is an unknown caller |
| `QDRANT_URL` | optional | empty | Address of a Qdrant database, such as `http://localhost:6333`, for runs without Docker. Empty keeps the vectors in memory |
| `STT_MODEL` | optional | `assemblyai/assemblyai-stt-3-7-realtime-agent` | Any [speech-to-text model](https://docs.livekit.io/agents/models/stt/) of LiveKit Inference, such as `deepgram/nova-3` |
| `LLM_MODEL` | optional | `google/gemma-4-31b-it` | Any [language model](https://docs.livekit.io/agents/models/llm/), such as `openai/gpt-6-luna` |
| `TTS_MODEL` | optional | `fishaudio/s3-pro` | Any [text-to-speech model](https://docs.livekit.io/agents/models/tts/), such as `cartesia/sonic-3.6`. It speaks with its own default voice |
| `PORT` | optional | `8090` | Any free port, for the web page. With Docker, set it in the shell |

## Tests and evaluation

The tests and evaluations run with uv, outside Docker.

| Command | What it checks | Cost |
|---|---|---|
| `uv run pytest` | Everything that does not need a model, including full conversations with a scripted one | Free, offline |
| `uv run python -m eval.retrieval` | Whether search finds the right article for real questions | Free, offline |
| `uv run pytest -m live` | Key conversations with the real models | A few cents |
| `uv run python -m eval.answers` | Answers to 183 questions, graded by a second model | About $0.40 |
| `WORKFLOW=support lk agent simulate audio --scenarios eval/calls.yaml src/voice_agent/main.py` | Spoken calls with interruptions; needs the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/) | 60 free turns a month, plus a few cents |
| `uv run python -m voice_agent.metrics.report` | Latency per stage for the calls you made. With Docker: `docker compose exec agent python -m voice_agent.metrics.report` | Free |

On every push to `main`, [CI](.github/workflows/ci.yml) runs the linter and the offline tests, builds the Docker image, and searches both in memory and in a real Qdrant. It needs no keys and spends no credits.

The free LiveKit plan includes $2.50 of model usage a month, enough for about 50 calls of eight turns. When it runs out, the agent says that it has a technical problem, and the log explains why.

## Project layout

```
src/voice_agent/
  main.py, session.py   entry point; models, turn-taking, outages
  agent.py              the agent: runs the workflow before every reply
  conversation.py       what the caller said, and what they heard
  claims.py             corrects the model when it announces something that did not happen
  retrieval/            articles, vectors, hybrid search, query rewriting
  workflow/             YAML workflow: validation, runner, nodes
  tools/                tool registry, tickets, CRM and billing stand-ins
  metrics/              per-turn latency and cost
  web.py                the local web page and its access tokens
kb/                     articles and the prebuilt search index
workflows/              default.yaml, support.yaml
eval/                   questions and evaluation scripts
Dockerfile, compose.yaml, compose.qdrant.yaml
```

`retrieval`, `workflow` and the tools themselves do not depend on LiveKit. To rebuild the knowledge base from the dataset, run `uv run python -m scripts.build_kb`.

## Limitations

- English only: the end-of-turn model and the articles are both English.
- The CRM, the billing API and the ticket system are stand-ins, and nothing is stored between calls.
- Background noise as loud as the caller's voice can drown them completely. The agent then says that it cannot hear them.
- The web page is for local use. It gives an access token to anyone who can open it, so it listens on 127.0.0.1 only.
- On a Mac with an Intel processor, use Docker: one dependency has no build for it.

The articles are under the MIT license, see [kb/LICENSE](kb/LICENSE).
