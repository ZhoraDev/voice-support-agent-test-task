# Architecture

## Overview

```mermaid
flowchart LR
    caller([Caller speaks]) --> stt[Speech to text] --> eot[End of turn]
    eot --> rewrite
    subgraph graph [Turn workflow, from YAML]
        direction LR
        rewrite[Rewrite] --> retrieve[Retrieve] --> crm[CRM] --> billing[Billing API]
    end
    billing --> llm[LLM] --> tts[Text to speech] --> answer([Agent speaks])
    llm -. calls .-> tools[Ticket tools]
    stt -. partial text .-> rewrite
```

LiveKit Agents handles the audio and streams data between the models. The code in this repository runs between the question and the answer:

- `workflow` runs a small graph before every reply and collects articles and account data.
- `retrieval` rewrites the question as an article title, searches, and returns whole articles.
- `tools` holds the tools that the graph and the model can call.
- `agent` connects all of this to LiveKit through the `llm_node` hook, which runs before the model.
- `session` sets up speech to text, turn-taking, speech synthesis and the reaction to outages.

`workflow` and `retrieval` do not import LiveKit, so their tests need no audio, network or credits.

## Key decisions

**Speech pipeline.** Speech to text, the language model and speech synthesis are separate models. One speech-to-speech model would answer sooner. With separate models, the agent always searches first, which matters because it must not make up refund rules, and each model can be tested and replaced on its own.

**Retrieval.** The agent searches before every reply. If the model had to ask for a search, nearly every turn would need a second model call. The search itself takes about 25 ms.

**Query rewriting.** "And for my plan?" means nothing alone, so a fast model first turns the question into an article title. The search compares meaning and adds a small BM25 score for exact words. Equal weights did worse than semantic search alone. At 0.15, BM25 is a safeguard for exact terms, not a proven gain ([numbers](metrics.md#search)).

**Context.** The model gets whole articles. Keeping their headings and numbered steps improved answers more than any change to search. For 247 articles, a NumPy array in memory is faster than a vector database, so Qdrant is [optional](../README.md#vector-database-optional).

**Actions.** The model decides what the caller wants. Code checks that the caller heard this exact draft and answered it, creates the ticket once, and announces the result. If the model still claims something that did not happen, a small decision model notices and the agent corrects itself aloud.

**Failures.** If the main model is silent for 1.5 seconds, a backup model answers. If neither works, the caller hears a recorded apology. A broken workflow step is cut off, and the agent says what it could not check.

## Latency

The median time from the end of speech to the first sound is **1.08 s**, and the 95th percentile is 1.63 s (19 turns with a live caller, [details](metrics.md#latency)).

| Stage | Median | What it waits for |
|---|---|---|
| End of turn | 0.42 s | The final transcript |
| Workflow graph | 0.19 s | The query rewrite, 0.15 s |
| Model | 0.31 s | The first full sentence |
| Speech synthesis | 0.12 s | The first sound |

The main bottleneck is the final transcript. The turn usually ends a few hundredths of a second after it arrives, so a shorter pause setting would not help.

Already done: rewriting starts on partial transcripts and gets at most 250 ms, search runs locally, account data is loaded once per call, and ticket results are spoken without a second model call.

How to make it faster, in order of priority:

1. Run the agent close to the models. On a laptop, every model call goes over the internet.
2. Load account data when the call starts, and run independent graph steps in parallel.
3. Start speaking after the first clause instead of the first sentence.

## Tool calling

Tickets already work this way. A tool has a name, a JSON schema, an async function and a flag for side effects. The registry limits how long a tool may run and turns errors into text the model can use. If a tool takes longer than 1.5 seconds, the agent says "One moment, please".

To add "send email", write the function and register it. The CRM and the billing API are stand-ins with two customers in memory; connecting a real one means replacing one function. Tools without side effects can also be graph steps. Tools with side effects are called only by the model, because the graph sometimes runs for a reply that is never spoken.

## Conversation workflows

Workflows are YAML graphs, including the default one. This is the CRM step of the support workflow:

```yaml
crm:
  type: tool
  tool: lookup_customer
  args: { customer_id: $customer_id }
  next: [{ when: customer, to: billing }, { to: respond }]
```

Cycles and unknown nodes, tools, arguments or conditions are reported before the first call. A visual builder would only need to write this file.

One graph covers one turn. A flow over several turns, such as "identify the caller, solve the problem, confirm", needs a level above it, which is not built: one LiveKit agent per phase, with its own tools and graph, and handoffs between them.

## Known limits

- There is no authentication. The customer ID is a setting. In production it must come from a login or a verified phone number, never from what the caller says.
- If the model makes a false claim, the caller hears it before the correction. Checking first would delay every reply by about 0.2 s.
