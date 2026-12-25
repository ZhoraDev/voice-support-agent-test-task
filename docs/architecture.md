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

LiveKit Agents carries the audio and streams between the models. The project adds what happens between hearing a question and answering it:

- **`workflow`** walks a small graph before every reply and collects articles and account data.
- **`retrieval`** rewrites the question as an article title, searches, and returns whole articles.
- **`tools`** is one registry for both the graph and the model.
- **`agent`** connects them to LiveKit in one place, the `llm_node` hook that runs before the model.
- **`session`** holds everything about audio: speech to text, turn-taking, speech synthesis, outages.

`workflow` and `retrieval` do not import LiveKit, so they are tested without audio, network or credits.

## Key decisions

**Three models in a chain, not one speech-to-speech model.** Speech-to-speech models answer sooner. The chain guarantees a search before every answer and lets each model be tested and replaced on its own. For an assistant that must not invent refund rules, that matters more.

**Always search.** If the model had to ask for a search, nearly every turn would need a second model call. The search itself takes about 25 ms.

**Rewrite, then search by meaning with a little weight on exact words.** "And for my plan?" means nothing alone, so a fast model first turns the question into an article title. Equal weights did worse than semantic search alone, so BM25 gets 0.15: a safeguard for exact terms, not a proven gain ([numbers](metrics.md#search)).

**Give the model whole articles.** Keeping headings and numbered steps improved answers more than any change to search. For 247 articles a NumPy array is faster than a vector database, so Qdrant is only an [option](../README.md#vector-database-optional).

**Code owns every action.** The model interprets what the caller wants. Code checks that they heard this exact draft and answered it, creates the ticket once, and speaks the result. If the model still announces something that did not happen, a small decision model notices and code corrects it aloud.

**Plan for failure.** If the main model is silent for 1.5 seconds, a backup answers. If nothing works, a recording apologizes. A broken workflow node is cut off, and the reply says what could not be checked.

## Latency

From the end of speech to the first sound: **1.08 s** median, 1.63 s at the 95th percentile (19 turns with a live caller, [details](metrics.md#latency)).

| Stage | Median | What it waits for |
|---|---|---|
| End of turn | 0.42 s | The final transcript |
| Workflow graph | 0.19 s | The query rewrite, 0.15 s |
| Model | 0.31 s | The first full sentence |
| Speech synthesis | 0.12 s | The first sound |

**The main bottleneck is the final transcript.** The turn usually ends a few hundredths of a second after it arrives, so a shorter configured pause changes nothing.

Already done: rewriting starts on partial transcripts and is waited for at most 250 ms, search runs locally, account data is fetched once per call, and ticket results are spoken without a second model call.

How to make it faster, in order of priority:
1. **Run the agent next to the models.** From a laptop, every model call crosses the internet.
2. **Fetch account data when the call starts**, and run independent graph nodes in parallel.
3. **Start speaking after the first clause** instead of the first sentence.

## Tool calling

This works today for tickets. A tool is a name, a JSON schema, an async function and a flag for side effects. The registry adds a time limit and turns failures into words the model can use. After 1.5 seconds of waiting, the agent says "One moment, please". To add "send email", write the function and register it. The CRM and billing API are stand-ins with two customers in memory; connecting a real one means replacing one function. Tools without side effects can also be graph nodes. The others go only to the model, because the graph may run for a reply that nobody hears.

## Conversation workflows

A workflow is a YAML graph. The default conversation is one too, so there is no second path to maintain:

```yaml
crm:
  type: tool
  tool: lookup_customer
  args: { customer_id: $customer_id }
  next: [{ when: customer, to: billing }, { to: respond }]
```

Unknown nodes, tools, arguments and conditions, as well as cycles, are reported before the first call. A visual builder would only need to write this file.

This graph covers **one turn**. A flow across several turns, such as "identify the caller, solve the problem, confirm", needs a second level that is not built: one LiveKit agent per phase, with its own tools and turn graph, and handoffs as the edges.

## Known limits

- Nobody is authenticated: the customer ID is a setting. In production it must come from a login or a verified phone number, never from what the caller says.
- A false claim is corrected right after it is spoken, not before: checking first would delay every reply by about 0.2 s.
