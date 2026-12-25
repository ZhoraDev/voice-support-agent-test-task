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

LiveKit Agents carries the audio, streams between the models and handles interruptions. The project adds what happens between hearing a question and answering it:

- **`workflow`** walks a small graph before every reply and collects context: articles, and in the support workflow the caller's account.
- **`retrieval`** rewrites the question as an article title, searches, and returns whole articles.
- **`tools`** is one registry for both the graph and the model.
- **`agent`** connects them to LiveKit in one place, the `llm_node` hook that runs before the model.

`workflow` and `retrieval` do not import LiveKit, so they are tested without audio, network or credits.

## Key decisions

**Three models in a chain, not one speech-to-speech model.** Speech-to-speech models answer sooner and judge better whose turn it is. The chain guarantees a search before every answer, shows the exact text at each step, and lets every model be tested and replaced on its own. For an assistant that must not invent refund rules, that matters more.

**Always search.** If the model had to ask for a search, nearly every turn would need a second model call. The search itself takes 40 ms.

**Rewrite, then search by meaning with a little weight on exact words.** Customers do not use the documentation's words, and "and for my plan?" means nothing alone, so a fast model first turns the question into an article title. Equal weights for semantic and BM25 search did worse than semantic search alone. A 0.15 weight does no harm and covers exact terms, but it is not a proven gain ([numbers](metrics.md#search)).

**Give the model whole articles.** Keeping headings and numbered steps improved answers more than any change to search. For 247 articles a NumPy array is enough, so there is no vector database to run.

**Keep context out of the chat history.** It goes into a copy, right before the question. History stays short, and the reply that LiveKit prepares before the turn is confirmed stays valid.

**Code owns every action.** The model interprets what the caller wants. Code checks that they heard this exact draft and answered it, creates the ticket once, and speaks the result, because in testing the model announced a ticket that code had refused.

**Plan for failure.** If the main model is silent for 1.5 seconds, a backup answers. If nothing works, a recording apologizes. A broken workflow node is cut off, and the reply says what could not be checked.

## Latency

From the end of speech to the first sound: **0.95 s** median, 1.20 s at the 95th percentile (15 spoken turns, [details](metrics.md#latency)).

| Stage | Median | What it waits for |
|---|---|---|
| End of turn | 0.39 s | The final transcript |
| Workflow graph | 0.19 s | The query rewrite, 0.15 s |
| Model | 0.26 s | The first full sentence |
| Speech synthesis | 0.13 s | The first sound |

**The main bottleneck is the final transcript.** The turn ends a few hundredths of a second after it arrives, so shortening the configured pause changes nothing.

Already done: rewriting starts on partial transcripts and is waited for at most 250 ms, search runs locally, the CRM and billing are called once per call, and ticket results are spoken without a second model call.

Next, in this order:
1. **Run the agent next to the models.** From a laptop, every model call crosses the internet. LiveKit Cloud would remove most of that.
2. **Fetch account data when the call starts**, and run independent graph nodes in parallel.
3. **Start speaking after the first clause.** Asking the model for a shorter first sentence instead made it say a flat "no, you cannot" where the articles offer a review.
4. **Handle noise.** It doubles the wait for a transcript, and voice isolation helps there but slows down quiet calls, so it should switch on only when needed.

## Tool calling

This works today for tickets. A tool is a name, a JSON schema, an async function and a flag for side effects. The registry adds a time limit and turns failures into words the model can use. After 1.5 seconds of waiting, the agent says "One moment, please".

To add "send email", write the function and register it. Tools without side effects can also be graph nodes. Tools with side effects go only to the model, because the graph may run for a reply that nobody hears.

## Conversation workflows

A workflow is a YAML graph. The default conversation is one too, so there is no second path to maintain:

```yaml
crm:
  type: tool
  tool: lookup_customer
  args: { customer_id: $customer_id }
  next:
    - { when: customer, to: billing }
    - { to: respond }
```

Unknown nodes, tools, arguments and conditions, as well as cycles, are reported before the first call. A visual builder would only need to write this file.

This graph covers **one turn**. A flow across several turns, such as "identify the caller, solve the problem, confirm", needs a second level: one LiveKit agent per phase, with its own instructions, tools and turn graph, and handoffs as the edges. That level is not built.

## Known limits

- The model could still claim an action in its own words without calling the tool. The instructions forbid it, but no code checks.
- In livekit-agents 1.9.7, interrupting the agent before the browser has subscribed to its audio silences it for the rest of the call. Typed messages wait for the subscription to avoid this.
