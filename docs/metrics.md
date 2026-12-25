# Measurements

Measured on 25 December 2026 with the code in this repository and the free LiveKit Cloud plan, from a laptop in Europe. Samples are small, so each number comes with its count.

## Targets

A slow answer breaks the conversation, and a fast wrong one breaks trust, so those two come first. The rest explains them.

| Priority | Metric | Target | Result |
|---|---|---|---|
| 1 | End of speech to first sound | median ≤ 1.0 s, 95th percentile ≤ 1.6 s | **narrowly missed: 1.08 s and 1.63 s** (19 turns) |
| 1 | Useful answers to real customer questions | ≥ 80% | **88%** on average over three runs (95 questions) |
| 1 | Factually wrong answers | ≤ 5% | **1 of 95**, by reading every rejected answer of one run |
| 1 | No false answer when the documentation has none | 100% | **not met**: 26–27 of 30 close to the topic, 8 of 8 off topic |
| 2 | Right article among the three given to the model | no drop below 85% | **85%** (95 questions), follow-ups 10 of 10 |
| 2 | Interruption noticed | ≤ 0.3 s | **0.27 s**, median of 5 |
| 3 | Cost | only measured | about $0.05 for a call of 7–8 turns, $0.09 for 12 turns |

The response time target is below what hosted platforms reach today. A public [benchmark of five of them](https://openbenchmarks.com/voice-agent-latency/voice-agent-end-to-end-latency) measured medians of 1.30–1.74 s and 95th percentiles of 1.77–2.26 s. Those were phone calls, so the figures include the phone network. The ones here do not, so only matching them would not be enough.

## Latency

Two calls with a live caller, with pauses, corrections and interruptions, and two with a synthesized voice. Times are taken on the agent's side, so the caller's own network is not included.

| Seconds, median / 95th percentile | Live caller (19 turns) | Synthesized voice (15 turns) |
|---|---|---|
| **End of speech to first sound** | **1.08 / 1.63** | **0.95 / 1.20** |
| End of turn, almost all of it waiting for the final transcript | 0.42 / 1.02 | 0.39 / 0.51 |
| Workflow graph, mostly the query rewrite | 0.19 / 0.30 | 0.19 / 0.30 |
| Model, first word | 0.22 / 0.36 | 0.18 / 0.26 |
| Model, rest of the first sentence | 0.07 / 0.30 | 0.08 / 0.12 |
| Speech synthesis, first sound | 0.12 / 0.14 | 0.13 / 0.15 |

The slowest live turns waited for the end of the turn: a late final transcript, or a pause that sounded unfinished.

To measure your own calls, talk to the agent and run `uv run python -m voice_agent.metrics.report`.

## Answer quality

`eval.answers` asks the real agent and has GPT-6 Luna grade the answer. The judge sees the same articles as the agent. An answer counts as useful if it is right and on topic, or asks a sensible clarifying question.

| Questions | n | Useful, run by run | 95% interval for one run |
|---|---|---|---|
| Human | 95 | 88%, 86%, 88% | 80–93% |
| Synthetic | 50 | 98% | 90–100% |
| No answer in the documentation | 30 | 90%, 87%, 87% honest | 74–97% |
| Off topic | 8 | 100% honest | 68–100% |

- **Human** questions were written by people. The instructions were tuned on them, so expect a little less on new ones.
- **Synthetic** questions come from the same dataset and were never used for tuning, but they are easier.
- **No answer** questions are close to the topic, and the documentation does not cover them. The answers that failed apply a similar article to a different problem.

I read every rejected answer of the first run. Of the 8 to human questions, one was factually wrong (it called the slower way to connect a domain the fastest). The others were incomplete or about a neighboring task.

Before grading, the judge was given 16 answers of known quality and got all of them right: 6 correct and 10 wrong. It has not been compared with a human grader. All questions were typed. The two live calls are not part of this score, but every answer in them was right, and so was the ticket.

## Simulated calls

A simulated caller speaks to the agent and interrupts it (`eval/calls.yaml`, LiveKit audio simulations).

| Conditions | Calls | Result |
|---|---|---|
| Quiet | 4 | All behaved correctly. The judge failed one because it misread the order of events; the transcript is right |
| Loud noise and a poor microphone | 10 | 7 were understood. In 3 the agent heard nothing; in the one I measured, the noise was twice as loud as in the others |

In noise, the caller waited about 2.4 s for an answer, because the transcript takes longer to finish. AssemblyAI's voice isolation cut that wait from 0.60 s to 0.36 s in a separate test, but in quiet it added 0.08 s and an occasional delay of over 2 s, so it stays off. The simulator also bypasses the noise suppression that browsers apply to a real microphone.

## Search

Share of questions whose right article is among the top three. Free to repeat: `uv run python -m eval.retrieval`.

| Search | Human (95) | Human, rewritten (95) | Synthetic (50) | Follow-ups, rewritten (10) |
|---|---|---|---|---|
| Meaning only | 81% | 86% | 98% | 90% |
| BM25 only | 40% | 53% | 92% | 60% |
| Equal weights | 67% | 74% | 98% | 100% |
| **BM25 at 0.15 (used)** | **82%** | **85%** | **98%** | **100%** |

The first and last rows differ by one question, so the BM25 weight is a safeguard for exact terms rather than a proven gain. Without rewriting, the question alone finds the right article for 4 of 10 follow-ups. When the rewrite is late, the previous question stands in for it and finds 9 of 10.

The same search on Qdrant, measured in containers on one computer with 60 questions and their rewrites:

| | In memory (default) | Qdrant |
|---|---|---|
| Comparing vectors | 0.2 ms | 5–6 ms |
| Whole search | 29–32 ms | 37–43 ms |
| Right article in the top three: human, rewritten, synthetic, follow-ups | 82%, 85%, 98%, 100% | the same |

Qdrant returns the 100 closest chunks instead of all 584, so the order of articles sometimes differs. When the previous question stands in for a late rewrite, that costs one follow-up of 10.

## Model choices

Short probes, good enough to rule options out rather than to rank them.

| Role | Chosen | Why |
|---|---|---|
| Language model | Gemma 4 31B | First word after 0.14 s. GPT-6 Luna answered slightly better but took 1.3 s for a full answer against 0.3 s, so it is the backup |
| Speech to text | AssemblyAI 3.7 Realtime Agent | Kept technical terms such as "CNAME". Deepgram Flux and Nova-3 finished about as fast but misheard it; they were tried without the list of terms, so this is not a fair ranking |
| Text to speech | Fish S3 Pro, low latency mode | First sound after 0.17 s against 0.29 s in the standard mode, with no gaps in 8 replies, at under a third of the price of Sonic 3.6, which was slightly faster |
| Embeddings | Granite Small R2, local | Best of the models tried on these articles, and a search takes about 20 ms on a laptop CPU |
| False claim check | Microsoft Decision 1.1 | Told false claims ("your ticket is submitted") from ordinary sentences with a wide margin, and raised no false alarm on 183 real answers. Gemini Decision 2 was faster, 0.14 s against 0.22 s, but its scores nearly overlapped; GPT-6 Luna missed several claims |

## What measuring changed

- **Whole, structured articles** helped answers more than any search change. The dataset's plain text had glued headings to sentences and lost its lists.
- **Asking for a shorter first sentence was rejected.** It would have saved about 0.1 s, but the model turned "not covered, though you can ask for a review" into "no, you cannot".
- **Waiting only 100 ms for the rewrite was rejected.** It was faster, but after a change of topic the agent searched for the previous one.
- **Speech exposed what text could not.** A caller who pauses mid-sentence arrives as several messages, and searching for the last one alone gave wrong answers.
- **An impatient simulated caller** got the model to announce a ticket that code had refused. Code now speaks the outcome.
- **Short replies felt slow.** The end-of-turn model was unsure about "Actually no, forget it" and waited 2.5 s. The limit is now 1.5 s.
- **Testing a real outage** showed that the agent could go silent for a whole call. The cause was a bug in the SDK, not the outage.
