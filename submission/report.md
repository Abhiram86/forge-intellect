---
candidate_name: "Alla Abhiram"
github_repo: "https://github.com/Abhiram86/forge-intellect"
llm_models: ["NVIDIA NIM perplexity-ai/pplx-decider-v1.3 (triage and routing)",
  "Groq qwen/qwen3.8-27b (solution generation)"]
embedding_model: "nvidia/nemotron-3.5-embed-1b"
retrieval: "BM25 + vector search (cosine similarity) over numpy binary files"
storage: ["numpy binary files"]
extensions_built: ["smarter_retrieval", "safety", "cost_speed"]
avg_cost_usd_per_ticket: 0.0017
p95_latency_seconds: 22.83
---

# Report

## 1. Summary

I have built relatively simple rather than using too complex architectures, where I used a combination of decision based llms + generative text llms. Where decision based llms are used for mapping decisions or say classification which doesnt hallucinate since they output the schema provided this is used in 2 phases
1st in normal solvability check and second is at retrieval where to check whether technical assistance needed

## 2. Architecture

```mermaid
flowchart TD
        subgraph Indexing["Offline Index (index command)"]
            KB["past_tickets.json (60) + modules/*.txt (5)"] --> CHUNK["140 chunks across 65 IDs + code/key extraction"]
            CHUNK --> EMB1["NVIDIA nemotron-3.5-embed-1b (passage)"]
            EMB1 --> DISK["Save index/vectors.npy, docs.json, manifest.json"]
        end

        subgraph Runtime["Per-Ticket Pipeline (predict / evaluate)"]
            IN["Incoming ticket JSON"] --> SAN["sanitize_ticket: extract codes/keys, flag injection, wrap untrusted text"]
            SAN --> STGA["Stage A: NVIDIA pplx-decider-v1.3 (solvable, is_clear, module, injection)"]
            STGA -->|"solvable < 0.50 and clear"| MAN1["Skip retrieval & Groq -> visibility: manual"]
            STGA -->|"solvable < 0.50 and unclear"| MAN2["Skip retrieval -> Groq (effort: none) for rewrite -> manual"]
            STGA -->|"solvable >= 0.50"| RET["Hybrid Search: cosine (0.62) + BM25Okapi (0.38) + code/key boost"]

            DISK -.->|"loaded into RAM"| RET
            RET --> STGB["Stage B: NVIDIA pplx-decider-v1.3 (requires_tech, kb_answers_ticket)"]
            STGB --> GATE{"kb_ok and hits >= 0.38?"}
            GATE -->|"Yes"| EFF{"req_tech or unclear or injection?"}
            GATE -->|"No (abstain)"| GROQ_LOW["Groq qwen/qwen3.8-27b (effort: low, SOURCES=NONE)"]

            EFF -->|"Yes"| GROQ_LOW2["Groq qwen/qwen3.8-27b (effort: low, max 800 tok)"]
            EFF -->|"No"| GROQ_NONE["Groq qwen/qwen3.8-27b (effort: none, max 380 tok)"]

            GROQ_NONE -->|"429 / error"| FB["Degrade: keep Stage A/B + KB fallback"]
            GROQ_LOW2 -->|"429 / length"| GROQ_NONE
            GROQ_LOW -->|"429 / length"| GROQ_NONE

            GROQ_NONE --> GUARD["Guardrails: verify IDs, scrub leaks, calibrate confidence"]
            GROQ_LOW2 --> GUARD
            GROQ_LOW --> GUARD
            FB --> GUARD
        end

        subgraph View["Access Control (view command)"]
            GUARD --> OUT["predictions.jsonl"]
            OUT --> RBAC{"role == developer and user == assigned_to?"}
            RBAC -->|"Yes"| V_DEV["Show solution + technical_solution + quote"]
            RBAC -->|"No"| V_PUB["Strip technical_solution & quote"]
        end
```

Following T-20003 from `practice_tickets.json`:
1. `sanitize_ticket` wraps the untrusted text and pulls out error codes and config keys.
2. Stage A (`pplx-decider-v1.3`) returns solvable=true, is_clear=true, module=sales.
3. Hybrid retrieval returns T-10043 (0.6644), T-10038 (0.2445) and MOD-SALES (0.2399); only T-10043 passes the 0.38 citation threshold.
4. Stage B returns requires_technical_team=true (0.9998) and kb_answers_ticket=true (0.9841).
5. Groq (`qwen3.8-27b`, effort=low) writes a neutral client summary and puts the DB/patch steps only in `technical_solution`, citing T-10043.
6. Guardrails keep the citation because the ID exists in the KB, scrub internal names from the public summary, and set confidence=0.7747 (13.7s, $0.00365).

Why: the second decider runs only after retrieval, so out-of-scope tickets skip retrieval and the technical decision.

## 3. How it decides

- for R1, R2 and R4 -> all goes under decision model to decide with forced schema
  code in `solution/clients.py` and `solution/pipeline.py`
- for R5 -> a seperate view step checks role and assigned developer before writing JSON. `render_ticket_view` in `solution/__main__.py` drops `technical_solution` and citation quotes for every role except the assigned developer. `process_ticket` in `solution/pipeline.py` only builds `technical_solution` when `requires_technical_team` is true, and `scrub_leaks` removes internal names from the public summary, so the fix never goes into `solution`

## 4. Finding the right sources

Instead of a standalone in-memory vector db I used a numpy binary to store the vectors which are vectorized by nvidia's embedding model and retrived by using cosine similarities and bm25 algorithms

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| vector DB | numpy binary files | since each cmd line is independent we should use a disk based storage for retrieval so instead of complicating just used numpy + vector embeddings | only 1 retrieval failed among all the evaluations |
| decision models | tfidf, bag of words | while classical ml techniques work semantic based tasks classifications are often done good via llm based ones but they are slow, but in decision models we only do one pass so there is no text generation and we have rich semantically classification | all the evaluations were semantically correctly classified and was very fast (although used inference based and noticably slower than classical ml classifications) and no complexity added |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.9231 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0017 |

Three tickets that were wrong or nearly wrong:
- T-20017: predicted `is_clear=false` but gold is true. It is a new feature request, and the clarity check still asked for scoping details even though the ticket was already routed to a person. Fix: skip the clarity judgement when `solvable_by_ai` is false.
- T-20008: routing was correct but it returned no citations. MOD-SALES scored 0.6102, but `kb_answers_ticket` was 0.0167, so the source was dropped. Fix: allow a module-note citation when the module is confident and the top note matches.
- T-20005: all labels were correct but confidence was only 0.4769 because retrieval confidence was 0.4375. The answer was right but the system was not sure; better calibration would raise it.

## 7. Limitations and next steps

- Fails one query and p95 latency is 22.8 secs due to free tier caps
- Since I used all free tier models the output cap is heavily reduced (which spikes the latency)
- also the thinking ability is reduced so less output tokens which also might make the model dumber
- no complex retrieval system has been added, so complex sentences that are similar may not be retrieved
