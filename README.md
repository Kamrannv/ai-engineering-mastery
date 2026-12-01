# ai-engineering-mastery
AI Engineering Mastery

LLM ⊂ Generative AI ⊂ Deep Learning ⊂ Machine Learning ⊂ AI

---

## Production AI system map (baseline — lesson 0.1)

```mermaid
flowchart LR
    U[📱 Client app<br/>iOS / Web] --> API[Backend API<br/>auth · rate limits]
    API --> O[Orchestrator<br/>prompting · routing]

    D[(Data<br/>sources · cleaning · chunking)] --> R[Retrieval<br/>embeddings · vector DB]
    R --> O
    O --> T[Tools<br/>function calling · APIs]
    T --> O
    O --> M{{Model<br/>LLM — the only learned part}}
    M --> G[Output checks<br/>guardrails · validation]
    G --> API

    G -. logs .-> E[Evaluation<br/>test sets · metrics · LLM-as-a-Judge]
    G -. traces .-> MON[Monitoring<br/>latency · cost · drift]
    E -. feedback .-> O
    MON -. alerts .-> O
```

> Only the **Model** box is learned from data. Everything else is ordinary engineering —
> and that is where most production work happens.

---

## Can I explain it? — self-assessment

Marked honestly at the start; re-marked at every stage checkpoint.

| # | Component | What it does | Status (0.1) | Stage checkpoint |
|---|-----------|--------------|:------------:|:----------------:|
| 1 | Client app | UI, streaming responses, offline / error states | ✅ can explain | |
| 2 | Backend API | Auth, rate limiting, request validation | ✅ can explain | |
| 3 | Data | Collect, clean, chunk and version source data | ❌ cannot yet | Stage 2 |
| 4 | Model | Next-token prediction, context window, pre- vs post-training | ❌ cannot yet | Stage 4–5 |
| 5 | Retrieval | Embeddings, vector search, reranking (RAG) | ❌ cannot yet | Stage 6 |
| 6 | Orchestration | Prompt assembly, routing, tool calling, agents | ❌ cannot yet | Stage 5, 8 |
| 7 | Output checks | Guardrails, schema validation, PII filtering | ❌ cannot yet | Stage 10 |
| 8 | Evaluation | Test datasets, metrics, LLM-as-a-Judge, offline vs online | ❌ cannot yet | Stage 7 |
| 9 | Monitoring | Latency, cost, quality, drift detection, alerting | ❌ cannot yet | Stage 9 |

Legend: ✅ can explain · 🟡 partly · ❌ cannot yet

---

## Repo structure

```
ai-engineering-mastery/
├── README.md                     ← this map
└── stage-0/
    └── 0.1-ai-landscape/
        └── NOTES.md              ← ELI5 · Feynman explanation · interview answers
```

## Progress

- [x] 0.1 — The AI landscape
- [ ] 0.2 — …

---

*Commit convention:* `<lesson code>: <short summary>` — e.g. `0.1: AI system map`
