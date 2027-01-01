
## System Architecture

## Version 1
```mermaid
flowchart TB
    subgraph OFFLINE["Offline Ingestion, Verification & Router Training"]
        DS["MuSiQue + 2WikiMultihopQA + HotpotQA<br/>(600 train / 150 dev / 450 test + 12,970 chunks)"]
        DS -->|"FastEmbed ONNX<br/>Granite-Small-R2 + SPLADE++"| QD[("Qdrant<br/>hoproute_chunks_prod")]
        DS -->|"OpenRouter OpenAI SDK<br/>ling-3.0-flash, pack=5, effort=none"| EXT["LLM Triple Extractor"]
        EXT --> GATE["Deterministic Grounding Gate<br/>(81,422 verified / 890 rejected = 98.9%)"]
        GATE --> ER["Two-Stage Entity Resolution<br/>(Normalized Aliases + Blocked Cosine >= 0.90)"]
        ER --> NJ[("Neo4j 2026.10.2<br/>48,850 Entities | 77,395 Edges | 100% Provenance")]
        RT["router_train (600 Qs)"] -->|"Cheapest Sufficient Path"| TRAIN["Rule vs LogReg vs LightGBM"]
        TRAIN -->|"Register & Promote"| MLF[("MLflow Registry<br/>hoproute-router@champion")]
    end

    subgraph ONLINE["Online Serving, Citation Verification & Observability"]
        Q["POST /query (FastAPI)"] --> ROUTER["LearnedRouter (@champion)<br/>< 1 ms, 11 zero-LLM features"]
        ROUTER -->|"vector_hybrid"| QD
        ROUTER -->|"graph"| NJ
        ROUTER -->|"hybrid"| HYB["Weighted RRF + Cross-Encoder<br/>(jina-reranker-v1-turbo-en)"]
        QD --> HYB
        NJ --> HYB
        QD --> GEN["GroundedGenerator +<br/>Deterministic CitationVerifier / Abstention"]
        NJ --> GEN
        HYB --> GEN
        GEN -->|"OpenRouter /api/v1/decisions"| JUDGE["Decision Judge<br/>(nemotron-3.5-decision-8b)"]
        Q -.->|"OpenInference OTLP/HTTP<br/>tagged with mlflow.run_id"| PHX[("Arize Phoenix<br/>Traces & OOD Drift")]
    end
```

## Version 2
```mermaid
flowchart TB

    CLIENT(["API Clients / Applications"])

    subgraph SECURITY["01 · CONTROL PLANE & SECURITY"]
        direction TB
        AUTH["JWT Authentication"]
        RBAC["RBAC Authorization"]
        TENANT["Tenant-Scoped Data Isolation"]
        VAULT[("Encrypted API Key Vault")]
        PII["PII Masking"]
        AUDIT["Audit Trail"]

        AUTH --> RBAC --> TENANT
        VAULT --> TENANT
        TENANT --> PII
        TENANT --> AUDIT
    end

    subgraph GATEWAY["02 · INFERENCE GATEWAY"]
        direction TB
        ENTRY["Inference Gateway"]
        ROUTER["Provider-Agnostic Router"]
        subgraph MODES["EXECUTION MODES"]
            direction TB
            REALTIME["Real-Time Inference"]
            BATCH["Batch Inference"]
        end
        METER["Per-Call Token & Cost Metering"]

        ENTRY --> ROUTER
        ROUTER --> REALTIME
        ROUTER --> BATCH
        REALTIME --> METER
        BATCH --> METER
    end

    subgraph PROVIDERS["03 · MODEL PROVIDER ADAPTERS"]
        direction TB
        subgraph CLOUD["CLOUD PROVIDERS"]
            direction TB
            CO["Cohere"]
            OA["OpenAI"]
            AN["Anthropic"]
            GE["Google Gemini"]
        end
        VLLM["Local vLLM"]
    end

    subgraph RELIABILITY["04 · CONCURRENCY & RELIABILITY"]
        direction TB
        PG[("PostgreSQL")]
        subgraph WORKERS["CONCURRENT WORKER QUEUE"]
            direction TB
            QUEUE["Job Queue"]
            LOCK["SKIP LOCKED"]
            WORKER["Concurrent Workers"]
            QUEUE --> LOCK --> WORKER
        end

        subgraph STREAM["REAL-TIME STREAMING"]
            direction TB
            NOTIFY["LISTEN / NOTIFY"]
            SSE["Server-Sent Events (SSE)"]
            NOTIFY --> SSE
        end

        CI["Schema-Drift CI Gates"]

        PG --> QUEUE
        PG --> NOTIFY
        CI -.-> PG
    end

    subgraph OBS["05 · OBSERVABILITY"]
        direction TB
        OTEL["OpenTelemetry"]
        JAEGER["Jaeger Distributed Tracing"]
        OTEL --> JAEGER
    end

    CLIENT --> AUTH
    PII --> ENTRY

    ROUTER --> CO
    ROUTER --> OA
    ROUTER --> AN
    ROUTER --> GE
    ROUTER --> VLLM

    METER --> PG
    BATCH -.-> QUEUE
    WORKER -.-> NOTIFY
    SSE --> CLIENT

    ENTRY -.-> OTEL
    WORKER -.-> OTEL
    NOTIFY -.-> OTEL
    AUDIT -.-> OTEL

    classDef security fill:#172554,stroke:#3b82f6,color:#eff6ff
    classDef inference fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef reliability fill:#713f12,stroke:#eab308,color:#fefce8
    classDef observability fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef external fill:#334155,stroke:#94a3b8,color:#ffffff

    class AUTH,RBAC,TENANT,VAULT,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER inference
    class CO,OA,AN,GE,VLLM provider
    class PG,QUEUE,LOCK,WORKER,NOTIFY,SSE,CI reliability
    class OTEL,JAEGER observability
    class CLIENT external

    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#fff
    style MODES fill:#064e3b,stroke:#34d399,color:#fff
    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#fff
    style CLOUD fill:#1e293b,stroke:#64748b,color:#fff
    style RELIABILITY fill:#422006,stroke:#eab308,stroke-width:2px,color:#fff
    style WORKERS fill:#713f12,stroke:#ca8a04,color:#fff
    style STREAM fill:#713f12,stroke:#ca8a04,color:#fff
    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#fff
```

## Version 3
```mermaid
flowchart TB

    CLIENT(["API Clients / Applications"])

    %% 01 - SECURITY
    subgraph SECURITY["01 · CONTROL PLANE & SECURITY"]
        direction TB

        subgraph IDENTITY["IDENTITY & ACCESS"]
            direction LR
            AUTH["JWT Authentication"]
            RBAC["RBAC Authorization"]
            TENANT["Tenant-Scoped Isolation"]
            AUTH --> RBAC --> TENANT
        end

        subgraph PROTECTION["DATA PROTECTION & GOVERNANCE"]
            direction LR
            VAULT[("Encrypted API Key Vault")]
            PII["PII Masking"]
            AUDIT["Audit Trail"]
        end

        VAULT --> TENANT
        TENANT --> PII
        TENANT --> AUDIT
    end

    %% 02 - INFERENCE
    subgraph GATEWAY["02 · INFERENCE GATEWAY"]
        direction TB

        ENTRY["Inference Gateway"]
        ROUTER["Provider-Agnostic Router"]

        subgraph EXECUTION["EXECUTION MODES"]
            direction LR
            REALTIME["Real-Time Inference"]
            BATCH["Batch Inference"]
        end

        METER["Per-Call Token & Cost Metering"]

        ENTRY --> ROUTER
        ROUTER --> REALTIME
        ROUTER --> BATCH
        REALTIME --> METER
        BATCH --> METER
    end

    %% 03 - PROVIDERS
    subgraph PROVIDERS["03 · MODEL PROVIDER ADAPTERS"]
        direction TB

        subgraph CLOUD["CLOUD PROVIDERS"]
            direction LR
            CO["Cohere"]
            OA["OpenAI"]
            AN["Anthropic"]
            GE["Google Gemini"]
        end

        VLLM["Local vLLM"]
    end

    %% 04 - RELIABILITY
    subgraph RELIABILITY["04 · CONCURRENCY & RELIABILITY"]
        direction TB

        PG[("PostgreSQL")]

        subgraph PROCESSING["ASYNC PROCESSING"]
            direction LR
            QUEUE["Job Queue"]
            LOCK["SKIP LOCKED"]
            WORKER["Concurrent Workers"]
            QUEUE --> LOCK --> WORKER
        end

        subgraph STREAMING["REAL-TIME STREAMING"]
            direction LR
            NOTIFY["LISTEN / NOTIFY"]
            SSE["Server-Sent Events"]
            NOTIFY --> SSE
        end

        CI["Schema-Drift CI Gates"]

        PG --> QUEUE
        PG --> NOTIFY
        CI -.-> PG
    end

    %% 05 - OBSERVABILITY
    subgraph OBS["05 · OBSERVABILITY"]
        direction LR
        OTEL["OpenTelemetry"]
        JAEGER["Jaeger Distributed Tracing"]
        OTEL --> JAEGER
    end

    %% PRIMARY ARCHITECTURE FLOW
    CLIENT --> AUTH
    PII --> ENTRY
    ROUTER --> PROVIDERS

    %% INFRASTRUCTURE INTEGRATIONS
    METER --> PG
    BATCH -.-> QUEUE
    WORKER -.-> NOTIFY
    SSE --> CLIENT

    %% OBSERVABILITY INTEGRATION
    ENTRY -.-> OTEL
    AUDIT -.-> OTEL
    WORKER -.-> OTEL

    %% STYLING
    classDef security fill:#172554,stroke:#3b82f6,color:#eff6ff
    classDef inference fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef reliability fill:#713f12,stroke:#eab308,color:#fefce8
    classDef observability fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef external fill:#334155,stroke:#94a3b8,color:#ffffff

    class AUTH,RBAC,TENANT,VAULT,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER inference
    class CO,OA,AN,GE,VLLM provider
    class PG,QUEUE,LOCK,WORKER,NOTIFY,SSE,CI reliability
    class OTEL,JAEGER observability
    class CLIENT external

    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style IDENTITY fill:#172554,stroke:#3b82f6,color:#fff
    style PROTECTION fill:#172554,stroke:#3b82f6,color:#fff

    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#fff
    style EXECUTION fill:#064e3b,stroke:#34d399,color:#fff

    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#fff
    style CLOUD fill:#1e293b,stroke:#64748b,color:#fff

    style RELIABILITY fill:#422006,stroke:#eab308,stroke-width:2px,color:#fff
    style PROCESSING fill:#713f12,stroke:#ca8a04,color:#fff
    style STREAMING fill:#713f12,stroke:#ca8a04,color:#fff

    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#fff
```

## Version 4
```mermaid

flowchart TB

    CLIENT(["API Clients / Applications"])

    %% 01 - SECURITY
    subgraph SECURITY["01 · CONTROL PLANE & SECURITY"]
        direction TB

        subgraph IDENTITY["IDENTITY & ACCESS"]
            direction LR
            AUTH["JWT Authentication"]
            RBAC["RBAC Authorization"]
            TENANT["Tenant-Scoped Isolation"]
            AUTH --> RBAC --> TENANT
        end

        subgraph PROTECTION["DATA PROTECTION & GOVERNANCE"]
            direction LR
            VAULT[("Encrypted API Key Vault")]
            PII["PII Masking"]
            AUDIT["Audit Trail"]
        end

        VAULT --> TENANT
        TENANT --> PII
        TENANT --> AUDIT
    end

    %% 02 - INFERENCE
    subgraph GATEWAY["02 · INFERENCE GATEWAY"]
        direction TB

        ENTRY["Inference Gateway"]
        ROUTER["Provider-Agnostic Router"]

        subgraph EXECUTION["EXECUTION MODES"]
            direction LR
            REALTIME["Real-Time Inference"]
            BATCH["Batch Inference"]
        end

        METER["Per-Call Token & Cost Metering"]

        ENTRY --> ROUTER
        ROUTER --> REALTIME
        ROUTER --> BATCH
        REALTIME --> METER
        BATCH --> METER
    end

    %% 03 - PROVIDERS
    subgraph PROVIDERS["03 · MODEL PROVIDER ADAPTERS"]
        direction TB

        subgraph CLOUD["CLOUD PROVIDERS"]
            direction LR
            CO["Cohere"]
            OA["OpenAI"]
            AN["Anthropic"]
            GE["Google Gemini"]
        end

        VLLM["Local vLLM"]
    end

    %% 04 - RELIABILITY
    subgraph RELIABILITY["04 · CONCURRENCY & RELIABILITY"]
        direction TB

        PG[("PostgreSQL")]

        subgraph PROCESSING["ASYNC PROCESSING"]
            direction LR
            QUEUE["Job Queue"]
            LOCK["SKIP LOCKED"]
            WORKER["Concurrent Workers"]
            QUEUE --> LOCK --> WORKER
        end

        subgraph STREAMING["REAL-TIME STREAMING"]
            direction LR
            NOTIFY["LISTEN / NOTIFY"]
            SSE["Server-Sent Events"]
            NOTIFY --> SSE
        end

        CI["Schema-Drift CI Gates"]

        PG --> QUEUE
        PG --> NOTIFY
        CI -.-> PG
    end

    %% 05 - OBSERVABILITY
    subgraph OBS["05 · OBSERVABILITY"]
        direction LR
        OTEL["OpenTelemetry"]
        JAEGER["Jaeger Distributed Tracing"]
        OTEL --> JAEGER
    end

    %% PRIMARY ARCHITECTURE FLOW
    CLIENT --> AUTH
    PII --> ENTRY
    ROUTER --> PROVIDERS

    %% INFRASTRUCTURE INTEGRATIONS
    METER --> PG
    BATCH -.-> QUEUE
    WORKER -.-> NOTIFY
    SSE --> CLIENT

    %% OBSERVABILITY INTEGRATION
    ENTRY -.-> OTEL
    AUDIT -.-> OTEL
    WORKER -.-> OTEL

    %% STYLING
    classDef security fill:#172554,stroke:#3b82f6,color:#eff6ff
    classDef inference fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef reliability fill:#713f12,stroke:#eab308,color:#fefce8
    classDef observability fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef external fill:#334155,stroke:#94a3b8,color:#ffffff

    class AUTH,RBAC,TENANT,VAULT,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER inference
    class CO,OA,AN,GE,VLLM provider
    class PG,QUEUE,LOCK,WORKER,NOTIFY,SSE,CI reliability
    class OTEL,JAEGER observability
    class CLIENT external

    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style IDENTITY fill:#172554,stroke:#3b82f6,color:#fff
    style PROTECTION fill:#172554,stroke:#3b82f6,color:#fff

    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#fff
    style EXECUTION fill:#064e3b,stroke:#34d399,color:#fff

    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#fff
    style CLOUD fill:#1e293b,stroke:#64748b,color:#fff

    style RELIABILITY fill:#422006,stroke:#eab308,stroke-width:2px,color:#fff
    style PROCESSING fill:#713f12,stroke:#ca8a04,color:#fff
    style STREAMING fill:#713f12,stroke:#ca8a04,color:#fff

    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#fff
```

## Version 5
```mermaid

flowchart TB

    CLIENT(["API Clients / Applications"])

    subgraph SECURITY["01 · CONTROL PLANE & SECURITY"]
        direction TB

        subgraph IDENTITY["IDENTITY & ACCESS"]
            direction LR
            AUTH["JWT Authentication"]
            RBAC["RBAC Authorization"]
            TENANT["Tenant-Scoped Isolation"]
            AUTH --> RBAC --> TENANT
        end

        subgraph PROTECTION["DATA PROTECTION"]
            direction LR
            VAULT[("Encrypted API Key Vault")]
            PII["PII Masking"]
            AUDIT["Audit Trail"]
        end

        VAULT --> TENANT
        TENANT --> PII
        TENANT --> AUDIT
    end

    %% TOP TIER: INFERENCE + PROVIDERS
    subgraph TOP_TIER[" "]
        direction LR

        subgraph GATEWAY["02 · INFERENCE GATEWAY"]
            direction TB
            ENTRY["Inference Gateway"]
            ROUTER["Provider-Agnostic Router"]

            subgraph MODES["EXECUTION MODES"]
                direction LR
                REALTIME["Real-Time Inference"]
                BATCH["Batch Inference"]
            end

            METER["Token & Cost Metering"]

            ENTRY --> ROUTER
            ROUTER --> REALTIME
            ROUTER --> BATCH
            REALTIME --> METER
            BATCH --> METER
        end

        subgraph PROVIDERS["03 · MODEL PROVIDER ADAPTERS"]
            direction TB

            subgraph CLOUD["CLOUD PROVIDERS"]
                direction LR
                CO["Cohere"]
                OA["OpenAI"]
                AN["Anthropic"]
                GE["Google Gemini"]
            end

            VLLM["Local vLLM"]
        end
    end

    %% BOTTOM TIER: RELIABILITY + OBSERVABILITY
    subgraph BOTTOM_TIER[" "]
        direction LR

        subgraph RELIABILITY["04 · CONCURRENCY & RELIABILITY"]
            direction TB
            PG[("PostgreSQL")]

            subgraph PROCESSING["ASYNC PROCESSING"]
                direction LR
                QUEUE["Job Queue"]
                LOCK["SKIP LOCKED"]
                WORKER["Concurrent Workers"]
                QUEUE --> LOCK --> WORKER
            end

            subgraph STREAMING["REAL-TIME STREAMING"]
                direction LR
                NOTIFY["LISTEN / NOTIFY"]
                SSE["Server-Sent Events"]
                NOTIFY --> SSE
            end

            CI["Schema-Drift CI Gates"]

            PG --> QUEUE
            PG --> NOTIFY
            CI -.-> PG
        end

        subgraph OBS["05 · OBSERVABILITY"]
            direction TB
            OTEL["OpenTelemetry"]
            JAEGER["Jaeger Distributed Tracing"]
            OTEL --> JAEGER
        end
    end

    %% PRIMARY CONNECTIONS
    CLIENT --> AUTH
    PII --> ENTRY

    ROUTER --> CO
    ROUTER --> OA
    ROUTER --> AN
    ROUTER --> GE
    ROUTER --> VLLM

    %% INFRASTRUCTURE
    METER --> PG
    BATCH -.-> QUEUE
    WORKER -.-> NOTIFY
    SSE -.-> CLIENT

    %% TELEMETRY
    ENTRY -.-> OTEL
    AUDIT -.-> OTEL
    WORKER -.-> OTEL

    %% COLORS
    classDef security fill:#172554,stroke:#3b82f6,color:#eff6ff
    classDef inference fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef reliability fill:#713f12,stroke:#eab308,color:#fefce8
    classDef observability fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef external fill:#334155,stroke:#94a3b8,color:#ffffff

    class AUTH,RBAC,TENANT,VAULT,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER inference
    class CO,OA,AN,GE,VLLM provider
    class PG,QUEUE,LOCK,WORKER,NOTIFY,SSE,CI reliability
    class OTEL,JAEGER observability
    class CLIENT external

    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style IDENTITY fill:#172554,stroke:#3b82f6,color:#fff
    style PROTECTION fill:#172554,stroke:#3b82f6,color:#fff

    style TOP_TIER fill:transparent,stroke:transparent
    style BOTTOM_TIER fill:transparent,stroke:transparent

    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#fff
    style MODES fill:#064e3b,stroke:#34d399,color:#fff

    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#fff
    style CLOUD fill:#1e293b,stroke:#64748b,color:#fff

    style RELIABILITY fill:#422006,stroke:#eab308,stroke-width:2px,color:#fff
    style PROCESSING fill:#713f12,stroke:#ca8a04,color:#fff
    style STREAMING fill:#713f12,stroke:#ca8a04,color:#fff

    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#fff

```

## Version 6
```mermaid
flowchart TB

    CLIENT(["API Clients / Applications"])

    subgraph SECURITY["01 · CONTROL PLANE & SECURITY"]
        direction TB

        subgraph IDENTITY["IDENTITY & ACCESS"]
            direction LR
            AUTH["JWT Authentication"]
            RBAC["RBAC Authorization"]
            TENANT["Tenant-Scoped Isolation"]
            AUTH --> RBAC --> TENANT
        end

        subgraph PROTECTION["DATA PROTECTION"]
            direction LR
            VAULT[("Encrypted API Key Vault")]
            PII["PII Masking"]
            AUDIT["Audit Trail"]
        end

        VAULT --> TENANT
        TENANT --> PII
        TENANT --> AUDIT
    end

    subgraph GATEWAY["02 · INFERENCE GATEWAY"]
        direction TB

        ENTRY["Inference Gateway"]
        ROUTER["Provider-Agnostic Router"]

        subgraph MODES["EXECUTION MODES"]
            direction LR
            REALTIME["Real-Time Inference"]
            BATCH["Batch Inference"]
        end

        METER["Token & Cost Metering"]

        ENTRY --> ROUTER
        ROUTER --> REALTIME
        ROUTER --> BATCH
        REALTIME --> METER
        BATCH --> METER
    end

    %% LOWER TIER
    subgraph LOWER[" "]
        direction LR

        %% LEFT: RELIABILITY
        subgraph RELIABILITY["04 · CONCURRENCY & RELIABILITY"]
            direction TB

            PG[("PostgreSQL")]

            subgraph PROCESSING["ASYNC PROCESSING"]
                direction LR
                QUEUE["Job Queue"]
                LOCK["SKIP LOCKED"]
                WORKER["Concurrent Workers"]
                QUEUE --> LOCK --> WORKER
            end

            subgraph STREAMING["REAL-TIME STREAMING"]
                direction LR
                NOTIFY["LISTEN / NOTIFY"]
                SSE["Server-Sent Events"]
                NOTIFY --> SSE
            end

            CI["Schema-Drift CI Gates"]

            PG --> QUEUE
            PG --> NOTIFY
            CI -.-> PG
        end

        %% RIGHT: PROVIDERS + OBSERVABILITY
        subgraph RIGHT[" "]
            direction TB

            subgraph PROVIDERS["03 · MODEL PROVIDER ADAPTERS"]
                direction TB

                subgraph CLOUD["CLOUD PROVIDERS"]
                    direction LR
                    CO["Cohere"]
                    OA["OpenAI"]
                    AN["Anthropic"]
                    GE["Google Gemini"]
                end

                VLLM["Local vLLM"]
            end

            subgraph OBS["05 · OBSERVABILITY"]
                direction TB
                OTEL["OpenTelemetry"]
                JAEGER["Jaeger Distributed Tracing"]
                OTEL --> JAEGER
            end
        end
    end

    %% CONNECTIONS
    CLIENT --> AUTH
    PII --> ENTRY

    ROUTER --> CO
    ROUTER --> OA
    ROUTER --> AN
    ROUTER --> GE
    ROUTER --> VLLM

    METER --> PG
    BATCH -.-> QUEUE
    WORKER -.-> NOTIFY
    SSE -.-> CLIENT

    ENTRY -.-> OTEL
    AUDIT -.-> OTEL
    WORKER -.-> OTEL

    %% COLORS
    classDef security fill:#172554,stroke:#3b82f6,color:#eff6ff
    classDef inference fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#64748b,color:#f8fafc
    classDef reliability fill:#713f12,stroke:#eab308,color:#fefce8
    classDef observability fill:#581c87,stroke:#a855f7,color:#faf5ff
    classDef external fill:#334155,stroke:#94a3b8,color:#ffffff

    class AUTH,RBAC,TENANT,VAULT,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER inference
    class CO,OA,AN,GE,VLLM provider
    class PG,QUEUE,LOCK,WORKER,NOTIFY,SSE,CI reliability
    class OTEL,JAEGER observability
    class CLIENT external

    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style IDENTITY fill:#172554,stroke:#3b82f6,color:#fff
    style PROTECTION fill:#172554,stroke:#3b82f6,color:#fff

    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#fff
    style MODES fill:#064e3b,stroke:#34d399,color:#fff

    style LOWER fill:transparent,stroke:transparent
    style RIGHT fill:transparent,stroke:transparent

    style RELIABILITY fill:#422006,stroke:#eab308,stroke-width:2px,color:#fff
    style PROCESSING fill:#713f12,stroke:#ca8a04,color:#fff
    style STREAMING fill:#713f12,stroke:#ca8a04,color:#fff

    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#fff
    style CLOUD fill:#1e293b,stroke:#64748b,color:#fff

    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#fff

```

## Version 7
```mermaid

flowchart TB
    CLIENT(["API Clients / Applications"])

    subgraph SECURITY["01 · Control Plane & Security"]
        VAULT[("Encrypted API<br/>Key Vault")]
        IAM["JWT Auth → RBAC<br/>Tenant-Scoped Isolation"]
        PII["PII Masking"]
        AUDIT["Audit Trail"]

        VAULT --> IAM
        IAM --> PII
        IAM --> AUDIT
    end

    subgraph GATEWAY["02 · Inference Gateway"]
        ENTRY["Inference Gateway"]
        ROUTER["Provider-Agnostic Router"]
        REALTIME["Real-Time Inference"]
        BATCH["Batch Inference"]
        METER["Per-Call Token &<br/>Cost Metering"]

        ENTRY --> ROUTER
        ROUTER --> REALTIME
        ROUTER --> BATCH
        REALTIME --> METER
        BATCH --> METER
    end

    subgraph PROVIDERS["03 · Model Provider Adapters"]
        CLOUD["Cloud Providers<br/>Cohere · OpenAI<br/>Anthropic · Google Gemini"]
        VLLM["Local vLLM"]
    end

    subgraph RELIABILITY["04 · Concurrency & Reliability"]
        CI["Schema-Drift<br/>CI Gates"]
        PG[("PostgreSQL")]
        WORKERS["Job Queue · SKIP LOCKED<br/>Concurrent Workers"]
        STREAM["LISTEN / NOTIFY<br/>Server-Sent Events (SSE)"]

        CI -.-> PG
        PG --> WORKERS
        PG --> STREAM
        WORKERS -.-> STREAM
    end

    subgraph OBS["05 · Observability"]
        OTEL["OpenTelemetry (OTLP)"]
        JAEGER["Jaeger Distributed Tracing"]

        OTEL --> JAEGER
    end

    %% Primary request flow
    CLIENT --> IAM
    PII --> ENTRY

    %% Provider routing
    ROUTER --> CLOUD
    ROUTER --> VLLM

    %% Persistence, async batch & streaming
    METER -->|"usage & cost"| PG
    BATCH -.->|"enqueue"| WORKERS
    STREAM -.->|"SSE stream"| CLIENT

    %% Telemetry
    AUDIT -.-> OTEL
    ENTRY -.-> OTEL
    WORKERS -.-> OTEL

    %% Node styling
    classDef external fill:#334155,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
    classDef security fill:#1e3a8a,stroke:#60a5fa,stroke-width:1.5px,color:#eff6ff
    classDef gateway fill:#065f46,stroke:#34d399,stroke-width:1.5px,color:#ecfdf5
    classDef provider fill:#1e293b,stroke:#94a3b8,stroke-width:1.5px,color:#f8fafc
    classDef reliability fill:#78350f,stroke:#fbbf24,stroke-width:1.5px,color:#fef3c7
    classDef observability fill:#581c87,stroke:#c084fc,stroke-width:1.5px,color:#faf5ff

    class CLIENT external
    class VAULT,IAM,PII,AUDIT security
    class ENTRY,ROUTER,REALTIME,BATCH,METER gateway
    class CLOUD,VLLM provider
    class CI,PG,WORKERS,STREAM reliability
    class OTEL,JAEGER observability

    %% Subgraph styling
    style SECURITY fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#93c5fd
    style GATEWAY fill:#052e25,stroke:#10b981,stroke-width:2px,color:#6ee7b7
    style PROVIDERS fill:#111827,stroke:#64748b,stroke-width:2px,color:#cbd5e1
    style RELIABILITY fill:#451a03,stroke:#eab308,stroke-width:2px,color:#fde68a
    style OBS fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#d8b4fe

```