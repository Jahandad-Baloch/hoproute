# ADR-003: Separate MLflow (Experiment Lifecycle & Registry) from Arize Phoenix (Runtime Observability)

* **Status:** Accepted
* **Date:** December 2026
* **Context:** HopRoute (`src/hoproute/eval/ablation.py`, `src/hoproute/router/classifier.py`, `src/hoproute/observability/tracer.py`, `src/hoproute/api/app.py`)

---

## Context

Modern MLflow (`v3.18.1`) and Arize Phoenix (`v22.1.0`) overlap superficially: both advertise tracing and LLM evaluation utilities. Without a clear boundary, teams either duplicate telemetry across both stores or tightly couple dependencies (such as MLflow's internal `mlflow.genai.scorers.phoenix` wrappers vs. breaking changes in `arize-phoenix-evals v4.0.0`).

Additionally, local development alongside existing OpenTelemetry collectors (`FIDP` Jaeger holding host port `4317`) and security advisories (`CVE-2026-116692` RCE / `CVE-2026-64849` SSRF in MLflow `< 3.17.0`) required explicit infrastructure hardening.

## Decision

Establish a **strict lifecycle vs. runtime boundary** between MLflow and Arize Phoenix, bridged solely via `mlflow.run_id` and `mlflow.router_version` span attributes:

* **MLflow (`mlflow>=3.18.1,<4.0`):** System of record for **offline experimentation and artifact promotion**—logging retrieval ablations (`hoproute-ablations`, `-v1`, `-v2`), router training (`hoproute-ablations-router`), paired bootstrap JSONs, and registering `hoproute-router@champion` (serialized with `serialization_format="cloudpickle"` for `LGBMClassifier` compatibility under MLflow 3.14+'s `skops` default).
* **Arize Phoenix (`arizephoenix/phoenix:version-22.1.0`, Elastic-2.0 source-available):** System of record for **online inference tracing and drift inspection**—receiving OpenInference spans (`CHAIN` $\rightarrow$ `RETRIEVER` $\rightarrow$ `LLM`) via `phoenix.otel.register` over OTLP HTTP (`:6006/v1/traces`, gRPC shifted to `14317:4317`, `PHOENIX_ENABLE_AUTH=false` locally).
* **Decoupled Judge Execution:** Run `DecisionFaithfulnessJudge` (`POST /api/v1/decisions` on `nvidia/nemotron-3.5-decision-8b`) natively and log aggregate metrics cleanly via `mlflow.log_metrics()` (sanitizing `@` $\rightarrow$ `_at_` for MLflow REST compliance).

## Consequences & Trade-Offs

* **Clear Diagnostic Loop:** Any failing `/query` trace in Phoenix (`phoenix_trace_id`) carries the exact `mlflow.run_id` and `mlflow.router_version` of the `@champion` artifact that served it, while avoiding double-logging raw evaluation rows into both databases.
* **Operational Overhead:** Maintains two UI/storage containers (`:5000` and `:6006`) and requires `--allowed-hosts "*"` on MLflow 3.x Docker servers.
* **Revisit Trigger:** Merge into a single observability tool only if a lightweight production deployment requires single-container ops and does not need separate Model Registry promotion (`@champion`) or OpenInference trace/drift views.