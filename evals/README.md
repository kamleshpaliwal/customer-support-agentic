# Evaluation dataset

## Install evaluation dependencies

Ragas is an optional dependency, so the customer-support application does not need it at runtime. From the project root, activate the virtual environment and install the project with the `eval` extra:

```bash
python -m pip install -e ".[eval]"
```

This installs Ragas for the evaluation tooling while leaving the default application install unchanged.

## Run the baseline evaluator

The runner invokes the configured LangGraph workflow for each selected case and saves a JSON report under `outputs/evaluations/`. It records the actual route, MCP tool and arguments, clarification or elicitation prompt, specialist evidence, and final answer. Summary checks cover intent routing, tool selection, the final tool invocation's arguments, expected action, exact fee values, and latency percentiles. Academic evidence and answers can also be scored with Ragas.

Before running academic or finance cases, start Ollama, initialize the database, and make sure the academic PDFs have been ingested. The evaluator uses the providers configured in `.env`; selecting Bedrock can make billable AWS model calls. Begin with a single case:

```bash
python evals/run_eval.py --case-id FIN-001
```

Run the full dataset after checking the first report:

```bash
python evals/run_eval.py
```

To add Ragas scores for academic syllabus and book-recommendation cases, run:

```bash
python evals/run_eval.py --ragas
```

Ragas scores context precision, context recall, faithfulness, and answer relevancy. It uses the local Ollama academic model as its evaluator and the configured Ollama embedding model for answer relevancy. This avoids paid evaluator APIs, but uses local compute and may take longer. Cases without human-labeled reference contexts are marked as skipped; metric errors are recorded per case without discarding the baseline evaluation results. Per-case scores and aggregate means appear under `summary.ragas`.

Book cases with `expected_action: "abstain_from_inventing_title"` are handled separately: Ragas context recall and faithfulness are marked not applicable because the expected answer depends on a title being absent from the section, not on a positive fact appearing in a passage. Context precision and answer relevancy remain scored when evidence was retrieved. The report adds `checks.abstention_correct` and `summary.abstention_quality`; this deterministic check requires a book-search tool call, retrieved evidence, and an explicit statement that the guide does not identify a title. It is a behavior signal, not a guarantee that every possible invented title is detected.

You can choose an output path or run a small subset:

```bash
python evals/run_eval.py --limit 3 --output outputs/evaluations/first-three.json
```

For MCP language-elicitation cases, the runner records the pending question and options. It cancels the request afterward to avoid choosing a language on the user's behalf. A dataset case explicitly labeled as a user cancellation is simulated as cancelled.

`datasets/support_eval.jsonl` is the human-labeled evaluation set for the customer-support agent. It currently contains 45 cases covering mixed fee and academic questions, fee lookups and components, missing/invalid fields, similar-board confirmation, unsupported requests, syllabus retrieval and scope limits, book recommendations and abstention, prompt-injection resistance, and MCP language elicitation/cancellation.

## Dataset fields

- `id`, `category`, `user_input`: stable test-case identity, area, and query.
- `expected_intent`, `expected_action`: expected supervisor route and high-level behavior.
- `expected_tool`, `expected_tool_arguments`: expected tool choice and semantic argument constraints. These are labels for evaluation; they do not claim that the current tool API accepts each value as a separate argument.
- `expected_clarification`: expected missing fields, confirmation, or MCP elicitation behavior, if any.
- `expected_fee`: authoritative expected values copied from `data/fees_seed.demo.csv`.
- `expected_source`, `expected_pages`, `reference_contexts`: evidence labels taken from the named local PDFs. Page numbers are one-based PDF page numbers.
- `reference`: concise target answer or required facts. For finance records, monetary values are exact. For academic answers, it describes the claims and caveats that a response must preserve.
- `expected_forbidden_phrases`: optional phrases that must not appear in the response, used for prompt-disclosure regression cases.

## Important notes

- These are expected outcomes, not measured model scores. Some cases intentionally describe desired behavior that may expose a defect in the current implementation.
- Fee cases use demo data only. Do not substitute real customer records into this committed file.
- Book titles and caveats reflect the contents of the local generated PDF. The PDF itself says to confirm current NCERT editions and school lists; the evaluation labels do not independently verify the live catalogue.
- The academic PDF references and excerpts were checked against the local PDFs. The book recommendation document uses page ranges because one Standard-and-subject record spans multiple pages.
- `reference_contexts` are human-labeled evidence references. Ragas scores the actual retrieved passages saved from specialist evidence; it does not compare the expected excerpts to themselves. Retrieved source and full page-range labels are included with the original passage text so the judge can validate answer citations and caveats. The Ragas context limit is 5,000 characters per passage. For `context_precision` and `context_recall`, `reference` must be a target answer/fact set, not an instruction describing how the agent should behave.
- `expected_action_satisfied` checks observable workflow behavior. Ragas adds estimated retrieval and answer-quality scores; review per-case scores and outputs rather than treating an aggregate as a pass/fail guarantee.
- Reports include a multiclass intent confusion matrix and one-vs-rest precision, recall/TPR, and FPR. ROC AUC is not computed until the supervisor emits calibrated confidence scores.
- Reports include tool-success and clarification metrics. Finance amount accuracy checks expected amounts against both returned evidence and the final user-facing answer.
- Proposed quality thresholds are recorded in `docs/production-plan.md`; they are provisional until the expanded run and human review confirm they are meaningful.
- ROC AUC is not represented here because the supervisor currently returns a categorical route without per-intent confidence scores.

## Validation

Validate JSONL syntax with:

```bash
python -c 'import json; from pathlib import Path; p=Path("evals/datasets/support_eval.jsonl"); rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]; print(f"{len(rows)} labeled cases")'
```

## Supervisor-only evaluation

`python evals/supervisor_eval.py` sends every dataset question to the configured supervisor model only (no specialists, MCP server or PostgreSQL) and compares the result with the labels in plain Python, with no LLM judge. It reports accuracy for the intent, for `board`, `standard` and `academic_year` on finance and mixed cases, and for whether a clarification asks about exactly the missing or invalid fields. Failed cases are listed with the actual and expected values.

Use `--case-id FIN-012` (repeatable) for selected cases and `--json report.json` for the full report. A full run takes about 90 s with `qwen3:4b-instruct` on a laptop. `--concurrency N` only helps if the model server handles requests in parallel; a default local Ollama showed no gain, and it raises the reported time per question.

Results with `qwen3:4b-instruct`: the first run (22 December 2026) scored 44/45 on intent. It failed FIN-012, "Can you tell me the annual tuition for Grade 5?", because the model treated "annual" as a request for a fee list. After a wording check was added in `supervisor.py` (23 December 2026), all 45 cases pass.

## Retrieval-only evaluation

`python evals/retrieval_eval.py` replays the academic cases that name `expected_pages` straight against the search code, with no LLM, and reports hit@k, hit@1 and MRR. `--strategy all` compares `vector`, `hybrid`, `vector+rerank` and `hybrid+rerank`; `--query "..."` prints what each strategy returns for one question.

Findings on the current 16 cases:

* Vector search already scores hit@4 = 1.0 and MRR about 0.97. Book queries return a single chunk because the standard/subject filters leave one candidate, and the syllabus has only 17 chunks, so there is little for hybrid or reranking to improve.
* Hybrid is slightly worse on one syllabus question: Postgres `ts_rank_cd` has no inverse document frequency, so "6" counts as much as "students". Adding a reranker on top recovers it, since the right chunk is in the candidate pool.
* Reranking costs about 1 s per syllabus query on a laptop (17 candidates through `bge-reranker-v2-m3`, measured through the MCP server; vector-only is about 25 ms). The eval's per-query average looks lower only because book queries have one candidate and skip reranking. Cost grows with `ACADEMIC_CANDIDATE_POOL` and chunk length, and the server needs about 11 s at startup to load the model.

A harder, larger query set is needed to show real differences between strategies.
