# Named Entity Recognition + Linking API

A Flask REST API that chains **Named Entity Recognition (NER)**, **Named Entity Linking (NEL)**, and optional **negation/uncertainty detection** into a single inference pipeline for clinical text. Designed for integration with CogStack/NiFi pipelines. Output follows the DT4H CDM v2 schema.

---

## Table of Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Validation](#validation)
   - [1. Download models](#1-download-models)
   - [2. Pre-flight pipeline check](#2-pre-flight-pipeline-check)
5. [Running the Server](#running-the-server)
6. [API Reference](#api-reference)
   - [GET /](#get-)
   - [POST /process_bulk](#post-process_bulk)
   - [POST /sync_models](#post-sync_models)
7. [Response Schema](#response-schema)
8. [Examples](#examples)
9. [Batch Processing (`run_nerl.py`)](#batch-processing-run_nerlpy)
10. [Docker](#docker)
11. [Architecture](#architecture)

---

## Requirements

- Python 3.10+
- A CUDA-capable GPU is strongly recommended. CPU-only mode works but is significantly slower for biencoder inference and vector DB construction.

---

## Installation

```bash
pip install uv
uv sync
```

---

## Configuration

All model and resource paths are managed through a **registry YAML file**. The path to this file is set in `app/config.py`:

```python
# app/config.py
REGISTRY_PATH = "app/model_manager/registry.yaml"
RESOURCES_PATH = "app/resources"
```

Only `default_registry.yaml` is committed — `registry.yaml` is gitignored, since it
gets rewritten with local paths as models are downloaded. Create it before the
first run:

```bash
cp app/model_manager/default_registry.yaml app/model_manager/registry.yaml
```

If it is missing, `LocalResolver` logs an error and falls back to an empty
registry, which presents as "no entity types registered" for every language
rather than as a hard failure.

### Registry structure

The registry maps languages and entity types to local model paths and gazetteer files. Below is a complete example for Spanish (`es`) with disease and symptom entities:

```yaml
ner:
  es:
    disease:
      repo_id: BSC-NLP4BIA/DT4H_XLM-R_stl_multilingual_disease
      local_path: null   # will be populated after first download
    symptom:
      repo_id: BSC-NLP4BIA/DT4H_XLM-R_stl_multilingual_symptom
      local_path: null
    negation:
      repo_id: BSC-NLP4BIA/negation-tagger
      local_path: null

nel:
  es:
    repo_id: ICB-UMA/ClinLinker-KB-P
    local_path: null

gazetteers:
  es:
    disease: /absolute/path/to/distemist_gazetteer.tsv
    symptom: /absolute/path/to/symptemist_gazetteer.tsv

crosswalks:   # shared by every language
  icd10: /absolute/path/to/snomed_to_icd10.parquet
  icd10pcs: /absolute/path/to/snomed_to_icd10pcs.parquet
  icd9: /absolute/path/to/snomed_to_icd9.parquet

vectorized_dbs:
  es:
    disease: null   # built by 'python -m app.model_manager'
    symptom: null
```

**Key points:**

- **NER models** are per entity type. Multiple languages can share the same model (e.g. a multilingual model registered under `en`, `nl`, and `sv`). When several registry entries share the same `repo_id`, the model is downloaded once and the path is reused across all of them.
- **NEL model** is shared across all entity types within a language. Again, one `repo_id` used by multiple languages is downloaded only once.
- **Disk layout** for auto-derived paths (i.e. when `local_path` is `null`):
  - NER: `{RESOURCES_PATH}/local_models/ner_models/{entity}/{model_name}/`
  - NEL: `{RESOURCES_PATH}/local_models/nel_models/{model_name}/`
  - Vector DBs: `{RESOURCES_PATH}/vectorized_dbs/{lang}/{entity}_{nel_model_name}.faiss`
    (each with a sibling `.faiss.manifest.json`)
- **Gazetteers** must be placed manually. Each must be a TSV file with at minimum a `term` column and a `code` column. Setting a gazetteer entry to `null` is safe — the model manager and pipeline pre-flight check will skip it rather than crash. Requests for an entity with a missing or unconfigured gazetteer will fail with a clear error listing all absent resources.
- **Crosswalks** map linked SNOMED CT codes to ICD-10 (disorders, symptoms), ICD-10-PCS (procedures) and ICD-9 (fallback for both). Each is a Parquet file with `source_code` and `target_code` columns. They are required for linking: a pipeline missing one its entity types need refuses to start. Medications need no entry — their ATC codes are read from the drug gazetteer's own `SAB`/`SAB_code` columns.
- **Vector databases** are built from the gazetteer + NEL model by `python -m app.model_manager`, **not** on demand at request time: a pipeline whose index is missing refuses to start rather than building one mid-request. Once built, the path is written back to the registry so subsequent startups skip the build step. To force a rebuild, set the relevant entry to `null` in the registry and rerun the model manager.
- If a model already exists locally (e.g. pre-downloaded or manually placed), set `local_path` directly and leave `repo_id: null` — no download will be attempted.
- Swapping the NEL model produces a new vector DB filename automatically, triggering a rebuild.

### Device selection

The API detects CUDA availability at startup and sets the device accordingly. No manual configuration is needed.

---

## Validation

### 1. Download models

Run the model manager to download all NER/NEL models listed in the registry (those with `repo_id` set and `local_path: null`) and validate any configured gazetteers. Entries with `null` paths (e.g. unconfigured gazetteers or missing `repo_id`) are skipped with a warning rather than aborting.

```bash
uv run python -m app.model_manager
```

### 2. Pre-flight pipeline check

After downloading models, run the standalone validation script to verify end-to-end pipeline correctness (GPU strongly preferred for this step). It builds nothing — step 1 must have produced the vector DBs already:

```bash
uv run test_init.py
```

If any required resource is absent — NER/NEL model not downloaded, gazetteer not configured, or vector DB not built — the script fails with a single `RuntimeError` listing **all** missing items at once so you can resolve them in one pass:

```
RuntimeError: Cannot start pipeline — 3 resource(s) unavailable:
  • NER es/disease: not downloaded — run 'python -m app.model_manager'
  • NEL es: not downloaded — run 'python -m app.model_manager'
  • Vector DB es/disease: not built — run 'uv run python -m app.model_manager'
```

The same pre-flight check runs whenever a pipeline is first instantiated at inference time.

---

## Running the Server

```bash
uv run flask run --host=0.0.0.0 --port=5000
```

The health endpoint confirms the service is up:

```bash
curl http://localhost:5000/
# → OK
```

---

## API Reference

### `GET /`

Health check. Returns `200 OK` with body `OK`.

---

### `POST /process_bulk`

Annotate a batch of clinical texts. Designed for CogStack/NiFi: inference parameters come from URL query params (flowfile attributes) and the payload follows the CogStack envelope format.

#### Query parameters

| Param | Required | Description |
|---|---|---|
| `language` | yes | Language code (e.g. `"es"`). |
| `entities` | yes | Comma-separated entity types (e.g. `"disease,symptom"`). Must match registry entries. |
| `negation` | no | `"true"` or `"false"` (default `"false"`). Enable negation/uncertainty detection. Requires a `negation` NER model in the registry for the given language. |

#### Request body

```json
{
  "content": [
    {
      "id":     "<document identifier>",
      "text":   "<clinical text>",
      "footer": {
        "patient_id":    "...",
        "admission_id":  "...",
        "text_path":     "...",
        "..."
      }
    }
  ]
}
```

- `text` is required per item. All other item fields (`id`, `footer`) are optional.
- `footer` fields are passed through to the CDM v2 `record_metadata` object. Fields not declared in `RecordMetadata` are silently ignored.

#### Response

Array of DT4H CDM v2 objects, one per input item (see [Response Schema](#response-schema)).

---

### `POST /sync_models`

Download pending resources from the registry and clear the pipeline cache. Call this after editing `registry.yaml` to add new models (setting `local_path: null`).

Requests block until all downloads and vector DB builds complete — this may take several minutes for large models. Concurrent calls are rejected with `409`.

#### Response

| HTTP | `status` | Meaning |
|---|---|---|
| `200` | `no_op` | Nothing pending; registry already complete |
| `200` | `done` | All pending resources downloaded; pipeline cache cleared |
| `206` | `partial_error` | Some resources failed; cache NOT cleared (existing pipelines keep serving) |
| `409` | `already_running` | Another sync is in progress |
| `500` | `error` | Unexpected exception |

Response body (all non-409 cases):

```json
{
  "status": "done",
  "started_at": "2026-05-15T10:00:00+00:00",
  "finished_at": "2026-05-15T10:07:32+00:00",
  "pending_before": [
    {"resource": "ner", "lang": "es", "task": "disease", "repo_id": "BSC-NLP4BIA/..."}
  ],
  "completed": [ ... ],
  "errors": [],
  "cache_cleared": true
}
```

#### Example

```bash
curl -X POST http://localhost:5000/sync_models
```

---

## Response Schema

Each result object follows the DT4H CDM (`NlpResponse`) structure. Fields not
produced by the pipeline are emitted as `null` rather than omitted:

```json
{
  "nlp_output": {
    "record_metadata": {
      "clinical_site_id":                 "SITE-1",
      "patient_id":                       "P1",
      "admission_id":                     "A1",
      "record_id":                        42,
      "deidentified":                     "yes",
      "deidentification_pipeline_name":   "deid",
      "deidentification_pipeline_version":"2.1",
      "text":                             "<original input text>",
      "nlp_processing_date":              "2026-05-08T18:13:39.693+02:00",
      "nlp_processing_pipeline_name":     "Dt4hFormatter",
      "nlp_processing_pipeline_version":  "1.0",
      "...":                              "remaining CDM metadata fields"
    },
    "annotations": [
      {
        "concept_class":                               "symptom",
        "start_offset":                                18,
        "end_offset":                                  24,
        "concept_mention_string":                      "fiebre",
        "concept_confidence":                          0.9999,
        "negation":                                    "no",
        "negation_confidence":                         0.0,
        "dt4h_concept_identifier":                     "64882008",
        "nel_component_type":                          "transformer",
        "nel_component_version":                       "1.2",
        "controlled_vocabulary_namespace":             "SNOMED CT",
        "controlled_vocabulary_version":               "2026",
        "controlled_vocabulary_concept_identifier":    "64882008",
        "controlled_vocabulary_concept_official_term": "fiebre",
        "controlled_vocabulary_source":                "original",
        "...":                                         "remaining CDM annotation fields"
      },
      {
        "concept_class":                               "symptom",
        "start_offset":                                18,
        "end_offset":                                  24,
        "concept_mention_string":                      "fiebre",
        "concept_confidence":                          0.9999,
        "dt4h_concept_identifier":                     "64882008",
        "controlled_vocabulary_namespace":             "ICD10",
        "controlled_vocabulary_concept_identifier":    "R50.9",
        "controlled_vocabulary_concept_official_term": null,
        "controlled_vocabulary_source":                "original",
        "...":                                         "every other field as in the row above"
      }
    ],
    "processing_success": true
  },
  "nlp_service_info": {
    "service_app_name":  "DT4H NLP Processor",
    "service_language":  "en",
    "service_version":   "1.0",
    "service_model":     "Dt4hFormatter"
  }
}
```

Notes on specific fields:

- **`concept_confidence`** is the **entity-linking** confidence — how sure the
  pipeline is that the mention maps to the emitted code. The CDM has one
  confidence slot per annotation, so the NER extraction score has nowhere to go
  and is not serialised.
- **`negation`** is `null` when the negation model was not run, and `"yes"` /
  `"no"` only for entities that were actually assessed. An unassessed entity is
  never reported as `"no"`.
- **`concept_class`** is the NER model's own label mapped onto the CDM
  vocabulary — `"symptom"`, `"disorder/disease"`, `"procedure"`,
  `"medication"`, `"cardiology entity"`, `"other"` — by `CONCEPT_CLASS_MAP`,
  which covers the English and Spanish checkpoint labels and the registry's own
  entity names. A label the table does not know is passed through unchanged and
  logs a warning, so an unmapped checkpoint stays visible.
- **`nel_component_type`** follows the retrieval method that produced the code:
  `"transformer"` for the bi-encoder or a cross-encoder reranker,
  `"lexical similarity"` for `exact`, `tfidf` and `bm25`. In a fused run it is
  the method that ranked the winning code best — the same one whose score is
  reported as `concept_confidence`.
- **One annotation per code.** A linked mention is reported under its
  gazetteer code (`"SNOMED CT"`, or `"UMLS"` for `medication`) and, when a
  crosswalk has an equivalent, once more per mapped code: `"ICD10"` for
  disorders and symptoms, `"ICD10PCS"` for procedures, falling back to `"ICD9"`
  when neither has a match, and `"ATC"` for medications. Parent codes listed
  beside their children are dropped. Mapped rows repeat the mention, its
  `concept_confidence` and negation, and have no official term.
- **`dt4h_concept_identifier`** is the gazetteer code on *every* row of a
  mention, so the rows of one mention can be grouped back together.
- **`controlled_vocabulary_source`** is the provenance of the terms:
  `"original"`, except SNOMED CT gazetteers outside Spanish and English, which
  were `"machine translation"`. Mapped codes are always `"original"`.
- `controlled_vocabulary_version` and `nel_component_version` are fixed values
  (`"2026"` and `"1.2"`).
- All of the fields above that describe a code are populated only when a NEL
  stage ran **and** that mention was linked. In `run_nerl.py` that means
  `--nel`; without it they are `null`, and an unlinked mention in a `--nel` run
  is `null` too.

---

## Examples

Start the server before running any of the examples below:

```bash
uv run flask run --host=0.0.0.0 --port=5000
```

### Health check

```bash
curl http://localhost:5000/
```

### Single text

```bash
curl -X POST "http://localhost:5000/process_bulk?language=es&entities=disease,symptom&negation=false" \
  -H 'Content-Type: application/json' \
  -d '{
    "content": [
      {
        "id": "doc1",
        "text": "El paciente presenta fiebre alta y tos persistente.",
        "footer": {
          "patient_id":   "P1",
          "admission_id": "A1",
          "text_path":    "/data/doc1.txt"
        }
      }
    ]
  }' | python3 -m json.tool
```

### Bulk texts

```bash
curl -X POST "http://localhost:5000/process_bulk?language=es&entities=disease,symptom&negation=false" \
  -H 'Content-Type: application/json' \
  -d '{
    "content": [
      {
        "id": "doc1",
        "text": "El paciente presenta fiebre alta y tos persistente.",
        "footer": {"patient_id": "P1", "admission_id": "A1", "text_path": "/data/doc1.txt"}
      },
      {
        "id": "doc2",
        "text": "Dolor abdominal agudo. No presenta náuseas.",
        "footer": {"patient_id": "P2", "admission_id": "A2", "text_path": "/data/doc2.txt"}
      }
    ]
  }' | python3 -m json.tool
```

### With negation detection

```bash
curl -X POST "http://localhost:5000/process_bulk?language=es&entities=disease,symptom&negation=true" \
  -H 'Content-Type: application/json' \
  -d '{
    "content": [
      {
        "id": "doc1",
        "text": "El paciente no presenta fiebre ni tos.",
        "footer": {"patient_id": "P1", "admission_id": "A1", "text_path": "/data/doc1.txt"}
      }
    ]
  }' | python3 -m json.tool
```

Entities in a negated context will have `"negation": "yes"` and a non-zero `negation_confidence`.

---

## Batch Processing (`run_nerl.py`)

`run_nerl.py` annotates CDM JSON documents straight from the filesystem. It does
**not** go through the API — it imports the pipeline directly. By default it runs
**NER only**; `--nel` adds entity linking.

```bash
uv run run_nerl.py                                  # all languages under data/
uv run run_nerl.py -l es en                         # only these languages
uv run run_nerl.py -e disease symptom               # only these entity types
uv run run_nerl.py -i /path/to/input -o /path/out   # custom directories
uv run run_nerl.py --nel                            # NER + entity linking
uv run run_nerl.py --nel exact tfidf                # …with chosen NEL methods
```

### `--nel`

Without the flag, annotations carry only the span and its NER score. With it,
each one also carries a gazetteer `code`, the canonical `term` and a
`nel_score`, produced by the same `BiencoderPipeline` the API uses (negation
off — that stage is available over HTTP only).

Mapped codes come with it, with no extra flag: whenever a mention is linked, its
code is also looked up in the registry's `crosswalks` (SNOMED CT → ICD-10 /
ICD-10-PCS, falling back to ICD-9) or, for medications, in the gazetteer's own
ATC rows, and every match is reported as an extra row. This happens for every
retrieval method below. See "One annotation per code" in the output notes.

#### Choosing the retrieval method

`--nel` optionally takes the method(s) to link with. A bare `--nel` is the dense
bi-encoder, which is what it has always meant:

| Method | How it matches | Needs on disk |
|---|---|---|
| `dense` *(default)* | bi-encoder embeddings, nearest neighbour in the FAISS index | NEL encoder + built vector DB |
| `exact` | equality on the normalised surface form | gazetteer only |
| `tfidf` | character n-gram TF-IDF — tolerates typos and inflection | gazetteer only |
| `bm25` | sparse BM25 over the gazetteer terms | gazetteer only |

```bash
uv run run_nerl.py --nel                 # dense
uv run run_nerl.py --nel exact           # exact match alone, no vector DB needed
uv run run_nerl.py --nel dense tfidf     # both, combined by rank fusion
```

Naming more than one method fuses them with reciprocal rank fusion. The reported
`nel_score` is then the similarity from whichever method ranked the winning code
best — never the fusion score, which is a positional artefact that says nothing
about match quality.

> **Any method set other than the default changes which codes are emitted**, and
> this repository has no evaluation harness to measure that. Validate a new
> combination against a labelled set before trusting its output. The script logs
> a warning whenever the methods are not the default.

The three lexical methods share one sparse index, built automatically on first
use from the gazetteer — there is no setup step for them. `dense` is the only
method needing the NEL encoder and a prebuilt vector DB:

```bash
uv run python -m app.model_manager
```

If anything a chosen method needs is missing, the script names each item and
skips that language, leaving the rest of the run intact:

```
[es] NEL model not downloaded — run 'uv run python -m app.model_manager'.
[es] 'symptom' vector DB not built — run 'uv run python -m app.model_manager' to build it.
[es] 2 NEL resource(s) unavailable — skip.
```

A run that does not use `dense` is never gated on the encoder or the vector DB;
only the gazetteers and the crosswalks have to be in place.

Editing a gazetteer after its index was built invalidates the index; that
surfaces at load time and is fixed by rerunning `python -m app.model_manager`.
The lexical index rebuilds itself in the same situation, without prompting.

### Input layout

One subdirectory per language, named by language code. The directory name
selects the models, so it is authoritative.

```
data/
└── es/
    ├── doc1.json          # text inline
    ├── doc2.json          # text empty …
    └── doc2.txt           # … so it is read from here
```

Input files use the same CDM schema the script emits, with `annotations` left to
be filled in. Only `nlp_output.record_metadata` is read — any `annotations`,
`processing_success` or `nlp_service_info` present in the input are ignored.

```json
{
  "nlp_output": {
    "record_metadata": {
      "clinical_site_id":                  "SITE-1",
      "patient_id":                        "P1",
      "admission_id":                      "A1",
      "record_id":                         42,
      "deidentified":                      "yes",
      "deidentification_pipeline_name":    "deid",
      "deidentification_pipeline_version": "2.1",
      "report_language":                   "es",
      "text":                              ""
    }
  }
}
```

**Text resolution.** If `record_metadata.text` is non-blank it is used as-is.
Otherwise the script reads the sibling `.txt` file — `doc2.json` pairs with
`doc2.txt` in the same directory. Inline text always wins when both exist.

**Mandatory metadata.** These seven fields are required; a document missing any
of them is rejected:

`clinical_site_id`, `patient_id`, `admission_id`, `record_id`, `deidentified`,
`deidentification_pipeline_name`, `deidentification_pipeline_version`

**Rejection.** A document is rejected — the reason is logged, the document is
skipped and counted, and the run continues with the rest of the batch — when:

| Condition | Example message |
|---|---|
| Malformed JSON | `malformed JSON (Expecting property name…)` |
| Missing mandatory field | `invalid CDM metadata — …record_id: Field required` |
| Language mismatch | `report_language is 'ca' but the file is in the 'es' directory` |
| No text anywhere | `'text' is empty and no sibling doc2.txt exists` |
| Empty sidecar | `sibling doc2.txt is empty` |

`report_language` is only checked when present; the language directory always
wins on model selection.

A run ends with a tally, e.g. `All languages processed — 48 document(s)
annotated, 2 rejected.`

### Output layout

```
results/
└── es/
    ├── raw/doc1.ann          # TSV: label, start, end, span
    ├── formatted/doc1.json   # full CDM document
    └── es.tsv                # every annotation, sorted by filename then offset
```

Under `--nel` the flat files gain the linking columns — `code`, `term`,
`namespace` on the `.ann` rows, and `code`, `term`, `nel_score`, `namespace` on
the `.tsv` — and a mention gets one row per code it is reported under, as in
the CDM JSON. They are absent
rather than blank without the flag, so an empty code is never mistaken for an
unlinked mention when the linking stage simply never ran. The CDM JSON has the
fields either way, `null` when NER ran alone. Which method produced a code is
not recorded in any of the three outputs.

> **Note:** plain `.txt` input directories are no longer supported. Earlier
> versions globbed `data/{lang}/*.txt` directly; `.txt` files are now read only
> as the sidecar of a CDM JSON document.

---

## Docker

```bash
docker compose up
```

Or for a clean rebuild:

```bash
docker compose down
docker compose build --no-cache
docker compose up
```

The default port is `5000` and can be changed in `docker-compose.yml`.

### Container log size

Docker's default log driver never rotates, so on a long-running host the
container logs (NiFi and Elasticsearch especially) can grow to tens of GB.
The `nerl-api` service caps its own logs in `docker-compose.yml`. To fix every
container on the host:

```bash
sudo bash deploy/fix_docker_logs.sh             # do the fix
sudo bash deploy/fix_docker_logs.sh --dry-run   # optional: only show what it would do
```

It archives the current logs (gzipped, in `/var/log/docker-log-archive`), empties
them, sets rotation + compression in `/etc/docker/daemon.json` (5 × 50 MB per
container, previous file backed up), restarts Docker and recreates the
containers. The stack is down for the restart, and archiving a large log takes a
while beforehand, during which everything keeps running. Containers not started
by compose are listed at the end for recreating by hand.

---

## Architecture

```
POST /process_bulk?language=es&entities=disease,symptom&negation=false
      │
      ▼
 Query param parsing (language, entities, negation)
 Body parsing ({content: [{id, text, footer}]})
      │
      ▼
 Pipeline instantiation
 (biencoder × lang × entities × negation → module-level cache → LocalResolver → model paths)
 (built once per unique parameter combination; reused on subsequent requests)
      │
      ▼
 NER  — HuggingFace token-classification model (v2 encoder)
  │        sentence splitting + max-length chunking
  │        → list of {start, end, span, ner_class, ner_score}
  │
  ▼
 NEL  — biencoder (SentenceTransformer query embedding)
  │        → cosine similarity over pre-built vector DB
  │        → adds {code, term, nel_score} to each annotation
  │
  ▼
 Crosswalks — SNOMED CT → ICD-10 / ICD-10-PCS / ICD-9, UMLS → ATC
  │        → adds codes: [gazetteer code, mapped codes...] to each linked annotation
  │
  ▼
 Negation (optional, negation=true only)
  │        dedicated NER model produces NEG/NSCO/UNC/USCO spans
  │        → overlap detection adds {is_negated, is_uncertain, ...}
  │
  ▼
 Post-processing
        merge contiguous same-class entities, deduplicate, sort by offset
      │
      ▼
 Dt4hFormatter.serialize()
        renames fields to CDM v2 names, validates via Pydantic
        wraps into NlpResponse {nlp_output, nlp_service_info}
      │
      ▼
 JSON array response (one NlpResponse per input item)
```

### Key files

| Path | Role |
|---|---|
| `app/__init__.py` | Flask app, endpoints, pipeline cache |
| `app/config.py` | Registry and resource base paths |
| `app/src/pipelines.py` | All pipeline implementations |
| `app/src/format/dt4h.py` | DT4H CDM v2 formatter |
| `app/src/format/data_structures.py` | Pydantic models for CDM v2 schema |
| `app/model_manager/resolver.py` | Single source of truth for resource paths |
| `app/model_manager/registry.yaml` | Model and gazetteer path registry |
| `test_init.py` | Pre-flight pipeline validation |

---

## License

MIT
