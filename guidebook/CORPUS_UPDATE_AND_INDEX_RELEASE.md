# Updating the full corpus and hybrid index

Status: canonical update procedure for framework component 1, added 2026-11-30.

Use this procedure when new papers arrive, deferred papers qualify, source PDFs are replaced, or accepted metadata/parsing is corrected. The result is a new release of **the full corpus**, searched as one collection. Intake-wave or source-membership labels record provenance; they do not create a second research corpus or require a retrieval activation tag.

This guide complements the [parsing/index policy](PARSING_EMBEDDING_AND_HYBRID_INDEX_POLICY.md) and [metadata contract](METADATA_INGESTION_POLICY.md). Their qualification and gold-authorization rules remain mandatory. Updating repository code or documentation does not authorize ingestion, gold review or production activation.

## 1. Record the starting release and isolate the update

Record the serving corpus version, active manifest and binding hashes, document/passage counts, model identities, code/configuration revisions and endpoint. Preserve the complete old release and its runtime dependencies for rollback. Copying a live Chroma directory is not a consistent snapshot: use a quiesced or deployment-supported consistent snapshot.

Create a separate writable candidate workspace with independent registries, journals, metadata ledgers, reports, Chroma storage, lexical database and manifests. Read the established release as an immutable input. Do not hard-link writable databases or allow candidate settings to resolve into serving directories.

Review every path in the candidate configuration, including metadata overrides/cache/adjudication imports and output paths. `GIIS_FULL_RAG_ROOT` or `--root` alone does not rewrite TOML paths. The production runner's `Layout.write_binding` also emits a historical `root/Pipeline/config/settings_full_rag.toml` path; verify and correct candidate deployment bindings to the configuration actually used before release.

**Build commands are not deployment-neutral.** `production_ingestion.py index/all` writes `Vector_Index/active_index.json`, the lexical symlink and a service binding in its supplied root. `build_indexes` and `build_verified_hybrid_index.py` also write active manifests in configured paths. Run them only against the isolated candidate. A candidate manifest saying `active` does not prove that a serving endpoint has switched.

## 2. Freeze an intake wave and its dispositions

Inventory new resources by freshly verified PDF SHA-256, keeping source path, size, collision-safe name, selection order/seed where applicable, and an immutable selection-manifest digest. Compare against the full accepted registry and prior quarantine/referral ledgers.

| Resource change | Required treatment |
| --- | --- |
| Identical PDF hash | Reuse its qualified record; retain duplicate-location provenance. |
| New PDF hash | Run the complete qualification and parsing workflow. |
| Same filename, different hash | Treat as a new source revision; explicitly record replacement or coexistence. |
| Different hashes, apparent same publication | Reconcile DOI/title/authors/year and edition/version identity; record the decision rather than silently duplicating or discarding it. |
| Previously deferred or quarantined source | Reconsider only under the existing retry/authorization rules; preserve earlier decisions. |
| Withdrawal, replacement or metadata correction | Record the approved disposition, regenerate affected records/chunks, and exclude superseded records from the new selection. |

Maintain an update ledger identifying additions, retained records, corrections, replacements, exclusions and unresolved cases. An empty qualified increment with unchanged accepted content needs no new index. A changed source or correction cannot be hidden behind an earlier accepted journal entry.

## 3. Qualify and parse only the affected resources

Follow source-bound overrides, Crossref DOI/title, OpenAlex DOI/title, then the permitted English Qwen vision route. Quota-deferred records remain backlogged; they are not failed lookups eligible for automatic model substitution. Gold referrals await explicit authorization. Existing gold rejection remains manual-human-review-only.

Promote completed, authorized, source-bound decisions before parsing. Use Docling native extraction with bounded OCR fallback; preserve page/section provenance. Chunk with the Granite tokenizer at the configured 512-token maximum, 64-token overlap and 120-character minimum. Keep failures, referrals and no-usable-chunk records outside the accepted pool.

Reuse unchanged qualified parse artifacts when their source hashes, parser/chunker configuration and provenance remain compatible. Parser, OCR or chunking changes require reprocessing the affected scope; a framework-wide change may require reparsing the entire corpus. Reuse saves work but does not waive current release audits.

The production journal skips previously `accepted` hashes even with `--retry-quarantine`. For an accepted metadata/text correction, prepare fresh affected-source state in the isolated update workspace and regenerate its document and chunk records. Do not edit the serving journal to force a retry.

## 4. Assemble and freeze the complete accepted corpus

Combine the immutable baseline and qualified changes deterministically by source hash and explicit publication/revision decisions. Resolve document/chunk ID collisions and metadata conflicts. Apply approved supersession/removal decisions to both registries; blindly appending a delta retains stale passages.

Freeze the complete accepted document and passage registries, accepted-selection manifest, update ledger, qualification evidence and source hashes. Every passage must have an accepted parent with matching citation metadata and valid page provenance. Every accepted document must have usable passages. Keep all unresolved records in separate retained queues.

The production materializer can emit non-accepted document records while restricting passages to accepted sources; it can also retain journal entries for sources removed from the intake directory. Therefore raw materialized output is not automatically an accepted-only release. Explicitly construct and audit the accepted selection and removal decisions.

Record both file hashes and the content-version algorithm. `production_ingestion.py` hashes chunk-file bytes; `giis_prod.indexing` uses canonical ordered JSON rows via `content_version`. These digests are not interchangeable. Use the chosen builder's actual version consistently in its collection, lexical index and manifests; separately bind document metadata, configuration and implementation changes even when passage text stays the same.

## 5. Build both indexes from that frozen release

Run the pre-index audit against the complete accepted registries. Then build a fresh content-addressed Chroma collection and matching SQLite FTS5 index from exactly the same frozen passages.

| Artifact | Reuse condition |
| --- | --- |
| Source-bound metadata and parse | Unchanged source and compatible qualification/parser/chunker identities. |
| Dense vector | Identical embedding input, model snapshot/revision, tokenizer, preprocessing/pooling, normalization, dimension and distance contract, with verified provenance. |
| Vector for changed embedding input | Re-embed the affected passage. |
| Lexical database | Build the new release from its full frozen registry, including corrections and removals. |
| Active release/binding | Always issue validated candidate bindings for changed artifacts; do not mutate the serving release. |

The shipped builders do **not** implement general cross-release vector copying. By default, a new collection embeds its complete passage set. An operator may use a separately audited compatible-vector reuse builder to avoid re-embedding unchanged text, but must record source vector identity, compatibility evidence and all destination payload/ID checks. A matching model name or a small similarity sample alone is insufficient. If compatibility cannot be established, re-embed the affected scope, including the full corpus for an incompatible model contract.

Equal collection counts alone do not prove equality of IDs, text, metadata or vectors. Never adopt a partial collection based only on count. The generic builder rejects partial collections; the production runner resumes by count/order and needs independent prefix/ID/payload verification before reuse. Otherwise discard the incomplete candidate under operator control and rebuild without altering the old release.

Docling and the embedding model are build-time dependencies. Retrieval must have its compatible query embedder and configured reranker available when the candidate is tested and served; they need not be permanently co-loaded with parsing or metadata vision models. Record actual device/precision choices. Updating RAG does not require decoder fine-tuning.

## 6. Validate the candidate before promotion

Retain a release report with all of these gates:

- Accepted document/passage counts, unique source/document/chunk identities, required metadata/provenance, parent equality, tokenizer limits and valid page ranges.
- Exact ID-set equality across frozen passages, Chroma, SQLite payload rows and FTS rows, plus matching text/metadata payloads. Verify vector dimension, finite values and normalization with a recorded precision-appropriate tolerance.
- SQLite integrity, immutable database/payload digests, release-file hashes, model/configuration/code identities and dense/lexical content-version agreement.
- No accidental runtime dependence on a retired workspace or earlier database; validate paths, permissions and required model artifacts.
- Live retrieval trials against a candidate service: a known retained source, a new/corrected source, an obligation-aware multi-part question, exact passage fetching, and an unsupported question that preserves evidence limitations. Check exclusions against stored IDs as well as search results.
- The complete current client obligation/evidence protocol, including coverage validation; a successful tool call or count audit does not establish scientific entailment.

The generic `CorpusAuditor` supplies useful metadata/count/version checks but does not implement every gate above. Run and retain the additional release checks; do not describe unimplemented checks as automatic. Its canonical-row version check must not be applied unchanged to a byte-hash production manifest.

## 7. Promote, verify and retain rollback

After the candidate passes, obtain the deployment authorization applicable to that installation. Publish a coherent release containing frozen registries, both indexes, audit reports and validated bindings. Use the deployment's supported atomic release pointer, or a controlled service stop/switch/start; do not claim several independent file replacements are one atomic transaction.

A path move can invalidate absolute paths and tree digests. Bind and validate the final published paths before service activation. Keep the prior release intact, ensure no mixed-version queries or stale model/index caches, and reload the service against the complete new binding. Verify the serving corpus version/counts and repeat retained/new-source retrieval, obligation retrieval and exact-passage fetching through the actual client route.

The MCP address and SSH forwarding route can remain unchanged when the same service endpoint switches releases. If the endpoint changes, update client registration, forwarding and research policy together. Record promotion time, old/new identities, live-trial results and rollback instructions. If checks fail, restore the prior complete binding and reload; verify its old identity and retrieval again.

Preserve historical evidence packets, SFT datasets, splits, benchmarks and model releases with their original corpus bindings. Corpus changes do not rewrite them or automatically trigger generation, gold review, training or new evaluation claims. New downstream runs freeze fresh bindings and explicitly review split/leakage implications.

## Existing commands and implementation boundary

Inspect the supported interfaces first:

```bash
python production_ingestion.py --help
python -m giis_prod.metadata_adjudication promote --help
python scripts/build_verified_hybrid_index.py --help
```

For a prepared **isolated** production-layout candidate, where every TOML path has been checked:

```bash
# Set these to the candidate only, never the serving root.
CANDIDATE_ROOT=/absolute/path/to/candidate
CANDIDATE_SETTINGS=/absolute/path/to/candidate-settings.toml

python production_ingestion.py inventory --root "$CANDIDATE_ROOT"
python -m giis_prod.metadata_adjudication promote --settings "$CANDIDATE_SETTINGS"
python production_ingestion.py parse --root "$CANDIDATE_ROOT" --settings "$CANDIDATE_SETTINGS" --selection-manifest /absolute/path/to/frozen-wave.jsonl
python production_ingestion.py materialize --root "$CANDIDATE_ROOT"
```

Use the frozen selection file's SHA-256 fields; retain its digest for resume. The commands above prepare ingestion artifacts, not a complete release. Perform the accepted-only assembly and pre-index gates in sections 4–6 before indexing. Once the candidate's `Parsed_Corpus/chunks.jsonl` and associated report/registries contain the audited complete release, the production builder is:

```bash
python production_ingestion.py index --root "$CANDIDATE_ROOT" --embedding-device cuda --batch-size 128
```

Choose CPU instead when CUDA is unavailable and retain the actual configuration. The V17-specific `build_verified_hybrid_index.py` requires its own compatible settings and expected counts; it is not a drop-in production-layout publisher.

The repository supplies ingestion, metadata promotion and index-building primitives. It does not ship a universal baseline/delta assembler, compatible-vector migration tool, complete release validator or production publisher. Those operator steps must be implemented and audited for the deployment before an end-to-end automated update can be claimed. The [deployment guide](DEPLOYMENT_AND_SYNC.md) describes the existing launcher; its historical publisher is explicitly not portable.

## Current full-corpus deployment and future location

As of 2026-11-30, the full corpus package is at `/home/codeaccounting/Documents/Wildfire_Analysis/Full_RAG_Extended`; `full_rag_extended` remains its technical label. The client registration is `full_rag_spark` at `http://127.0.0.1:18766/mcp`, forwarded to Spark loopback port 8766. These are deployment-specific connection notes, not framework defaults.

The intended future canonical index location is `/home/codeaccounting/Documents/Full_RAG/Vector_Index`. The older index there is preserved pending replacement. That migration is a separate authorized promotion with final-path rebinding, validation and rollback; this documentation update does not perform it or change the current endpoint.
