# Release check — unified-fl-backend

This repository has one **project-specific** test set, derived from its own
declared goal. Measurement principles are global (`mcp-eval-platform` →
`release_gate/principles.json`, sha256 `c8ee0966213c14f77108edd0d9af781268477bfc296c910701666c02cbb22edb`); the questions are not shared.

```
TestSet_i = f(Goal_i, DeclaredContract_i, Version_i)
```

| Field | Value |
|---|---|
| Goal anchor | `README.md` — `Federated Semantic Infrastructure — a self-contained Rust runtime for privacy-preserving, semantically-aware federated a` |
| Frozen on | 2026-12-01 |
| Goal SHA-256 | `c4349c1805cc88e41d2e9cdbdd32c3a4fb0064ab816590e211dd65bdc33e9c82` |
| Test set | `test_cases/release/unified-fl-backend.items.json` (19 items, STRICT) |
| Test-set SHA-256 | `4844138a2ab5813dc278eae8271647c54324aa5cd1a67dc99e1ab1e730b79b9e` |
| Item classes | author_independent, boundary, happy_path, negative, safety |
| Risks covered | as_built_drift, credential_exposure, declared_capability_gap, missing_required, numeric_claim_drift, oversize_input |
| Holdout | 1 items, excluded from scoring |
| Seed | 20261201 |

## Recompute

```bash
python release_check.py --verify
```

The verifier reads both JSON files, recomputes the test-set hash, checks the
shared principles hash, replays three times for idempotence and runs three
negative controls (shared question bank, tampered hash, injected grade).
A tampered manifest must come back `VETOED`.

## Honest boundaries

* These are **static contract assertions** with STRICT reference outputs taken
  from this snapshot. They are **not** executed behavioural tests and do not
  judge semantics, safety or product quality.
* Runtime execution, workflow traces, effort, human blind review and a
  side-effect sandbox are **disclosed blanks** in `RELEASE_CHECK.json`.
  The strongest gate decision available is therefore
  `NO_VETO_FOUND_PROVISIONAL`, never a certification.
* No grade, no rank, no combined score, no cross-project comparison and no
  question-similarity check. `comparability` is `NOT_APPLICABLE`.
* 0 model calls, 0 network requests, 0 database writes, no wall-clock value.

Applicability: **executable** — declared goal plus locatable as-built contract
