# Changelog

## 0.2.0 — unreleased

### Added
- `HttpEmbedder` (`sovereign-pipeline`, cargo feature `http`): an OpenAI-compatible
  `POST {base_url}/embeddings` client with configurable base URL, model, optional `dimensions`,
  API key from an environment variable, connect/request timeouts and bounded retries on
  transient failures. It validates vector count, `index` ordering, dimensionality and
  finiteness, L2-normalizes vectors and rejects zero vectors. Redirects are refused. The API
  key is redacted from `Debug` output and errors.
- CLI: `--embedder hash|http` on `ingest` and `query`, plus `--embed-url`, `--embed-model`,
  `--embed-api-key-env`, `--embed-dimensions`, `--embed-connect-timeout`, `--embed-timeout` and
  `--embed-retries`. URL and model can also come from `SOVEREIGN_EMBED_URL` and
  `SOVEREIGN_EMBED_MODEL`.
- The HTTP embedder fingerprint covers the normalized base URL, model, output dimension and the
  `dimensions` request flag. `query` reports a mismatch (with a hint when the store was built by
  the hash embedder) before sending any text.

- Loopback endpoints (`localhost`, `127.0.0.0/8`, `::1`) bypass `ALL_PROXY`/`HTTPS_PROXY`/
  `HTTP_PROXY`. Remote endpoints keep using the environment proxy and `NO_PROXY`.
- An API key is refused for remote `http://` endpoints. It is allowed over `https://`, or over
  `http://` to a loopback host.
- Empty query text, and empty library inputs, are rejected before any request is made.

### Changed
- `ingest --dim` is now optional. Without it, `ingest` reuses an existing store's dimension (so
  appending to an HTTP-backed store sends no probe). For a new store, `hash` defaults to 384 and
  `http` uses `--embed-dimensions` or one probe request.
- `query` reports configurations that cannot match the store (for example `--embedder hash` on a
  store with fewer than 8 dimensions, or a different `--embed-dimensions`) as an embedder
  mismatch.
- With `--embedder http`, the default number of embedding workers is capped at 4.

### Compatibility
- Segment and manifest formats are unchanged. v0.1.0 stores open and query as before.
- The `HashEmbedder` fingerprint is unchanged and pinned by a test.
- New dependencies, only with the `http` feature: `ureq` 3 (rustls/aws-lc-rs, webpki roots),
  `serde`, `serde_json`.
