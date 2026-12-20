//! OpenAI-compatible HTTP embedding backend (cargo feature `http`).
//!
//! [`HttpEmbedder`] calls `POST {base_url}/embeddings` with the request body
//! `{"model": ..., "input": [...], "dimensions": N?}` and reads `data[*].embedding` from the
//! response. That shape is served by OpenAI and by many self-hosted servers (vLLM, llama.cpp's
//! server, Ollama's `/v1`, LiteLLM, ...).
//!
//! Safety properties:
//! * **No implicit endpoint.** There is no default URL: documents are only ever sent to the
//!   `base_url` the caller configures. Redirects are refused, so a server cannot forward document
//!   text (or the API key) to another host.
//! * **Loopback stays local.** For `localhost`, `127.0.0.0/8` and `::1` endpoints, proxy
//!   environment variables (`ALL_PROXY`, `HTTPS_PROXY`, `HTTP_PROXY`) are ignored, so a local
//!   model server is never reached through (or impersonated by) a proxy. Remote endpoints use
//!   the environment proxy exactly as `ureq` reads it (`NO_PROXY` honored); the proxy settings
//!   are read once, when the embedder is built.
//! * **No plaintext credentials.** An API key is refused for a non-loopback `http://` endpoint.
//! * **Strict validation.** Vector count, `index` permutation, dimensionality and finiteness are
//!   checked; vectors are L2-normalized (the CLI's stores use the cosine metric) and all-zero
//!   vectors are rejected.
//! * **Secrets stay out of errors.** The API key is never formatted (`Debug` redacts it) and any
//!   echo of it in a provider error message is replaced by `[redacted]`.
//! * **Fingerprinting.** The fingerprint covers backend version, normalized base URL, model,
//!   output dimension and whether `dimensions` is requested, so a store built with one model
//!   cannot be queried with another.

use std::fmt;
use std::net::IpAddr;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::embed::{hash_bytes, EmbedError, Embedder};

/// Largest output dimension accepted (well above any current embedding model).
pub const MAX_HTTP_DIM: usize = 65_536;

/// Cap on a response body (a 2048 × 3072 float batch is ~130 MB of JSON; batches are far smaller
/// in practice, so this only guards against runaway servers).
const MAX_RESPONSE_BYTES: u64 = 256 * 1024 * 1024;

/// Upper bound on any single retry wait, including a server-advised `Retry-After`.
const MAX_RETRY_WAIT: Duration = Duration::from_secs(30);

/// Configuration of an [`HttpEmbedder`].
#[derive(Clone)]
pub struct HttpEmbedderConfig {
    /// API base URL, e.g. `https://api.openai.com/v1` or `http://localhost:8000/v1`. The client
    /// posts to `{base_url}/embeddings`. Must be `http://` or `https://`, without credentials,
    /// query string or fragment. `http://` with an API key is only accepted for loopback hosts.
    pub base_url: String,
    /// Model identifier sent as `model`.
    pub model: String,
    /// Bearer token sent as `Authorization: Bearer ...`, if any. Resolve it from the environment;
    /// never hard-code it.
    pub api_key: Option<String>,
    /// Requested output dimension, sent as `dimensions` (only supported by some models, e.g.
    /// OpenAI `text-embedding-3-*`). `None` uses the model's native dimension.
    pub dimensions: Option<usize>,
    /// TCP/TLS connect timeout.
    pub connect_timeout: Duration,
    /// Whole-request timeout (connect + send + receive), per attempt.
    pub request_timeout: Duration,
    /// Retries after a transient failure (timeouts, connection errors, HTTP 408/429/5xx).
    pub max_retries: u32,
}

impl HttpEmbedderConfig {
    /// Creates a configuration with default timeouts (10 s connect, 120 s request) and 2 retries.
    #[must_use]
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: None,
            dimensions: None,
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(120),
            max_retries: 2,
        }
    }
}

impl fmt::Debug for HttpEmbedderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpEmbedderConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("dimensions", &self.dimensions)
            .field("connect_timeout", &self.connect_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

/// OpenAI-compatible HTTP embedder. See the [module docs](self).
pub struct HttpEmbedder {
    cfg: HttpEmbedderConfig,
    endpoint: String,
    name: String,
    dim: usize,
    fingerprint: u64,
    loopback: bool,
    agent: ureq::Agent,
}

impl fmt::Debug for HttpEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpEmbedder")
            .field("cfg", &self.cfg)
            .field("dim", &self.dim)
            .field("loopback", &self.loopback)
            .field("fingerprint", &format_args!("{:016x}", self.fingerprint))
            .finish_non_exhaustive()
    }
}

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    input: &'a [&'a str],
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

#[derive(Deserialize)]
struct Response {
    data: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    #[serde(default)]
    embedding: Option<Vec<f64>>,
    #[serde(default)]
    index: Option<usize>,
}

fn normalize_base_url(raw: &str) -> Result<String, EmbedError> {
    let url = raw.trim().trim_end_matches('/');
    let rest =
        url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).ok_or_else(|| {
            EmbedError(format!("embedding URL `{url}` must start with http:// or https://"))
        })?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err(EmbedError(format!("embedding URL `{url}` has no host")));
    }
    if authority.contains('@') {
        // Never echo the URL here: it contains credentials.
        return Err(EmbedError(
            "embedding URL must not contain credentials; pass the API key via its environment variable"
                .into(),
        ));
    }
    if url.contains(['?', '#']) {
        return Err(EmbedError(format!("embedding URL `{url}` must not have a query or fragment")));
    }
    Ok(url.to_owned())
}

/// Host of a URL already accepted by [`normalize_base_url`] (port and IPv6 brackets removed).
fn url_host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split('/').next().unwrap_or("");
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.rsplit_once(':').map_or(authority, |(h, _)| h)
}

/// `localhost`, `127.0.0.0/8`, `::1` and IPv4-mapped loopback. Other names (even ones that
/// happen to resolve to loopback) are treated as remote. In particular the fully-qualified
/// `localhost.` is remote: hosts files typically map only `localhost`, so the trailing-dot form
/// is resolved through DNS and may point anywhere.
fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v| v.is_loopback())
        }
        Err(_) => false,
    }
}

/// Wait before retry number `attempt + 1`: the server's `Retry-After` if given, else exponential
/// backoff from 250 ms; never more than [`MAX_RETRY_WAIT`].
fn retry_delay(attempt: u32, retry_after: Option<Duration>) -> Duration {
    retry_after.unwrap_or(Duration::from_millis(250u64 << attempt.min(4))).min(MAX_RETRY_WAIT)
}

/// Truncates `s` to at most `max` chars (on a char boundary).
fn truncate(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_owned(),
    }
}

enum Failure {
    /// Worth retrying (timeout, connection failure, 408/429/5xx); optional server-advised delay.
    Transient(EmbedError, Option<Duration>),
    Fatal(EmbedError),
}

impl HttpEmbedder {
    /// Creates an embedder whose output dimension is known in advance. Performs no network I/O.
    ///
    /// # Errors
    /// Invalid configuration, or `dim` contradicting `cfg.dimensions`.
    pub fn with_dim(cfg: HttpEmbedderConfig, dim: usize) -> Result<Self, EmbedError> {
        if let Some(d) = cfg.dimensions {
            if d != dim {
                return Err(EmbedError(format!(
                    "requested dimensions={d} but expected output dimension is {dim}"
                )));
            }
        }
        Self::build(cfg, dim)
    }

    /// Creates an embedder, determining the output dimension from `cfg.dimensions` or, if that
    /// is unset, by embedding the fixed string `"dimension probe"` once. No document text is
    /// sent by this call.
    ///
    /// # Errors
    /// Invalid configuration or a failed probe request.
    pub fn connect(cfg: HttpEmbedderConfig) -> Result<Self, EmbedError> {
        if let Some(d) = cfg.dimensions {
            return Self::build(cfg, d);
        }
        // Build with a placeholder dimension, then learn the real one from the probe.
        let mut e = Self::build(cfg, 1)?;
        let rows = e.request(&["dimension probe"])?;
        let dim = rows.first().map_or(0, Vec::len);
        if !(1..=MAX_HTTP_DIM).contains(&dim) {
            return Err(EmbedError(format!(
                "embedding endpoint returned a {dim}-dimensional probe vector"
            )));
        }
        e.dim = dim;
        e.fingerprint = Self::compute_fingerprint(&e.endpoint, &e.cfg.model, dim, e.cfg.dimensions);
        Ok(e)
    }

    fn build(mut cfg: HttpEmbedderConfig, dim: usize) -> Result<Self, EmbedError> {
        cfg.base_url = normalize_base_url(&cfg.base_url)?;
        cfg.model = cfg.model.trim().to_owned();
        if cfg.model.is_empty() {
            return Err(EmbedError("embedding model name must not be empty".into()));
        }
        if !(1..=MAX_HTTP_DIM).contains(&dim) {
            return Err(EmbedError(format!(
                "embedding dimension {dim} is out of range 1..={MAX_HTTP_DIM}"
            )));
        }
        if cfg.api_key.as_deref().is_some_and(str::is_empty) {
            cfg.api_key = None;
        }
        let host = url_host(&cfg.base_url);
        let loopback = is_loopback_host(host);
        if cfg.api_key.is_some() && cfg.base_url.starts_with("http://") && !loopback {
            return Err(EmbedError(format!(
                "refusing to send an API key over plain HTTP to non-loopback host `{host}`; \
                 use https:// or unset the API key"
            )));
        }
        // `config_builder()` snapshots the proxy environment (ureq's `Proxy::try_from_env`) once,
        // here; nothing is re-read per request.
        let mut builder = ureq::Agent::config_builder()
            .timeout_connect(Some(cfg.connect_timeout))
            .timeout_global(Some(cfg.request_timeout))
            .http_status_as_error(false)
            .max_redirects(0)
            .user_agent(concat!("sovereign-rag/", env!("CARGO_PKG_VERSION")));
        if loopback {
            // ureq applies ALL_PROXY/HTTPS_PROXY/HTTP_PROXY to every scheme and has no implicit
            // loopback bypass: without this, `localhost` would be resolved by the proxy.
            builder = builder.proxy(None);
        }
        let agent: ureq::Agent = builder.build().into();
        let endpoint = format!("{}/embeddings", cfg.base_url);
        let fingerprint = Self::compute_fingerprint(&endpoint, &cfg.model, dim, cfg.dimensions);
        let name = format!("openai-compatible:{}", cfg.model);
        Ok(Self { cfg, endpoint, name, dim, fingerprint, loopback, agent })
    }

    fn compute_fingerprint(endpoint: &str, model: &str, dim: usize, req: Option<usize>) -> u64 {
        // Length-prefixed fields: unambiguous, independent of separators appearing in values.
        let mut buf = Vec::with_capacity(64 + endpoint.len() + model.len());
        for field in [endpoint.as_bytes(), model.as_bytes()] {
            buf.extend_from_slice(&(field.len() as u64).to_le_bytes());
            buf.extend_from_slice(field);
        }
        buf.extend_from_slice(&(dim as u64).to_le_bytes());
        buf.extend_from_slice(&req.map_or(0u64, |d| d as u64 + 1).to_le_bytes());
        hash_bytes(&buf, hash_bytes(b"openai-compatible-embeddings-v1", 0))
    }

    /// The resolved configuration (URL normalized; the API key is redacted by `Debug`).
    #[must_use]
    pub fn config(&self) -> &HttpEmbedderConfig {
        &self.cfg
    }

    /// The full endpoint URL documents are sent to.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Whether the endpoint is a loopback host (and therefore bypasses environment proxies).
    #[must_use]
    pub fn is_loopback(&self) -> bool {
        self.loopback
    }

    fn redact(&self, msg: &str) -> String {
        match self.cfg.api_key.as_deref() {
            Some(k) if k.len() >= 4 => msg.replace(k, "[redacted]"),
            _ => msg.to_owned(),
        }
    }

    /// Sends one request (with retries) and returns validated, ordered, *unnormalized* rows.
    fn request(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let mut attempt = 0u32;
        loop {
            match self.attempt(texts) {
                Ok(rows) => return Ok(rows),
                Err(Failure::Transient(e, retry_after)) if attempt < self.cfg.max_retries => {
                    let wait = retry_delay(attempt, retry_after);
                    tracing::warn!(attempt = attempt + 1, ?wait, error = %e, "retrying embedding request");
                    std::thread::sleep(wait);
                    attempt += 1;
                }
                Err(Failure::Transient(e, _)) => {
                    let n = attempt + 1;
                    return Err(EmbedError(format!(
                        "{e} (gave up after {n} attempt{})",
                        if n == 1 { "" } else { "s" }
                    )));
                }
                Err(Failure::Fatal(e)) => return Err(e),
            }
        }
    }

    fn attempt(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Failure> {
        let body = serde_json::to_vec(&Request {
            model: &self.cfg.model,
            input: texts,
            dimensions: self.cfg.dimensions,
        })
        .map_err(|e| Failure::Fatal(EmbedError(format!("encoding embedding request: {e}"))))?;

        let mut req = self.agent.post(&self.endpoint).header("Content-Type", "application/json");
        if let Some(key) = &self.cfg.api_key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }
        let mut resp = req.send(&body[..]).map_err(|e| self.transport_failure(&e))?;

        let status = resp.status().as_u16();
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs);
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(MAX_RESPONSE_BYTES)
            .read_to_vec()
            .map_err(|e| self.transport_failure(&e))?;

        if !(200..300).contains(&status) {
            let e = EmbedError(format!(
                "embedding endpoint {} returned HTTP {status}: {}",
                self.endpoint,
                self.provider_message(&bytes)
            ));
            return Err(if matches!(status, 408 | 429 | 500..=599) {
                Failure::Transient(e, retry_after)
            } else {
                Failure::Fatal(e)
            });
        }
        self.parse(&bytes, texts.len()).map_err(Failure::Fatal)
    }

    fn transport_failure(&self, e: &ureq::Error) -> Failure {
        let err =
            EmbedError(self.redact(&format!("embedding request to {} failed: {e}", self.endpoint)));
        match e {
            ureq::Error::Timeout(_)
            | ureq::Error::Io(_)
            | ureq::Error::HostNotFound
            | ureq::Error::ConnectionFailed => Failure::Transient(err, None),
            _ => Failure::Fatal(err),
        }
    }

    /// Extracts `error.message` (OpenAI style) or a truncated raw body.
    fn provider_message(&self, body: &[u8]) -> String {
        let text = String::from_utf8_lossy(body);
        let msg = serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .and_then(|v| {
                let e = v.get("error")?;
                e.get("message").and_then(|m| m.as_str()).or_else(|| e.as_str()).map(str::to_owned)
            })
            .unwrap_or_else(|| text.trim().to_owned());
        let msg = if msg.is_empty() { "(empty body)".to_owned() } else { msg };
        truncate(&self.redact(&msg), 300)
    }

    fn parse(&self, body: &[u8], n: usize) -> Result<Vec<Vec<f32>>, EmbedError> {
        let resp: Response = serde_json::from_slice(body).map_err(|e| {
            EmbedError(format!("malformed embedding response from {}: {e}", self.endpoint))
        })?;
        if resp.data.len() != n {
            return Err(EmbedError(format!(
                "embedding endpoint returned {} vectors for {n} inputs",
                resp.data.len()
            )));
        }
        // Order by `index` when every item has one (it must be a permutation of 0..n);
        // otherwise the response order is the input order.
        let all_indexed = resp.data.iter().all(|it| it.index.is_some());
        if !all_indexed && resp.data.iter().any(|it| it.index.is_some()) {
            return Err(EmbedError(
                "embedding response mixes items with and without `index`".into(),
            ));
        }
        let mut rows: Vec<Option<Vec<f32>>> = vec![None; n];
        for (pos, item) in resp.data.into_iter().enumerate() {
            let slot = if all_indexed { item.index.unwrap_or(pos) } else { pos };
            if slot >= n || rows[slot].is_some() {
                return Err(EmbedError(format!(
                    "embedding response has invalid or duplicate index {slot} for {n} inputs"
                )));
            }
            let raw = item.embedding.ok_or_else(|| {
                EmbedError(format!("embedding response item {slot} has no vector"))
            })?;
            let mut row = Vec::with_capacity(raw.len());
            for (j, x) in raw.into_iter().enumerate() {
                let y = x as f32;
                if !y.is_finite() {
                    return Err(EmbedError(format!(
                        "embedding {slot} has a non-finite value at position {j}"
                    )));
                }
                row.push(y);
            }
            rows[slot] = Some(row);
        }
        Ok(rows.into_iter().map(|r| r.unwrap_or_default()).collect())
    }
}

impl Embedder for HttpEmbedder {
    fn name(&self) -> &str {
        &self.name
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    fn embed_batch(&self, texts: &[&str], out: &mut [f32]) -> Result<(), EmbedError> {
        if out.len() != texts.len() * self.dim {
            return Err(EmbedError(format!(
                "output buffer has {} floats, expected {}",
                out.len(),
                texts.len() * self.dim
            )));
        }
        if texts.is_empty() {
            return Ok(());
        }
        if let Some(i) = texts.iter().position(|t| t.is_empty()) {
            // OpenAI-compatible APIs reject empty inputs; fail before sending anything.
            return Err(EmbedError(format!("input {i} is empty; nothing to embed")));
        }
        let rows = self.request(texts)?;
        let k = sovereign_core::kernels();
        for (i, (row, dst)) in rows.iter().zip(out.chunks_exact_mut(self.dim)).enumerate() {
            if row.len() != self.dim {
                return Err(EmbedError(format!(
                    "embedding {i} has dimension {}, expected {} (model `{}`)",
                    row.len(),
                    self.dim,
                    self.cfg.model
                )));
            }
            dst.copy_from_slice(row);
            k.normalize(dst).map_err(|_| {
                EmbedError(format!("embedding {i} has zero or non-finite norm; cannot normalize"))
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emb(url: &str, model: &str, dim: usize, req: Option<usize>) -> HttpEmbedder {
        let mut c = HttpEmbedderConfig::new(url, model);
        c.dimensions = req;
        HttpEmbedder::with_dim(c, dim).unwrap()
    }

    #[test]
    fn url_validation() {
        assert_eq!(normalize_base_url(" http://h:1/v1/ ").unwrap(), "http://h:1/v1");
        for bad in
            ["ftp://h", "h/v1", "http://", "https://u:p@h/v1", "http://h/v1?x=1", "http://h#f"]
        {
            assert!(normalize_base_url(bad).is_err(), "{bad}");
        }
        let e = normalize_base_url("https://user:secret@h/v1").unwrap_err();
        assert!(!e.0.contains("secret"));
    }

    #[test]
    fn fingerprint_is_stable_and_discriminating() {
        let a = emb("http://localhost:8000/v1", "m", 768, None);
        assert_eq!(a.fingerprint(), emb("http://localhost:8000/v1/", "m", 768, None).fingerprint());
        // Pinned: changing the fingerprint scheme orphans every existing HTTP-backed store.
        assert_eq!(a.fingerprint(), 0x0f5f_441d_91dc_f252, "got {:016x}", a.fingerprint());
        for other in [
            emb("http://localhost:8001/v1", "m", 768, None),
            emb("http://localhost:8000/v1", "m2", 768, None),
            emb("http://localhost:8000/v1", "m", 512, None),
            emb("http://localhost:8000/v1", "m", 768, Some(768)),
        ] {
            assert_ne!(a.fingerprint(), other.fingerprint(), "{other:?}");
        }
    }

    #[test]
    fn loopback_detection() {
        for (url, host, lo) in [
            ("http://localhost:11434/v1", "localhost", true),
            ("http://LOCALHOST/v1", "LOCALHOST", true),
            ("http://localhost.:11434/v1", "localhost.", false),
            ("http://LOCALHOST./v1", "LOCALHOST.", false),
            ("http://127.0.0.1/v1", "127.0.0.1", true),
            ("http://127.8.9.10:80", "127.8.9.10", true),
            ("http://[::1]:8000/v1", "::1", true),
            ("http://[::ffff:127.0.0.1]/v1", "::ffff:127.0.0.1", true),
            ("https://api.openai.com/v1", "api.openai.com", false),
            ("http://localhost.evil.com/v1", "localhost.evil.com", false),
            ("http://10.0.0.1:8000", "10.0.0.1", false),
            ("http://[2001:db8::1]/v1", "2001:db8::1", false),
        ] {
            assert_eq!(url_host(url), host, "{url}");
            assert_eq!(is_loopback_host(host), lo, "{url}");
        }
    }

    #[test]
    fn api_key_requires_https_or_loopback() {
        let key = |url: &str| {
            let mut c = HttpEmbedderConfig::new(url, "m");
            c.api_key = Some("sk-plaintext-check".into());
            HttpEmbedder::with_dim(c, 8)
        };
        let err = key("http://embeddings.example.com/v1").unwrap_err().0;
        assert!(err.contains("plain HTTP") && !err.contains("sk-plaintext-check"), "{err}");
        assert!(key("http://10.1.2.3:8000/v1").is_err());
        // Regression: `localhost.` is DNS-resolved, so it gets no loopback exceptions.
        let err = key("http://localhost.:8000/v1").unwrap_err().0;
        assert!(err.contains("plain HTTP") && err.contains("`localhost.`"), "{err}");
        assert!(key("https://localhost.:8000/v1").is_ok());
        assert!(!emb("http://localhost.:8000/v1", "m", 8, None).is_loopback());
        for ok in [
            "https://embeddings.example.com/v1",
            "http://localhost:8000/v1",
            "http://127.0.0.1/v1",
            "http://[::1]:1/v1",
        ] {
            assert!(key(ok).is_ok(), "{ok}");
        }
        // Without a key, remote plain HTTP is allowed (user's explicit choice of endpoint).
        assert!(HttpEmbedder::with_dim(HttpEmbedderConfig::new("http://example.com/v1", "m"), 8)
            .is_ok());
        assert!(emb("http://localhost:1/v1", "m", 8, None).is_loopback());
        assert!(!emb("https://example.com/v1", "m", 8, None).is_loopback());
    }

    #[test]
    fn retry_delay_backoff_and_cap() {
        assert_eq!(retry_delay(0, None), Duration::from_millis(250));
        assert_eq!(retry_delay(2, None), Duration::from_secs(1));
        assert_eq!(retry_delay(30, None), Duration::from_secs(4));
        assert_eq!(retry_delay(0, Some(Duration::from_secs(7))), Duration::from_secs(7));
        assert_eq!(retry_delay(0, Some(Duration::from_secs(3600))), MAX_RETRY_WAIT);
        assert_eq!(retry_delay(0, Some(Duration::ZERO)), Duration::ZERO);
    }

    #[test]
    fn config_checks_and_redaction() {
        let mut c = HttpEmbedderConfig::new("https://h/v1", "m");
        c.dimensions = Some(256);
        assert!(HttpEmbedder::with_dim(c.clone(), 512).is_err());
        assert!(HttpEmbedder::with_dim(HttpEmbedderConfig::new("http://h/v1", " "), 8).is_err());
        assert!(HttpEmbedder::with_dim(HttpEmbedderConfig::new("http://h/v1", "m"), 0).is_err());
        c.api_key = Some("sk-supersecret".into());
        let e = HttpEmbedder::with_dim(c, 256).unwrap();
        assert!(!format!("{e:?}").contains("supersecret"));
        assert_eq!(e.redact("bad key sk-supersecret"), "bad key [redacted]");
    }

    #[test]
    fn parse_orders_and_validates() {
        let e = emb("http://h/v1", "m", 2, None);
        let ok = br#"{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,0]}]}"#;
        assert_eq!(e.parse(ok, 2).unwrap(), vec![vec![1.0, 0.0], vec![3.0, 4.0]]);
        let no_index = br#"{"data":[{"embedding":[1,2]},{"embedding":[3,4]}]}"#;
        assert_eq!(e.parse(no_index, 2).unwrap()[1], vec![3.0, 4.0]);
        for (bad, why) in [
            (&br#"{"data":[{"embedding":[1,2]}]}"#[..], "vectors for 2"),
            (
                br#"{"data":[{"index":0,"embedding":[1,2]},{"index":0,"embedding":[1,2]}]}"#,
                "duplicate",
            ),
            (
                br#"{"data":[{"index":0,"embedding":[1,2]},{"index":5,"embedding":[1,2]}]}"#,
                "invalid",
            ),
            (br#"{"data":[{"index":0,"embedding":[1,2]},{"embedding":[1,2]}]}"#, "mixes"),
            (br#"{"data":[{"index":0},{"index":1,"embedding":[1,2]}]}"#, "no vector"),
            (br#"{"data":[{"embedding":null},{"embedding":[1,2]}]}"#, "no vector"),
            (br#"{"data":[{"embedding":[1e300,2]},{"embedding":[1,2]}]}"#, "non-finite"),
            (br#"{"data":[{"embedding":"AAAA"},{"embedding":[1,2]}]}"#, "malformed"),
            (br#"{"object":"list"}"#, "malformed"),
            (b"not json", "malformed"),
        ] {
            let err = e.parse(bad, 2).unwrap_err().0;
            assert!(err.contains(why), "{err} (expected `{why}`)");
        }
    }
}
