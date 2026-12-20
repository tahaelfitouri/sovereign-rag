//! `HttpEmbedder` against a local mock server (no credentials, no external network).
#![cfg(feature = "http")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use sovereign_pipeline::{Embedder, HttpEmbedder, HttpEmbedderConfig};

#[derive(Debug, Clone)]
struct Captured {
    /// Raw request head, header names lowercased.
    head: String,
    body: Value,
}

enum Reply {
    Json(u16, Value),
    Raw(u16, &'static str, Vec<(&'static str, &'static str)>),
    Sleep(Duration),
}

struct Mock {
    url: String,
    seen: Arc<Mutex<Vec<Captured>>>,
}

impl Mock {
    /// Serves connections sequentially; `handler(n, request)` picks the reply to request `n`.
    fn spawn(handler: impl Fn(usize, &Captured) -> Reply + Send + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { return };
                let mut r = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    head.push_str(&lower);
                }
                let mut body = vec![0u8; len];
                r.read_exact(&mut body).unwrap();
                let req =
                    Captured { head, body: serde_json::from_slice(&body).unwrap_or(Value::Null) };
                log.lock().unwrap().push(req.clone());
                let (status, ctype, payload, extra) = match handler(n, &req) {
                    Reply::Json(s, v) => (s, "application/json", v.to_string(), vec![]),
                    Reply::Raw(s, b, extra) => (s, "text/plain", b.to_owned(), extra),
                    Reply::Sleep(d) => {
                        std::thread::sleep(d);
                        continue;
                    }
                };
                let mut resp = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    payload.len()
                );
                for (k, v) in extra {
                    resp.push_str(&format!("{k}: {v}\r\n"));
                }
                resp.push_str("\r\n");
                resp.push_str(&payload);
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        Self { url, seen }
    }

    fn requests(&self) -> Vec<Captured> {
        self.seen.lock().unwrap().clone()
    }
}

/// OpenAI-style response for `rows`, listed in reverse to exercise `index` ordering.
fn ok(rows: &[Vec<f64>]) -> Reply {
    let data: Vec<Value> = rows
        .iter()
        .enumerate()
        .rev()
        .map(|(i, v)| json!({"object": "embedding", "index": i, "embedding": v}))
        .collect();
    Reply::Json(200, json!({"object": "list", "data": data, "model": "mock"}))
}

fn cfg(url: &str) -> HttpEmbedderConfig {
    let mut c = HttpEmbedderConfig::new(url, "mock-embed");
    c.connect_timeout = Duration::from_secs(2);
    c.request_timeout = Duration::from_secs(5);
    c.max_retries = 0;
    c
}

fn embed(e: &HttpEmbedder, texts: &[&str]) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0; texts.len() * e.dim()];
    e.embed_batch(texts, &mut out).map(|()| out).map_err(|e| e.0)
}

#[test]
fn valid_response_is_ordered_normalized_and_authenticated() {
    let mock = Mock::spawn(|_, req| {
        let n = req.body["input"].as_array().unwrap().len();
        ok(&(0..n)
            .map(|i| vec![3.0 * (i + 1) as f64, 4.0 * (i + 1) as f64, 0.0])
            .collect::<Vec<_>>())
    });
    let mut c = cfg(&mock.url);
    c.api_key = Some("sk-test-key".into());
    c.dimensions = Some(3);
    let e = HttpEmbedder::with_dim(c, 3).unwrap();
    let v = embed(&e, &["alpha", "beta"]).unwrap();
    for x in v.chunks(3) {
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6, "{x:?}");
    }
    let reqs = mock.requests();
    assert_eq!(reqs.len(), 1);
    assert!(reqs[0].head.starts_with("post /v1/embeddings "), "{}", reqs[0].head);
    assert!(reqs[0].head.contains("authorization: bearer sk-test-key"));
    assert_eq!(
        reqs[0].body,
        json!({"model": "mock-embed", "input": ["alpha", "beta"], "dimensions": 3})
    );
    // Empty batches make no request.
    embed(&e, &[]).unwrap();
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn no_key_no_dimensions_and_probe_discovers_dim() {
    let mock = Mock::spawn(|_, _| ok(&[vec![1.0, 2.0, 3.0, 4.0, 5.0]]));
    let e = HttpEmbedder::connect(cfg(&mock.url)).unwrap();
    assert_eq!(e.dim(), 5);
    assert_eq!(e.fingerprint(), HttpEmbedder::with_dim(cfg(&mock.url), 5).unwrap().fingerprint());
    let reqs = mock.requests();
    assert_eq!(reqs[0].body, json!({"model": "mock-embed", "input": ["dimension probe"]}));
    assert!(!reqs[0].head.contains("authorization"));
}

#[test]
fn rejects_wrong_dimension_and_bad_vectors() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}), "dimension 2, expected 3"),
        (json!({"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]}]}), "zero or non-finite norm"),
        (json!({"data": [{"index": 0}]}), "no vector"),
        (json!({"data": []}), "0 vectors for 1"),
        (json!({"data": [{"index": 0, "embedding": [1, "x", 3]}]}), "malformed"),
        (json!({"error": "nope"}), "malformed"),
    ];
    for (body, want) in cases {
        let b = body.clone();
        let mock = Mock::spawn(move |_, _| Reply::Json(200, b.clone()));
        let e = HttpEmbedder::with_dim(cfg(&mock.url), 3).unwrap();
        let err = embed(&e, &["x"]).unwrap_err();
        assert!(err.contains(want), "{body}: {err}");
    }
    let mock = Mock::spawn(|_, _| Reply::Raw(200, r#"{"data":[{"embedding":[NaN,1,2]}]}"#, vec![]));
    let e = HttpEmbedder::with_dim(cfg(&mock.url), 3).unwrap();
    assert!(embed(&e, &["x"]).unwrap_err().contains("malformed"));
}

#[test]
fn provider_error_is_reported_without_the_key_and_not_retried() {
    let mock = Mock::spawn(|_, _| {
        Reply::Json(401, json!({"error": {"message": "Incorrect API key provided: sk-secret-123"}}))
    });
    let mut c = cfg(&mock.url);
    c.api_key = Some("sk-secret-123".into());
    c.max_retries = 3;
    let e = HttpEmbedder::with_dim(c, 3).unwrap();
    let err = embed(&e, &["x"]).unwrap_err();
    assert!(err.contains("HTTP 401") && err.contains("Incorrect API key"), "{err}");
    assert!(!err.contains("sk-secret-123"), "{err}");
    assert_eq!(mock.requests().len(), 1, "4xx must not be retried");
}

#[test]
fn transient_errors_are_retried() {
    let mock = Mock::spawn(|n, _| match n {
        0 => Reply::Raw(503, "overloaded", vec![]),
        1 => Reply::Raw(429, "slow down", vec![("Retry-After", "0")]),
        _ => ok(&[vec![1.0, 0.0, 0.0]]),
    });
    let mut c = cfg(&mock.url);
    c.max_retries = 2;
    let e = HttpEmbedder::with_dim(c, 3).unwrap();
    assert_eq!(embed(&e, &["x"]).unwrap(), vec![1.0, 0.0, 0.0]);
    assert_eq!(mock.requests().len(), 3);

    let mock = Mock::spawn(|_, _| Reply::Raw(500, "boom", vec![]));
    let mut c = cfg(&mock.url);
    c.max_retries = 1;
    let err = embed(&HttpEmbedder::with_dim(c, 3).unwrap(), &["x"]).unwrap_err();
    assert!(err.contains("HTTP 500: boom") && err.contains("after 2 attempts"), "{err}");
}

#[test]
fn request_timeout() {
    let mock = Mock::spawn(|_, _| Reply::Sleep(Duration::from_secs(3)));
    let mut c = cfg(&mock.url);
    c.request_timeout = Duration::from_millis(300);
    let t = std::time::Instant::now();
    let err = embed(&HttpEmbedder::with_dim(c, 3).unwrap(), &["x"]).unwrap_err();
    assert!(t.elapsed() < Duration::from_secs(2), "timeout not enforced: {:?}", t.elapsed());
    assert!(err.to_lowercase().contains("timeout") || err.contains("timed out"), "{err}");
}

#[test]
fn connection_refused_is_an_error() {
    // Bind then drop to get a port with (almost certainly) no listener.
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let e = HttpEmbedder::with_dim(cfg(&format!("http://127.0.0.1:{port}/v1")), 3).unwrap();
    assert!(embed(&e, &["x"]).unwrap_err().contains("embedding request to"));
}

#[test]
fn redirects_are_not_followed() {
    let mock =
        Mock::spawn(|_, _| Reply::Raw(307, "", vec![("Location", "http://127.0.0.1:1/elsewhere")]));
    let err = embed(&HttpEmbedder::with_dim(cfg(&mock.url), 3).unwrap(), &["x"]).unwrap_err();
    assert!(err.contains("307") || err.to_lowercase().contains("redirect"), "{err}");
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn transport_retries_are_bounded() {
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut c = cfg(&format!("http://127.0.0.1:{port}/v1"));
    c.max_retries = 2;
    let err = embed(&HttpEmbedder::with_dim(c, 3).unwrap(), &["x"]).unwrap_err();
    assert!(err.contains("gave up after 3 attempts"), "{err}");
}

#[test]
fn retry_after_is_honored() {
    let mock = Mock::spawn(|n, _| match n {
        0 => Reply::Raw(429, "slow down", vec![("Retry-After", "1")]),
        _ => ok(&[vec![0.0, 2.0, 0.0]]),
    });
    let mut c = cfg(&mock.url);
    c.max_retries = 1;
    let t = std::time::Instant::now();
    assert_eq!(embed(&HttpEmbedder::with_dim(c, 3).unwrap(), &["x"]).unwrap(), vec![0.0, 1.0, 0.0]);
    // Default backoff for the first retry is 250 ms; waiting >= 1 s proves the header was used.
    // (The 30 s cap is covered by the `retry_delay` unit test.)
    assert!(t.elapsed() >= Duration::from_millis(950), "{:?}", t.elapsed());
    assert_eq!(mock.requests().len(), 2);
}

#[test]
fn configured_dimensions_skip_the_probe() {
    let mock = Mock::spawn(|_, _| ok(&[vec![1.0, 1.0, 1.0, 1.0]]));
    let mut c = cfg(&mock.url);
    c.dimensions = Some(4);
    let e = HttpEmbedder::connect(c).unwrap();
    assert_eq!(e.dim(), 4);
    assert!(mock.requests().is_empty(), "connect() with dimensions must not send a probe");
    embed(&e, &["x"]).unwrap();
    assert_eq!(mock.requests()[0].body["dimensions"], 4);
}

#[test]
fn empty_probe_vector_is_rejected() {
    let mock = Mock::spawn(|_, _| ok(&[vec![]]));
    let err = HttpEmbedder::connect(cfg(&mock.url)).unwrap_err().0;
    assert!(err.contains("0-dimensional probe"), "{err}");
}

#[test]
fn empty_input_is_rejected_before_sending() {
    let mock = Mock::spawn(|_, _| ok(&[vec![1.0, 0.0, 0.0]]));
    let e = HttpEmbedder::with_dim(cfg(&mock.url), 3).unwrap();
    assert!(embed(&e, &["ok", ""]).unwrap_err().contains("input 1 is empty"));
    assert!(mock.requests().is_empty());
}
