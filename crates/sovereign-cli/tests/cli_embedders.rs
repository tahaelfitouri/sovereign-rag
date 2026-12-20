//! End-to-end CLI tests: `ingest` / `query` with the hash and HTTP embedders. The HTTP backend
//! talks to a local mock server that embeds text with `HashEmbedder`, so retrieval is checkable.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use sovereign_pipeline::{Embedder, HashEmbedder};

/// Captured requests: (lowercased request head, JSON body).
type RequestLog = Arc<Mutex<Vec<(String, Value)>>>;

/// Mock OpenAI-compatible server; returns its base URL and the request log.
fn mock_server(dim: usize) -> (String, RequestLog) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&log);
    std::thread::spawn(move || {
        let e = HashEmbedder::new(dim).unwrap();
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut r = BufReader::new(stream.try_clone().unwrap());
            let (mut head, mut len) = (String::new(), 0usize);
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
            let req: Value = serde_json::from_slice(&body).unwrap();
            let texts: Vec<&str> =
                req["input"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
            let mut out = vec![0.0f32; texts.len() * dim];
            e.embed_batch(&texts, &mut out).unwrap();
            let data: Vec<Value> = out
                .chunks(dim)
                .enumerate()
                .map(|(i, v)| json!({"index": i, "embedding": v}))
                .collect();
            let payload = json!({"data": data}).to_string();
            seen.lock().unwrap().push((head, req));
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
        }
    });
    (url, log)
}

fn sovereign(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sovereign"));
    for var in ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
    {
        cmd.env_remove(var);
    }
    cmd.env_remove("SOVEREIGN_EMBED_URL").env_remove("SOVEREIGN_EMBED_MODEL");
    cmd.env("SOVEREIGN_TEST_KEY", "sk-cli-test").args(args).output().unwrap()
}

fn ok(o: &Output) -> String {
    let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success(), "command failed\nstdout:\n{out}\nstderr:\n{err}");
    out.into_owned()
}

fn fail(o: &Output) -> String {
    assert!(!o.status.success(), "command unexpectedly succeeded");
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn corpus(dir: &Path) {
    std::fs::write(
        dir.join("ring.md"),
        "# Ring buffers\n\nA lock-free single-producer single-consumer ring buffer uses atomic head and tail indices.\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("cake.md"),
        "# Baking\n\nA chocolate cake recipe with strawberries, butter, sugar and cocoa.\n",
    )
    .unwrap();
}

fn top_hit(query_stdout: &str) -> &str {
    query_stdout.lines().find(|l| l.trim_start().starts_with("1.")).expect("no results")
}

#[test]
fn http_ingest_and_query_enforce_model_consistency() {
    let tmp = tempfile::tempdir().unwrap();
    let docs = tmp.path().join("docs");
    std::fs::create_dir(&docs).unwrap();
    corpus(&docs);
    let store = tmp.path().join("store");
    let store = store.to_str().unwrap();
    let (url, log) = mock_server(64);
    let http =
        ["--embedder", "http", "--embed-url", &url, "--embed-api-key-env", "SOVEREIGN_TEST_KEY"];

    let mut args = vec!["ingest", docs.to_str().unwrap(), "-i", store, "--no-sync"];
    args.extend(http);
    args.extend(["--embed-model", "mock-a"]);
    let out = ok(&sovereign(&args));
    assert!(out.contains("openai-compatible:mock-a (64d)"), "{out}");
    {
        let log = log.lock().unwrap();
        assert_eq!(log[0].1["input"], json!(["dimension probe"]), "first request is the probe");
        assert!(log.iter().all(
            |(h, b)| h.contains("authorization: bearer sk-cli-test") && b["model"] == "mock-a"
        ));
        let sent: String = log.iter().map(|(_, b)| b["input"].to_string()).collect();
        assert!(sent.contains("chocolate cake") && sent.contains("lock-free"));
    }

    let mut q = vec!["query", "chocolate", "cake", "-i", store, "-k", "1"];
    q.extend(http);
    let mut good = q.clone();
    good.extend(["--embed-model", "mock-a"]);
    let out = ok(&sovereign(&good));
    assert!(top_hit(&out).contains("cake.md"), "{out}");

    let before = log.lock().unwrap().len();
    let mut wrong_model = q.clone();
    wrong_model.extend(["--embed-model", "mock-b"]);
    let err = fail(&sovereign(&wrong_model));
    assert!(err.contains("embedder mismatch"), "{err}");
    let mut wrong_dims = good.clone();
    wrong_dims.extend(["--embed-dimensions", "64"]);
    assert!(fail(&sovereign(&wrong_dims)).contains("embedder mismatch"));
    let err = fail(&sovereign(&["query", "cake", "-i", store]));
    assert!(err.contains("embedder mismatch"), "{err}");
    assert_eq!(log.lock().unwrap().len(), before, "mismatched queries must not reach the endpoint");
}

#[test]
fn hash_workflow_is_unchanged_and_never_touches_the_network() {
    let tmp = tempfile::tempdir().unwrap();
    corpus(tmp.path());
    let store = tmp.path().join(".store");
    let store = store.to_str().unwrap();
    let (url, log) = mock_server(384);

    let out = ok(&sovereign(&["ingest", tmp.path().to_str().unwrap(), "-i", store, "--no-sync"]));
    assert!(out.contains("hash-embedder-v1 (384d)"), "{out}");
    let info = ok(&sovereign(&["info", "-i", store]));
    assert!(info.contains("19ef65a0f8864079"), "0.1.0 hash fingerprint changed:\n{info}");
    let out = ok(&sovereign(&["query", "lock-free", "ring", "buffer", "-i", store, "-k", "1"]));
    assert!(top_hit(&out).contains("ring.md"), "{out}");

    // An HTTP query against a hash store is refused before any text is sent.
    let err = fail(&sovereign(&[
        "query",
        "x",
        "-i",
        store,
        "--embedder",
        "http",
        "--embed-url",
        &url,
        "--embed-model",
        "m",
    ]));
    assert!(err.contains("built with `--embedder hash`"), "{err}");
    assert!(fail(&sovereign(&["query", "x", "-i", store, "--embedder", "http"]))
        .contains("no default endpoint"));
    assert!(log.lock().unwrap().is_empty());
}

#[test]
fn help_documents_embedding_options() {
    for cmd in ["ingest", "query"] {
        let out = ok(&sovereign(&[cmd, "--help"]));
        for flag in [
            "--embedder",
            "--embed-url",
            "--embed-model",
            "--embed-api-key-env",
            "--embed-dimensions",
            "--embed-timeout",
        ] {
            assert!(out.contains(flag), "`{cmd} --help` lacks {flag}");
        }
    }
}
