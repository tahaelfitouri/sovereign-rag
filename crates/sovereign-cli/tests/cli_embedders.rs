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
        // HashEmbedder needs >= 8 dims; smaller mocks use a prefix with a non-zero first value.
        let hd = dim.max(8);
        let e = HashEmbedder::new(hd).unwrap();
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
            let mut out = vec![0.0f32; texts.len() * hd];
            e.embed_batch(&texts, &mut out).unwrap();
            let data: Vec<Value> = out
                .chunks(hd)
                .enumerate()
                .map(|(i, v)| {
                    let mut v = v[..dim].to_vec();
                    if dim < 8 {
                        v[0] = 1.0 + v[0].abs();
                    }
                    json!({"index": i, "embedding": v})
                })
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

const PROXY_VARS: [&str; 6] =
    ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"];

/// Runs the CLI in a child process with a controlled environment (no in-process `set_var`, so
/// tests cannot race on the environment). `proxy` sets every proxy variable and clears NO_PROXY.
fn sovereign_with_proxy(args: &[&str], proxy: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_sovereign"));
    for var in PROXY_VARS.into_iter().chain(["NO_PROXY", "no_proxy"]) {
        cmd.env_remove(var);
    }
    if let Some(p) = proxy {
        for var in PROXY_VARS {
            cmd.env(var, p);
        }
    }
    cmd.env_remove("SOVEREIGN_EMBED_URL").env_remove("SOVEREIGN_EMBED_MODEL");
    cmd.env("SOVEREIGN_TEST_KEY", "sk-cli-test").args(args).output().unwrap()
}

fn sovereign(args: &[&str]) -> Output {
    sovereign_with_proxy(args, None)
}

/// A "proxy" that records the first request line of every connection and hangs up.
fn fake_proxy() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&log);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { return };
            let mut line = String::new();
            let _ = BufReader::new(stream).read_line(&mut line);
            seen.lock().unwrap().push(line);
        }
    });
    (url, log)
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

#[test]
fn loopback_endpoints_bypass_env_proxies() {
    let (proxy, proxy_log) = fake_proxy();
    let (url, log) = mock_server(64);
    let port = url.trim_start_matches("http://127.0.0.1:").trim_end_matches("/v1").to_owned();
    for host in ["127.0.0.1", "localhost"] {
        let tmp = tempfile::tempdir().unwrap();
        corpus(tmp.path());
        let store = tmp.path().join("store");
        let endpoint = format!("http://{host}:{port}/v1");
        let out = sovereign_with_proxy(
            &[
                "ingest",
                tmp.path().to_str().unwrap(),
                "-i",
                store.to_str().unwrap(),
                "--no-sync",
                "--embedder",
                "http",
                "--embed-url",
                &endpoint,
                "--embed-model",
                "m",
                "--embed-api-key-env",
                "SOVEREIGN_TEST_KEY",
                "--embed-retries",
                "0",
            ],
            Some(&proxy),
        );
        ok(&out);
    }
    assert!(proxy_log.lock().unwrap().is_empty(), "loopback traffic hit the proxy");
    let log = log.lock().unwrap();
    assert!(
        !log.is_empty() && log.iter().all(|(h, _)| h.contains("authorization: bearer sk-cli-test"))
    );
}

#[test]
fn remote_endpoints_keep_env_proxy_and_refuse_plaintext_keys() {
    let (proxy, proxy_log) = fake_proxy();
    let tmp = tempfile::tempdir().unwrap();
    corpus(tmp.path());
    let store = tmp.path().join("store");
    let base = [
        "ingest",
        tmp.path().to_str().unwrap(),
        "-i",
        store.to_str().unwrap(),
        "--no-sync",
        "--embedder",
        "http",
        "--embed-url",
        "http://embeddings.invalid/v1",
        "--embed-model",
        "m",
        "--embed-retries",
        "0",
        "--embed-timeout",
        "5",
    ];

    // With an API key, a remote plain-HTTP endpoint is refused before any connection.
    let mut with_key = base.to_vec();
    with_key.extend(["--embed-api-key-env", "SOVEREIGN_TEST_KEY"]);
    let err = fail(&sovereign_with_proxy(&with_key, Some(&proxy)));
    assert!(err.contains("plain HTTP") && !err.contains("sk-cli-test"), "{err}");
    assert!(proxy_log.lock().unwrap().is_empty());

    // Without a key the request is allowed and, as before, goes through the environment proxy.
    let mut no_key = base.to_vec();
    no_key.extend(["--embed-api-key-env", "SOVEREIGN_TEST_UNSET_KEY_VAR"]);
    fail(&sovereign_with_proxy(&no_key, Some(&proxy)));
    let seen = proxy_log.lock().unwrap();
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(seen[0].contains("embeddings.invalid"), "{seen:?}");
}

#[test]
fn existing_store_dimension_is_reused_without_probing() {
    let tmp = tempfile::tempdir().unwrap();
    let docs = tmp.path().join("docs");
    std::fs::create_dir(&docs).unwrap();
    corpus(&docs);
    let store = tmp.path().join("store");
    let (url, log) = mock_server(64);
    let ingest = |model: &str| {
        sovereign(&[
            "ingest",
            docs.to_str().unwrap(),
            "-i",
            store.to_str().unwrap(),
            "--no-sync",
            "--no-dedup",
            "--embedder",
            "http",
            "--embed-url",
            &url,
            "--embed-model",
            model,
        ])
    };
    let probes = || {
        log.lock().unwrap().iter().filter(|(_, b)| b["input"] == json!(["dimension probe"])).count()
    };
    ok(&ingest("m"));
    assert_eq!(probes(), 1);
    ok(&ingest("m"));
    assert_eq!(probes(), 1, "appending to an existing store must not probe");

    // A different model is rejected by the store before any request (no probe, no documents).
    let before = log.lock().unwrap().len();
    let err = fail(&ingest("other"));
    assert!(err.contains("fingerprint"), "{err}");
    assert_eq!(log.lock().unwrap().len(), before);
}

#[test]
fn small_dimension_store_reports_mismatch_and_empty_queries_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    corpus(tmp.path());
    let store = tmp.path().join("store");
    let store = store.to_str().unwrap();
    let (url, log) = mock_server(4);
    let http = ["--embedder", "http", "--embed-url", &url, "--embed-model", "tiny"];
    let mut ingest = vec!["ingest", tmp.path().to_str().unwrap(), "-i", store, "--no-sync"];
    ingest.extend(http);
    ok(&sovereign(&ingest));
    let before = log.lock().unwrap().len();

    let err = fail(&sovereign(&["query", "cake", "-i", store]));
    assert!(err.contains("embedder mismatch") && err.contains("minimum 8"), "{err}");

    let mut dims = vec!["query", "cake", "-i", store, "--embed-dimensions", "5"];
    dims.extend(http);
    assert!(fail(&sovereign(&dims)).contains("embedder mismatch"));

    let mut empty = vec!["query", "  ", "-i", store];
    empty.extend(http);
    assert!(fail(&sovereign(&empty)).contains("query text is empty"));
    assert_eq!(log.lock().unwrap().len(), before, "refused queries must not reach the endpoint");

    let mut good = vec!["query", "cake", "-i", store];
    good.extend(http);
    ok(&sovereign(&good));
}

#[test]
fn trailing_dot_localhost_gets_no_loopback_exceptions() {
    // `localhost.` is resolved through DNS (hosts files map only `localhost`), so it must be
    // treated like any remote host: environment proxy applies, no plaintext API key.
    let (proxy, proxy_log) = fake_proxy();
    let tmp = tempfile::tempdir().unwrap();
    corpus(tmp.path());
    let store = tmp.path().join("store");
    let base = [
        "ingest",
        tmp.path().to_str().unwrap(),
        "-i",
        store.to_str().unwrap(),
        "--no-sync",
        "--embedder",
        "http",
        "--embed-url",
        "http://localhost.:9/v1",
        "--embed-model",
        "m",
        "--embed-retries",
        "0",
        "--embed-timeout",
        "5",
    ];

    let mut with_key = base.to_vec();
    with_key.extend(["--embed-api-key-env", "SOVEREIGN_TEST_KEY"]);
    let err = fail(&sovereign_with_proxy(&with_key, Some(&proxy)));
    assert!(err.contains("plain HTTP") && err.contains("`localhost.`"), "{err}");
    assert!(proxy_log.lock().unwrap().is_empty());

    let mut no_key = base.to_vec();
    no_key.extend(["--embed-api-key-env", "SOVEREIGN_TEST_UNSET_KEY_VAR"]);
    fail(&sovereign_with_proxy(&no_key, Some(&proxy)));
    let seen = proxy_log.lock().unwrap();
    assert_eq!(seen.len(), 1, "`localhost.` must not bypass the proxy: {seen:?}");
    assert!(seen[0].contains("localhost.:9"), "{seen:?}");
}
