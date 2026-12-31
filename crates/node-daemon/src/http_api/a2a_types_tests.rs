//! TDD tests for A2A v1.0 (`H-02`) protocol types, `A2A-Version` negotiation,
//! `HTTP+JSON` & `JSONRPC` bindings, tenant isolation, `google.rpc.Status`, and `H-03` receipts.

use super::super::tests::test_state;
use super::super::{build_http_router, HttpApiState};
use super::*;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use protocol::signing::receipt::verify_inference_receipt;
use serde_json::{json, Value};

async fn spawn_test_server(state: HttpApiState) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_http_router(state);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

fn is_valid_uuid_v4(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return false;
            }
        } else if !matches!(b, b'0'..=b'9' | b'a'..=b'f') {
            return false;
        }
    }
    bytes[14] == b'4' && matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
}

#[test]
fn uuid_v4_format_and_uniqueness() {
    let a = generate_uuid_v4().expect("uuid v4 a");
    let b = generate_uuid_v4().expect("uuid v4 b");
    assert!(is_valid_uuid_v4(&a), "invalid uuid v4: {a}");
    assert!(is_valid_uuid_v4(&b), "invalid uuid v4: {b}");
    assert_ne!(a, b);
}

#[test]
fn screaming_snake_case_enums_and_unified_part_serde() {
    assert_eq!(
        serde_json::to_string(&A2aV1TaskState::Submitted).unwrap(),
        "\"TASK_STATE_SUBMITTED\""
    );
    assert_eq!(
        serde_json::to_string(&A2aV1TaskState::Working).unwrap(),
        "\"TASK_STATE_WORKING\""
    );
    assert_eq!(
        serde_json::to_string(&A2aV1TaskState::Completed).unwrap(),
        "\"TASK_STATE_COMPLETED\""
    );
    assert_eq!(
        serde_json::to_string(&A2aV1TaskState::Failed).unwrap(),
        "\"TASK_STATE_FAILED\""
    );
    assert_eq!(
        serde_json::to_string(&A2aRole::User).unwrap(),
        "\"ROLE_USER\""
    );
    assert_eq!(
        serde_json::to_string(&A2aRole::Agent).unwrap(),
        "\"ROLE_AGENT\""
    );

    let part = A2aPart {
        text: Some("hello".to_string()),
        raw: None,
        url: None,
        data: Some(json!({ "k": 1 })),
        media_type: Some("application/json".to_string()),
        filename: Some("out.json".to_string()),
        metadata: Some(json!({ "source": "test" })),
    };
    let val = serde_json::to_value(&part).unwrap();
    assert_eq!(val["text"], "hello");
    assert_eq!(val["mediaType"], "application/json");
    assert_eq!(val["filename"], "out.json");
    assert_eq!(val["data"]["k"], 1);
    assert!(val.get("raw").is_none());
    assert!(val.get("url").is_none());
}

#[test]
fn a2a_version_negotiation_precedence_and_defaults() {
    let empty_headers = HeaderMap::new();
    let uri_no_ver: Uri = "/a2a/v1/message:send".parse().unwrap();
    let err = negotiate_a2a_version(&empty_headers, Some(&uri_no_ver), false)
        .expect_err("absent version must fail when compat_v03 is false");
    assert_eq!(err.http_status(), StatusCode::BAD_REQUEST);
    assert_eq!(err.jsonrpc_code(), -32009);
    let status = err.to_google_rpc_status();
    assert_eq!(
        status.details[0]["reason"],
        Value::String("VERSION_NOT_SUPPORTED".to_string())
    );
    assert!(
        status.message.contains("neither") || status.message.contains("absent"),
        "expected message to mention absent header/query param, got: {}",
        status.message
    );

    assert_eq!(
        negotiate_a2a_version(&empty_headers, Some(&uri_no_ver), true).unwrap(),
        "0.3"
    );

    let uri_v1: Uri = "/a2a/v1/message:send?A2A-Version=1.0".parse().unwrap();
    assert_eq!(
        negotiate_a2a_version(&empty_headers, Some(&uri_v1), false).unwrap(),
        "1.0"
    );

    let mut headers_v2 = HeaderMap::new();
    headers_v2.insert("A2A-Version", HeaderValue::from_static("2.0"));
    let err_v2 = negotiate_a2a_version(&headers_v2, Some(&uri_v1), true)
        .expect_err("header 2.0 must override query 1.0 and be rejected");
    assert_eq!(err_v2.jsonrpc_code(), -32009);
    assert_eq!(
        err_v2.to_google_rpc_status().details[0]["reason"],
        Value::String("VERSION_NOT_SUPPORTED".to_string())
    );

    let mut headers_v1 = HeaderMap::new();
    headers_v1.insert("A2A-Version", HeaderValue::from_static("1.0"));
    assert_eq!(
        negotiate_a2a_version(&headers_v1, Some(&uri_no_ver), false).unwrap(),
        "1.0"
    );
}

#[tokio::test]
async fn http_json_version_negotiation_and_send_get_list_flow() {
    let state = test_state(None).await;
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/a2a/v1/message:send"))
        .json(&json!({
            "message": {
                "role": "ROLE_USER",
                "parts": [{ "text": "What is Harmony?" }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["details"][0]["reason"], "VERSION_NOT_SUPPORTED");

    let resp = client
        .post(format!("{base}/a2a/v1/message:send?A2A-Version=1.0"))
        .json(&json!({
            "tenant": "alpha",
            "message": {
                "role": "ROLE_USER",
                "parts": [{ "text": "Summarize Harmony A2A v1.0" }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let task = &body["task"];
    let task_id = task["id"].as_str().expect("task.id");
    assert!(
        is_valid_uuid_v4(task_id),
        "expected UUIDv4 task.id, got {task_id}"
    );
    assert!(is_valid_uuid_v4(task["contextId"].as_str().unwrap()));
    assert_eq!(task["tenant"], "alpha");
    assert!(task["status"]["state"]
        .as_str()
        .unwrap()
        .starts_with("TASK_STATE_"));

    let resp_beta = client
        .get(format!("{base}/a2a/v1/tasks/{task_id}?tenant=beta"))
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(resp_beta.status(), reqwest::StatusCode::NOT_FOUND);
    let err_beta: Value = resp_beta.json().await.unwrap();
    assert_eq!(err_beta["details"][0]["reason"], "TASK_NOT_FOUND");

    let resp_list_beta = client
        .get(format!("{base}/a2a/v1/tasks?tenant=beta"))
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(resp_list_beta.status(), reqwest::StatusCode::OK);
    let list_beta_json: Value = resp_list_beta.json().await.unwrap();
    assert_eq!(list_beta_json["tasks"].as_array().unwrap().len(), 0);

    let resp_list_alpha = client
        .get(format!("{base}/a2a/v1/tasks?tenant=alpha"))
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(resp_list_alpha.status(), reqwest::StatusCode::OK);
    let list_alpha_json: Value = resp_list_alpha.json().await.unwrap();
    assert_eq!(list_alpha_json["tasks"].as_array().unwrap().len(), 1);
    assert_eq!(list_alpha_json["tasks"][0]["id"], task_id);
}

#[tokio::test]
async fn jsonrpc_dispatch_version_error_and_ops() {
    let state = test_state(None).await;
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/a2a/v1/rpc"))
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "ListTasks",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let rpc_err: Value = resp.json().await.unwrap();
    assert_eq!(rpc_err["id"], 42);
    assert_eq!(rpc_err["error"]["code"], -32009);
    assert_eq!(
        rpc_err["error"]["data"]["details"][0]["reason"],
        "VERSION_NOT_SUPPORTED"
    );

    let send_resp = client
        .post(format!("{base}/a2a/v1/rpc"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": "req-1",
            "method": "SendMessage",
            "params": {
                "tenant": "acme",
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{ "text": "Hello JSON-RPC" }]
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(send_resp.status(), reqwest::StatusCode::OK);
    let send_json: Value = send_resp.json().await.unwrap();
    assert_eq!(send_json["id"], "req-1");
    let task_id = send_json["result"]["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(is_valid_uuid_v4(&task_id));

    let get_resp = client
        .post(format!("{base}/a2a/v1/rpc"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": "req-2",
            "method": "GetTask",
            "params": { "id": task_id, "tenant": "acme" }
        }))
        .send()
        .await
        .unwrap();
    let get_json: Value = get_resp.json().await.unwrap();
    assert_eq!(get_json["result"]["id"], task_id);

    let stream_resp = client
        .post(format!("{base}/a2a/v1/rpc"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": "req-3",
            "method": "SendStreamingMessage",
            "params": {
                "message": {
                    "role": "ROLE_USER",
                    "parts": [{ "text": "Stream test" }]
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), reqwest::StatusCode::OK);
    let ct = stream_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/event-stream"), "expected SSE, got {ct}");
}

#[tokio::test]
async fn legacy_a2a_tasks_route_emits_deprecation_header() {
    let state = test_state(None).await;
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/v1/a2a/tasks"))
        .json(&json!({ "query": "legacy query" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::ACCEPTED);
    assert_eq!(
        resp.headers()
            .get("Deprecation")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
}

#[tokio::test]
async fn completed_a2a_task_attaches_verifiable_inference_receipt() {
    let state = test_state(None).await.with_inference_receipts(true, true);
    let resolver = state.net.key_resolver();
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "tenant": "receipt-tenant",
            "message": {
                "role": "ROLE_USER",
                "parts": [{ "text": "Verify receipt attachment" }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let task_id = body["task"]["id"].as_str().unwrap().to_string();

    let mut final_task = Value::Null;
    for _ in 0..50 {
        let get_resp = client
            .get(format!(
                "{base}/a2a/v1/tasks/{task_id}?tenant=receipt-tenant"
            ))
            .header("A2A-Version", "1.0")
            .send()
            .await
            .unwrap();
        let task_json: Value = get_resp.json().await.unwrap();
        let state_str = task_json["status"]["state"].as_str().unwrap_or("");
        if state_str == "TASK_STATE_COMPLETED" || state_str == "TASK_STATE_FAILED" {
            final_task = task_json;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }

    assert_eq!(
        final_task["status"]["state"],
        Value::String("TASK_STATE_COMPLETED".to_string()),
        "task did not complete: {final_task}"
    );
    let artifacts = final_task["artifacts"].as_array().unwrap();
    let report_art = artifacts
        .iter()
        .find(|a| a["name"] == "deep_research_report")
        .expect("deep_research_report artifact");
    let answer_text = report_art["parts"][0]["text"].as_str().unwrap();
    let receipt_val = report_art["metadata"]["inference_receipt"].clone();
    let signed: protocol::signing::receipt::SignedInferenceReceipt =
        serde_json::from_value(receipt_val).expect("valid SignedInferenceReceipt");
    assert_eq!(
        signed.receipt.caller_tenant.as_deref(),
        Some("receipt-tenant")
    );
    assert_eq!(signed.receipt.task_id, task_id);

    verify_inference_receipt(&signed, answer_text.as_bytes(), &resolver, None)
        .expect("attached A2A receipt verifies offline");
}

#[test]
fn protocol_error_variants_map_http_jsonrpc_and_status() {
    assert_eq!(
        A2aV1TaskState::from_legacy(super::super::a2a::A2aTaskState::Failed),
        A2aV1TaskState::Failed
    );

    let cases = [
        (
            A2aProtocolError::InvalidRequest {
                message: "bad".to_string(),
            },
            StatusCode::BAD_REQUEST,
            -32602,
            "INVALID_ARGUMENT",
        ),
        (
            A2aProtocolError::Conflict {
                message: "dup".to_string(),
            },
            StatusCode::CONFLICT,
            -32000,
            "ALREADY_EXISTS",
        ),
        (
            A2aProtocolError::MethodNotFound {
                method: "Foo".to_string(),
            },
            StatusCode::NOT_FOUND,
            -32601,
            "METHOD_NOT_FOUND",
        ),
        (
            A2aProtocolError::Internal {
                message: "oops".to_string(),
            },
            StatusCode::INTERNAL_SERVER_ERROR,
            -32603,
            "INTERNAL",
        ),
        (
            A2aProtocolError::TaskNotFound {
                id: "missing".to_string(),
            },
            StatusCode::NOT_FOUND,
            -32001,
            "TASK_NOT_FOUND",
        ),
    ];

    for (err, http, rpc, reason) in cases {
        assert_eq!(err.http_status(), http);
        assert_eq!(err.jsonrpc_code(), rpc);
        let st = err.to_google_rpc_status();
        assert_eq!(st.details[0]["reason"], Value::String(reason.to_string()));
    }
}

#[tokio::test]
async fn http_json_streaming_pagination_filters_and_error_paths() {
    let state = test_state(Some("tok".to_string()))
        .await
        .with_a2a_compat_v03(true);
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    // Auth rejection (401) on GetTask, ListTasks, SendMessage, SendStreamingMessage
    assert_eq!(
        client
            .get(format!("{base}/a2a/v1/tasks"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        client
            .get(format!("{base}/a2a/v1/tasks/id1"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        client
            .post(format!("{base}/a2a/v1/message:send"))
            .json(&json!({ "message": { "role": "ROLE_USER", "parts": [{ "text": "x" }] } }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        client
            .post(format!("{base}/a2a/v1/message:stream"))
            .json(&json!({ "message": { "role": "ROLE_USER", "parts": [{ "text": "x" }] } }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::UNAUTHORIZED
    );

    // Empty parts -> 400 INVALID_ARGUMENT
    let empty_parts = client
        .post(format!("{base}/a2a/v1/message:send"))
        .bearer_auth("tok")
        .json(&json!({ "message": { "role": "ROLE_USER", "parts": [] } }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty_parts.status(), reqwest::StatusCode::BAD_REQUEST);

    // Invalid taskId with '/' -> 400 INVALID_ARGUMENT
    let bad_id = client
        .post(format!("{base}/a2a/v1/message:send"))
        .bearer_auth("tok")
        .json(&json!({
            "message": { "taskId": "bad/id", "role": "ROLE_USER", "parts": [{ "text": "hello" }] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_id.status(), reqwest::StatusCode::BAD_REQUEST);

    // Empty parts on /a2a/v1/message:stream -> 400 INVALID_ARGUMENT
    let bad_stream = client
        .post(format!("{base}/a2a/v1/message:stream"))
        .bearer_auth("tok")
        .json(&json!({ "message": { "role": "ROLE_USER", "parts": [] } }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_stream.status(), reqwest::StatusCode::BAD_REQUEST);

    let fixed_id = generate_uuid_v4().unwrap();
    let fixed_ctx = generate_uuid_v4().unwrap();
    let r1 = client
        .post(format!("{base}/a2a/v1/message:send"))
        .bearer_auth("tok")
        .header("X-Harmony-Tenant", "t1")
        .json(&json!({
            "message": {
                "taskId": fixed_id,
                "contextId": fixed_ctx,
                "role": "ROLE_USER",
                "parts": [{ "data": { "q": "data part" } }]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), reqwest::StatusCode::OK);

    // Duplicate taskId -> 409 Conflict
    let dup = client
        .post(format!("{base}/a2a/v1/message:send"))
        .bearer_auth("tok")
        .json(&json!({
            "message": { "taskId": fixed_id, "role": "ROLE_USER", "parts": [{ "text": "dup" }] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dup.status(), reqwest::StatusCode::CONFLICT);

    // Second task via HTTP+JSON streaming
    let stream_resp = client
        .post(format!("{base}/a2a/v1/message:stream"))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .json(&json!({
            "tenant": "t1",
            "message": { "contextId": fixed_ctx, "role": "ROLE_USER", "parts": [{ "text": "streamed" }] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_resp.status(), reqwest::StatusCode::OK);
    let stream_text = stream_resp.text().await.unwrap();
    assert!(stream_text.contains("statusUpdate"));

    // ListTasks with pagination & query filters
    let list_p1 = client
        .get(format!(
            "{base}/a2a/v1/tasks?tenant=t1&contextId={fixed_ctx}&pageSize=1&historyLength=1&includeArtifacts=true&ignored=&foo=bar"
        ))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(list_p1.status(), reqwest::StatusCode::OK);
    let p1: Value = list_p1.json().await.unwrap();
    assert_eq!(p1["tasks"].as_array().unwrap().len(), 1);
    let next_tok = p1["nextPageToken"].as_str().unwrap();
    assert!(!next_tok.is_empty());

    let list_p2 = client
        .get(format!(
            "{base}/a2a/v1/tasks?tenant=t1&pageSize=1&pageToken={next_tok}&status=TASK_STATE_COMPLETED"
        ))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .send()
        .await
        .unwrap();
    assert_eq!(list_p2.status(), reqwest::StatusCode::OK);

    // GetTask with Accept: text/event-stream and historyLength=0
    let get_sse = client
        .get(format!(
            "{base}/a2a/v1/tasks/{fixed_id}?tenant=t1&historyLength=0&extra="
        ))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .send()
        .await
        .unwrap();
    assert_eq!(get_sse.status(), reqwest::StatusCode::OK);
    let sse_body = get_sse.text().await.unwrap();
    assert!(sse_body.contains("statusUpdate"));
}

#[tokio::test]
async fn jsonrpc_error_paths_and_list_tasks() {
    let state = test_state(Some("tok".to_string())).await;
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    // Auth rejection on /a2a/v1/rpc
    let unauth = client
        .post(format!("{base}/a2a/v1/rpc"))
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "ListTasks" }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Version error on stream, get, list HTTP+JSON routes
    for (method, path) in [
        ("POST", "/a2a/v1/message:stream"),
        ("GET", "/a2a/v1/tasks/abc"),
        ("GET", "/a2a/v1/tasks"),
    ] {
        let req = match method {
            "POST" => client.post(format!("{base}{path}")).json(&json!({
                "message": { "role": "ROLE_USER", "parts": [{ "text": "x" }] }
            })),
            _ => client.get(format!("{base}{path}")),
        };
        let resp = req.bearer_auth("tok").send().await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
    }

    // Bad jsonrpc version
    let bad_ver: Value = client
        .post(format!("{base}/a2a/v1/rpc"))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .json(&json!({ "jsonrpc": "1.0", "id": 2, "method": "ListTasks" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bad_ver["error"]["code"], -32602);

    // Invalid params across all 4 RPC methods + GetTask missing + unknown method
    for (method, params, expected_code) in [
        ("SendMessage", json!({ "bad": true }), -32602),
        (
            "SendMessage",
            json!({ "message": { "role": "ROLE_USER", "parts": [] } }),
            -32602,
        ),
        ("SendStreamingMessage", json!({ "bad": true }), -32602),
        (
            "SendStreamingMessage",
            json!({ "message": { "role": "ROLE_USER", "parts": [] } }),
            -32602,
        ),
        ("GetTask", json!({ "id": 123 }), -32602),
        ("GetTask", json!({ "id": "nonexistent" }), -32001),
        ("ListTasks", json!({ "pageSize": "bad" }), -32602),
        ("UnknownMethod", json!({}), -32601),
    ] {
        let resp: Value = client
            .post(format!("{base}/a2a/v1/rpc"))
            .bearer_auth("tok")
            .header("A2A-Version", "1.0")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": method,
                "method": method,
                "params": params
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["error"]["code"], expected_code, "method {method}");
    }

    // ListTasks happy path via JSON-RPC
    let ok_list: Value = client
        .post(format!("{base}/a2a/v1/rpc"))
        .bearer_auth("tok")
        .header("A2A-Version", "1.0")
        .json(&json!({ "jsonrpc": "2.0", "id": 99, "method": "ListTasks" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(ok_list["result"]["tasks"].is_array());
}

#[tokio::test]
async fn send_message_rejects_push_notification_when_webhooks_disabled_or_air_gapped() {
    let state = test_state(None).await.with_a2a_webhooks(false);
    let (base, _srv) = spawn_test_server(state).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{base}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": { "role": "ROLE_USER", "parts": [{ "text": "hello" }] },
            "configuration": {
                "pushNotificationConfig": {
                    "url": "https://hooks.example.com/cb",
                    "token": "tok-1"
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);

    let air_state = test_state(None)
        .await
        .with_a2a_webhooks(true)
        .with_air_gapped(true);
    let (air_base, _air_srv) = spawn_test_server(air_state).await;
    let air_resp = client
        .post(format!("{air_base}/a2a/v1/message:send"))
        .header("A2A-Version", "1.0")
        .json(&json!({
            "message": { "role": "ROLE_USER", "parts": [{ "text": "hello" }] },
            "configuration": {
                "pushNotificationConfig": { "url": "https://hooks.example.com/cb" }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(air_resp.status(), reqwest::StatusCode::BAD_REQUEST);
}
