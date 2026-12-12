//! Embedded compile-time web console & telemetry dashboard static asset router
//! with strict `Content-Type` and `X-Content-Type-Options: nosniff` headers.

use axum::extract::Path;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

fn asset_response(content_type: &'static str, body: &'static str) -> Response {
    let mut resp = (StatusCode::OK, body).into_response();
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        header::HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    resp
}

pub(super) async fn chat_index() -> Response {
    asset_response(
        "text/html; charset=utf-8",
        include_str!("../../web/chat/index.html"),
    )
}

pub(super) async fn dashboard_index() -> Response {
    asset_response(
        "text/html; charset=utf-8",
        include_str!("../../web/dashboard/index.html"),
    )
}

pub(super) async fn serve_asset(Path(path): Path<String>) -> Response {
    let clean = path.trim_start_matches('/');
    if clean.contains("..") {
        return StatusCode::NOT_FOUND.into_response();
    }
    match clean {
        "shared/theme.css" => asset_response(
            "text/css; charset=utf-8",
            include_str!("../../web/shared/theme.css"),
        ),
        "chat/chat.css" => asset_response(
            "text/css; charset=utf-8",
            include_str!("../../web/chat/chat.css"),
        ),
        "dashboard/dashboard.css" => asset_response(
            "text/css; charset=utf-8",
            include_str!("../../web/dashboard/dashboard.css"),
        ),
        "chat.js" | "chat/app.js" => asset_response(
            "application/javascript; charset=utf-8",
            include_str!("../../web/dist/chat.js"),
        ),
        "dashboard.js" | "dashboard/app.js" => asset_response(
            "application/javascript; charset=utf-8",
            include_str!("../../web/dist/dashboard.js"),
        ),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}
