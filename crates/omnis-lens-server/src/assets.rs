//! Embedded visualiser assets (T047).
//!
//! Files come from `crates/omnis-lens-server/assets/` baked into the binary. Lookups are exact
//! keys into the embedded table and never touch the filesystem, so a request path cannot
//! escape the folder.

use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

#[derive(RustEmbed)]
#[folder = "assets/"]
struct Assets;

/// Serve an embedded file. A path with no file extension (a client-side route) falls back to
/// `index.html`; a missing file with an extension is a plain 404.
pub fn serve(uri: &Uri) -> Response {
    let raw = uri.path().trim_start_matches('/');
    let key = if raw.is_empty() { "index.html" } else { raw };

    if key == "README.txt" || key.contains("..") || key.contains('\\') || key.contains('\0') {
        return not_found();
    }
    if let Some(resp) = lookup(key) {
        return resp;
    }
    let last = key.rsplit('/').next().unwrap_or(key);
    if !last.contains('.') {
        if let Some(resp) = lookup("index.html") {
            return resp;
        }
    }
    not_found()
}

fn lookup(key: &str) -> Option<Response> {
    let file = Assets::get(key)?;
    let mime = content_type(key);
    let cache = if key == "index.html" {
        "no-cache"
    } else {
        "public, max-age=3600"
    };
    let mut resp = Response::new(Body::from(file.data.into_owned()));
    let headers = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(mime) {
        headers.insert(header::CONTENT_TYPE, v);
    }
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    Some(resp)
}

/// Content type by file extension (the visualiser build only emits these kinds of file).
fn content_type(key: &str) -> &'static str {
    let ext = key.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn not_found() -> Response {
    (StatusCode::NOT_FOUND, "not found").into_response()
}

/// True when an embedded `index.html` exists (the visualiser has been built).
pub fn has_index() -> bool {
    Assets::get("index.html").is_some()
}
