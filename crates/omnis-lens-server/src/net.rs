//! Network policy: where the server may listen and which browser origins may call it
//! (FR-012, contracts/openai-api.md).
//!
//! The API has no authentication, so it listens on loopback only unless `--allow-remote` is
//! set. Browsers may call it from the visualiser's own origin (this server, on its own port)
//! and from whatever `--cors` adds.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::http::{HeaderValue, Method, header};
use tokio::net::TcpListener;
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::{ServerConfig, ServerError};

/// Largest request body accepted (chat requests are text; 4 MiB is generous).
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Split `scheme://host[:port]` into its parts. Anything with a path, query or userinfo is
/// not a browser `Origin` and gives `None`.
fn parse_origin(origin: &str) -> Option<(&str, &str, Option<u16>)> {
    let (scheme, rest) = origin.split_once("://")?;
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let (host, tail) = if let Some(v6) = rest.strip_prefix('[') {
        let (h, tail) = v6.split_once(']')?;
        (h, tail)
    } else {
        match rest.find(':') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        }
    };
    if host.is_empty() || host.contains(['/', '?', '#', '@']) {
        return None;
    }
    let port = match tail {
        "" => None,
        t => Some(t.strip_prefix(':')?.parse::<u16>().ok()?),
    };
    Some((scheme, host, port))
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// Is `origin` the visualiser's own origin: this server's host or a loopback name, on the
/// port it listens on? With port 0 (tests, "pick one for me") any loopback port counts,
/// because the real port isn't known when the router is built.
pub fn is_own_origin(config: &ServerConfig, origin: &str) -> bool {
    let Some((scheme, host, port)) = parse_origin(origin) else {
        return false;
    };
    let host_ok = is_loopback_host(host) || host.eq_ignore_ascii_case(config.host.trim_matches(['[', ']']));
    if !host_ok {
        return false;
    }
    if config.port == 0 {
        return is_loopback_host(host);
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    port.unwrap_or(default_port) == config.port
}

/// Is a browser at `origin` allowed to call the API: our own origin, or one from `--cors`.
pub fn origin_allowed(config: &ServerConfig, origin: &str) -> bool {
    is_own_origin(config, origin) || config.cors_origins.iter().any(|o| o == origin)
}

/// The CORS layer for `config`.
pub fn cors_layer(config: &ServerConfig) -> CorsLayer {
    let config = config.clone();
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin: &HeaderValue, _| {
            origin.to_str().is_ok_and(|o| origin_allowed(&config, o))
        }))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION])
}

/// Split a `Host` header into its host (brackets removed, lower case) and optional port.
/// A port that isn't a number gives `None` for the whole header.
fn split_host_header(host_header: &str) -> Option<(String, Option<u16>)> {
    let (host, port) = match host_header.strip_prefix('[') {
        Some(rest) => {
            let (h, tail) = rest.split_once(']')?;
            let port = match tail {
                "" => None,
                t => Some(t.strip_prefix(':')?),
            };
            (h, port)
        }
        None => match host_header.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (host_header, None),
        },
    };
    let port = match port {
        None => None,
        Some(p) => Some(p.parse::<u16>().ok()?),
    };
    Some((host.to_ascii_lowercase(), port))
}

/// Is a request's `Host` header one this server answers to? Loopback names always are, and so
/// are the configured host and any `--allowed-host` name. With `--allow-remote`, IP literals are
/// accepted too, because a LAN client reaches the server by its address. Other names are refused
/// even then: a DNS name needs `--allowed-host`.
///
/// This blocks DNS rebinding: a web page that re-points its own domain at this machine becomes
/// "same origin" in the browser, so CORS no longer applies, but its requests still carry its
/// own domain in `Host` and are refused here.
pub fn host_header_allowed(config: &ServerConfig, host_header: &str) -> bool {
    let Some((host, _)) = split_host_header(host_header) else {
        return false;
    };
    if host.is_empty() {
        return false;
    }
    is_loopback_host(&host)
        || host.eq_ignore_ascii_case(config.host.trim_matches(['[', ']']))
        || config.allowed_hosts.iter().any(|a| a.eq_ignore_ascii_case(&host))
        || (config.allow_remote && host.parse::<IpAddr>().is_ok())
}

/// Is `origin` the same origin as the request itself: same host and port as its `Host` header?
/// That is the visualiser calling the server it was loaded from, under whatever name the browser
/// used (a LAN address with `--allow-remote`, say). The `Host` header has already passed
/// [`host_header_allowed`], so this can't widen what reaches the server.
fn same_origin_as_host(origin: &str, host_header: &str) -> bool {
    let (Some((scheme, o_host, o_port)), Some((h_host, h_port))) =
        (parse_origin(origin), split_host_header(host_header))
    else {
        return false;
    };
    let default_port = if scheme == "https" { 443 } else { 80 };
    o_host.eq_ignore_ascii_case(&h_host) && o_port.unwrap_or(default_port) == h_port.unwrap_or(default_port)
}

/// Is a request that carries `Origin: origin` allowed: our own origin, a `--cors` origin, or the
/// same origin as its own `Host` header?
pub fn request_origin_allowed(config: &ServerConfig, origin: &str, host_header: Option<&str>) -> bool {
    origin_allowed(config, origin) || host_header.is_some_and(|h| same_origin_as_host(origin, h))
}

fn forbidden(code: &str, message: &str) -> axum::response::Response {
    use axum::response::IntoResponse;
    let body = serde_json::json!({"error": {
        "message": message,
        "type": "invalid_request_error",
        "param": null,
        "code": code
    }});
    (axum::http::StatusCode::FORBIDDEN, axum::Json(body)).into_response()
}

/// Middleware that refuses requests whose `Host` header fails [`host_header_allowed`], and
/// requests from a browser page on an origin that isn't allowed.
///
/// CORS alone doesn't stop a cross-site page: a "simple" POST is sent without a preflight and
/// only the reply is hidden from the page, so the generation would still run. Browsers always
/// send `Origin` on such requests, so any request that names a foreign origin is refused here,
/// before a handler sees it. Requests with no `Origin` (curl, SDKs, other programs) carry on.
pub async fn host_guard(
    config: Arc<ServerConfig>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let host = req.headers().get(header::HOST).and_then(|h| h.to_str().ok());
    if !host.is_some_and(|h| host_header_allowed(&config, h)) {
        return forbidden(
            "host_not_allowed",
            "This server doesn't answer to that host name. Use localhost or the server's address, or name the host with --allowed-host.",
        );
    }
    if let Some(origin) = req.headers().get(header::ORIGIN) {
        let ok = origin
            .to_str()
            .is_ok_and(|o| request_origin_allowed(&config, o, host));
        if !ok {
            return forbidden(
                "origin_not_allowed",
                "Requests from this web page's origin are not allowed. Start the server with --cors <origin> to allow it.",
            );
        }
    }
    next.run(req).await
}

/// Resolve `config.host` and refuse a non-loopback address unless `allow_remote` is set.
pub fn check_host(config: &ServerConfig) -> Result<IpAddr, ServerError> {
    let ip: IpAddr = if config.host.eq_ignore_ascii_case("localhost") {
        IpAddr::from([127, 0, 0, 1])
    } else {
        config
            .host
            .trim_matches(['[', ']'])
            .parse()
            .map_err(|_| ServerError::BadAddress(config.host.clone()))?
    };
    if !ip.is_loopback() && !config.allow_remote {
        return Err(ServerError::RemoteNotAllowed(config.host.clone()));
    }
    Ok(ip)
}

/// Check the host policy and bind. Port 0 picks an ephemeral port.
pub async fn bind(config: &ServerConfig) -> Result<TcpListener, ServerError> {
    let ip = check_host(config)?;
    TcpListener::bind(SocketAddr::new(ip, config.port))
        .await
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::AddrInUse => ServerError::PortInUse { port: config.port },
            _ => ServerError::Io(e),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_headers_are_checked_against_loopback_and_the_configured_host() {
        let local = ServerConfig::default();
        for ok in [
            "localhost",
            "localhost:8080",
            "127.0.0.1:8080",
            "[::1]:8080",
            "[::1]",
            "LOCALHOST:1",
        ] {
            assert!(host_header_allowed(&local, ok), "{ok}");
        }
        for bad in [
            "evil.test",
            "evil.test:8080",
            "127.0.0.1.evil.test",
            "[::2]:8080",
            "",
        ] {
            assert!(!host_header_allowed(&local, bad), "{bad}");
        }
        let lan = ServerConfig {
            host: "0.0.0.0".into(),
            allow_remote: true,
            allowed_hosts: vec!["mybox.lan".into()],
            ..ServerConfig::default()
        };
        // --allow-remote takes IP literals, loopback names and named hosts, nothing else.
        for ok in [
            "192.168.1.20:8080",
            "[fe80::1]:8080",
            "10.0.0.5",
            "MYBOX.lan:8080",
            "localhost",
        ] {
            assert!(host_header_allowed(&lan, ok), "{ok}");
        }
        for bad in [
            "anything.test:8080",
            "evil.test",
            "192.168.1.20.evil.test",
            "mybox.lan.evil.test",
        ] {
            assert!(!host_header_allowed(&lan, bad), "{bad}");
        }
        // Without --allow-remote an IP literal that isn't ours is still refused.
        assert!(!host_header_allowed(&local, "192.168.1.20:8080"));
        assert!(!host_header_allowed(&local, "localhost:notaport"));
    }

    #[test]
    fn an_origin_matching_the_host_header_is_same_origin() {
        let lan = ServerConfig {
            host: "0.0.0.0".into(),
            port: 8080,
            allow_remote: true,
            ..ServerConfig::default()
        };
        let ok = |o: &str, h: &str| request_origin_allowed(&lan, o, Some(h));
        assert!(ok("http://192.168.1.20:8080", "192.168.1.20:8080"));
        assert!(ok("http://[fe80::1]:8080", "[fe80::1]:8080"));
        assert!(ok("http://example.lan", "example.lan:80"));
        assert!(!ok("http://192.168.1.20:3000", "192.168.1.20:8080"));
        assert!(!ok("https://evil.test", "192.168.1.20:8080"));
        assert!(!ok("null", "192.168.1.20:8080"));
        assert!(!request_origin_allowed(&lan, "http://192.168.1.20:8080", None));
    }

    #[test]
    fn origins_parse_strictly() {
        assert_eq!(
            parse_origin("http://localhost:8080"),
            Some(("http", "localhost", Some(8080)))
        );
        assert_eq!(parse_origin("https://[::1]:9"), Some(("https", "::1", Some(9))));
        assert_eq!(parse_origin("http://a.test/path"), None);
        assert_eq!(parse_origin("http://user@a.test"), None);
        assert_eq!(parse_origin("ftp://a.test"), None);
        assert_eq!(parse_origin("http://a.test:99999"), None);
        assert_eq!(parse_origin("http://a.test:"), None);
    }
}
