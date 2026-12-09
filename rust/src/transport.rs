use std::sync::{Arc, RwLock};
use std::time::Duration;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use http::header::{HeaderMap, HeaderName, HeaderValue};
use hyper_util::client::legacy::connect::{proxy::Tunnel, HttpConnector};
use pyo3::exceptions::{PyConnectionError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use tonic::service::interceptor::InterceptedService;
use tonic::transport::{Certificate, Channel, ClientTlsConfig};

use crate::proto;
use crate::proto::namespace_alias_service_client::NamespaceAliasServiceClient;
use crate::proto::vector_service_client::VectorServiceClient;
use crate::retry::{retry_on_transient_request, RetryConfig, ThrottleCallback};

/// Maximum gRPC message size for both send and receive (128 MB).
const MAX_MESSAGE_SIZE: usize = 128 * 1024 * 1024;

fn redact_url_userinfo(url: &str) -> String {
    let start = scheme_prefix_len(url);
    match url[start..].rfind('@') {
        Some(at) => format!("{}***{}", &url[..start], &url[start + at..]),
        None => url.to_string(),
    }
}

/// Length of a leading `scheme://`, or 0 when the URL does not start with one.
fn scheme_prefix_len(url: &str) -> usize {
    url.find("://")
        .filter(|&i| {
            let mut scheme = url[..i].chars();
            scheme.next().is_some_and(|c| c.is_ascii_alphabetic())
                && scheme.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
        })
        .map_or(0, |i| i + 3)
}

/// `proxy_url` fit for an error message, matching the Python validator's rule.
///
/// A URL that did not parse may hide its password anywhere, and one that parsed
/// without userinfo may still carry an encoded or look-alike `@` (`%40`, or any
/// non-ASCII character); both show only their scheme.
fn redact_proxy_url(url: &str, parsed: Option<&http::Uri>) -> String {
    let prefix = &url[..scheme_prefix_len(url)];
    let Some(uri) = parsed else {
        return format!("{prefix}***");
    };
    if let Some((_, host_port)) = uri.authority().and_then(|a| a.as_str().rsplit_once('@')) {
        return format!("{prefix}***@{host_port}");
    }
    if url.contains("%40") || !url.is_ascii() {
        return format!("{prefix}***");
    }
    redact_url_userinfo(url)
}

const GRPC_PROXY_REMEDY: &str =
    "use an http:// proxy URL (traffic inside the tunnel is still TLS) \
     or use REST (grpc=False), which also supports https:// and SOCKS proxies";

/// `Basic` credentials for the CONNECT request, decoded from the proxy URL's
/// userinfo. `None` when the URL has no userinfo.
fn proxy_basic_auth(proxy_dst: &http::Uri) -> Option<HeaderValue> {
    let (userinfo, _) = proxy_dst.authority()?.as_str().rsplit_once('@')?;
    let (user, password) = userinfo.split_once(':').unwrap_or((userinfo, ""));
    let mut credentials: Vec<u8> = percent_encoding::percent_decode_str(user).collect();
    credentials.push(b':');
    credentials.extend(percent_encoding::percent_decode_str(password));
    HeaderValue::from_str(&format!("Basic {}", BASE64_STANDARD.encode(credentials))).ok()
}

/// Parse `proxy_url` for the CONNECT tunnel. Only `http` is accepted: the
/// tunnel always dials the proxy in plaintext, so any other scheme would send
/// the credentials unprotected or not as the user asked.
fn parse_proxy_url(proxy_url: &str) -> Result<http::Uri, String> {
    let Ok(proxy_dst) = proxy_url.parse::<http::Uri>() else {
        let redacted = redact_proxy_url(proxy_url, None);
        return Err(format!(
            "Invalid proxy URL '{redacted}': it could not be parsed; percent-encode \
             reserved characters and spaces in the username and password"
        ));
    };
    // Python's validate_proxy_url(..., grpc=True) runs first; this is the
    // last-line guard at the code that sends the credentials.
    if !proxy_dst
        .scheme_str()
        .is_some_and(|s| s.eq_ignore_ascii_case("http"))
    {
        let redacted = redact_proxy_url(proxy_url, Some(&proxy_dst));
        return Err(format!(
            "gRPC supports only http:// proxies; got '{redacted}'; {GRPC_PROXY_REMEDY}"
        ));
    }
    Ok(proxy_dst)
}

/// Parse `proxy_headers` into the header map sent on the CONNECT request.
fn proxy_header_map(proxy_headers: &[(String, String)]) -> Result<HeaderMap, String> {
    let mut map = HeaderMap::with_capacity(proxy_headers.len());
    for (name, value) in proxy_headers {
        let key = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| format!("proxy header name {name:?} is not a valid HTTP header name"))?;
        let value = HeaderValue::from_str(value).map_err(|_| {
            format!("the value of proxy header {name:?} is not a valid HTTP header value")
        })?;
        map.insert(key, value);
    }
    Ok(map)
}

/// CONNECT tunnel through `proxy_dst`, sending `headers` and any credentials in
/// its userinfo. Credentials from the URL win over a `Proxy-Authorization` in
/// `headers`, since they were given for this proxy specifically.
fn proxy_tunnel(proxy_dst: http::Uri, headers: HeaderMap) -> Tunnel<HttpConnector> {
    let auth = proxy_basic_auth(&proxy_dst);
    let mut http_connector = HttpConnector::new();
    http_connector.enforce_http(false);
    let mut tunnel = Tunnel::new(proxy_dst, http_connector);
    if !headers.is_empty() {
        tunnel = tunnel.with_headers(headers);
    }
    if let Some(auth) = auth {
        tunnel = tunnel.with_auth(auth);
    }
    tunnel
}

/// Normalize a source tag string.
///
/// - Lowercase the input.
/// - Strip characters not in [a-z0-9_ :].
/// - Replace spaces with underscores.
fn normalize_source_tag(tag: &str) -> String {
    let lowered = tag.to_lowercase();
    let cleaned: String = lowered
        .chars()
        .filter(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_' || *c == ' ' || *c == ':'
        })
        .map(|c| if c == ' ' { '_' } else { c })
        .collect();
    cleaned
}

/// Build the gRPC User-Agent string.
///
/// Format: `python-client[grpc]/{version}` with optional ` source_tag:{normalized}` suffix.
fn build_grpc_user_agent(version: &str, source_tag: Option<&str>) -> String {
    let mut ua = format!("python-client[grpc]/{version}");
    if let Some(tag) = source_tag {
        let normalized = normalize_source_tag(tag);
        if !normalized.is_empty() {
            ua = format!("{ua} source_tag:{normalized}");
        }
    }
    ua
}

/// Parse the host component from an endpoint URL.
///
/// Strips the scheme (`https://`), then returns the portion before the first `:` or `/`.
/// Returns `None` if the result is empty.
///
/// Examples:
/// - `"https://my-index.svc.pinecone.io:443"` → `Some("my-index.svc.pinecone.io")`
/// - `"https://my-index.svc.pinecone.io"` → `Some("my-index.svc.pinecone.io")`
fn parse_host_from_endpoint(endpoint: &str) -> Option<String> {
    let after_scheme = endpoint
        .split_once("://")
        .map(|(_, r)| r)
        .unwrap_or(endpoint);
    let host = after_scheme.split([':', '/']).next()?.to_string();
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

/// Ensure the endpoint URL has a port; append `:443` if none is specified.
fn ensure_port(endpoint: &str) -> String {
    // Try to parse the host portion to check for a port.
    // Endpoints look like "https://host:port" or "https://host".
    if let Some(scheme_end) = endpoint.find("://") {
        let after_scheme = &endpoint[scheme_end + 3..];
        // Strip any path component
        let host_port = after_scheme.split('/').next().unwrap_or(after_scheme);
        // Check for port: look for `:digits` at the end, but be careful with IPv6
        // brackets like `[::1]:443`.
        if host_port.ends_with(']')
            || !host_port.contains(':')
            || (host_port.starts_with('[') && !host_port.contains("]:"))
        {
            // No port found — append :443
            // Insert before any path component
            let path_start = scheme_end + 3 + host_port.len();
            let (before_path, path) = endpoint.split_at(path_start);
            return format!("{before_path}:443{path}");
        }
    }
    endpoint.to_string()
}

type AsciiKey = tonic::metadata::MetadataKey<tonic::metadata::Ascii>;
type AsciiValue = tonic::metadata::MetadataValue<tonic::metadata::Ascii>;
type BinaryKey = tonic::metadata::MetadataKey<tonic::metadata::Binary>;
type BinaryValue = tonic::metadata::MetadataValue<tonic::metadata::Binary>;

/// One caller-supplied header. gRPC reserves names ending in `-bin` for binary
/// values, which go on the wire base64-encoded; every other name is ASCII.
#[derive(Clone)]
enum ExtraMetadata {
    Ascii(AsciiKey, AsciiValue),
    Binary(BinaryKey, BinaryValue),
}

impl ExtraMetadata {
    fn parse(name: &str, value: &str) -> Result<Self, String> {
        let bad_name = || format!("header name {name:?} is not valid gRPC metadata");
        if name.to_ascii_lowercase().ends_with("-bin") {
            let key = BinaryKey::from_bytes(name.as_bytes()).map_err(|_| bad_name())?;
            return Ok(Self::Binary(key, BinaryValue::from_bytes(value.as_bytes())));
        }
        let key = AsciiKey::from_bytes(name.as_bytes()).map_err(|_| bad_name())?;
        let value = value
            .parse::<AsciiValue>()
            .map_err(|_| format!("the value of header {name:?} is not valid gRPC metadata"))?;
        Ok(Self::Ascii(key, value))
    }
}

/// Interceptor that attaches API key, request ID (UUID v4), and API version
/// metadata to every outgoing gRPC request, then the caller's own headers.
#[derive(Clone)]
struct MetadataInterceptor {
    api_key: AsciiValue,
    api_version: AsciiValue,
    /// Inserted last, so a caller's header replaces the SDK's of the same name,
    /// as `additional_headers` does on REST.
    extra: Vec<ExtraMetadata>,
}

impl MetadataInterceptor {
    fn new(api_key: &str, api_version: &str, extra: &[(String, String)]) -> Result<Self, String> {
        let invalid = |e: tonic::metadata::errors::InvalidMetadataValue| format!("{e}");
        let extra = extra
            .iter()
            .map(|(name, value)| ExtraMetadata::parse(name, value))
            .collect::<Result<_, String>>()?;
        Ok(Self {
            api_key: api_key.parse().map_err(invalid)?,
            api_version: api_version.parse().map_err(invalid)?,
            extra,
        })
    }
}

impl tonic::service::Interceptor for MetadataInterceptor {
    fn call(
        &mut self,
        mut request: tonic::Request<()>,
    ) -> Result<tonic::Request<()>, tonic::Status> {
        let metadata = request.metadata_mut();
        metadata.insert("api-key", self.api_key.clone());
        metadata.insert(
            "x-request-id",
            uuid::Uuid::new_v4()
                .to_string()
                .parse()
                .map_err(|_| tonic::Status::internal("failed to create request ID"))?,
        );
        metadata.insert("x-pinecone-api-version", self.api_version.clone());
        for entry in &self.extra {
            match entry {
                ExtraMetadata::Ascii(key, value) => {
                    metadata.insert(key.clone(), value.clone());
                }
                ExtraMetadata::Binary(key, value) => {
                    metadata.insert_bin(key.clone(), value.clone());
                }
            }
        }
        Ok(request)
    }
}

/// Map a gRPC status code to the HTTP status its ApiError subclass carries.
///
/// The statuses follow the gRPC-to-HTTP mapping a gateway such as Envoy applies, so
/// a gRPC error and the same error over REST carry the same status_code. The one
/// exception is FailedPrecondition, which keeps 412 to match FailedPreconditionError;
/// the gateway sends it over REST as 400, and the REST client raises
/// FailedPreconditionError with status_code 400 for it, so the class matches.
/// Codes that map to PineconeError subclasses without status_code
/// (PineconeTimeoutError, PineconeConnectionError) return None; so does a Cancelled
/// status that is a client-side timeout, which `status_to_py_err` checks first.
fn grpc_code_to_http_status(code: tonic::Code) -> Option<i32> {
    match code {
        tonic::Code::NotFound => Some(404),
        tonic::Code::AlreadyExists | tonic::Code::Aborted => Some(409),
        tonic::Code::Unauthenticated => Some(401),
        tonic::Code::PermissionDenied => Some(403),
        tonic::Code::Internal | tonic::Code::Unknown | tonic::Code::DataLoss => Some(500),
        tonic::Code::Unimplemented => Some(501),
        tonic::Code::InvalidArgument | tonic::Code::OutOfRange => Some(400),
        tonic::Code::FailedPrecondition => Some(412),
        tonic::Code::ResourceExhausted => Some(429),
        tonic::Code::Cancelled => Some(499),
        _ => None,
    }
}

#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct RpcErrorInfo {
    #[prost(string, tag = "1")]
    reason: String,
    #[prost(string, tag = "2")]
    domain: String,
    #[prost(map = "string, string", tag = "3")]
    metadata: std::collections::HashMap<String, String>,
}

const ERROR_INFO_TYPE_URL: &str = "type.googleapis.com/google.rpc.ErrorInfo";

/// The reason and metadata of the first `google.rpc.ErrorInfo` in the status's
/// `grpc-status-details-bin`, each `None` when absent or empty.
fn status_error_info(
    status: &tonic::Status,
) -> (
    Option<String>,
    Option<std::collections::HashMap<String, String>>,
) {
    use prost::Message as _;
    let info = RpcStatus::decode(status.details())
        .ok()
        .and_then(|s| {
            s.details
                .into_iter()
                .find(|any| any.type_url == ERROR_INFO_TYPE_URL)
        })
        .and_then(|any| RpcErrorInfo::decode(any.value.as_slice()).ok());
    match info {
        Some(info) => (
            Some(info.reason).filter(|r| !r.is_empty()),
            Some(info.metadata).filter(|m| !m.is_empty()),
        ),
        None => (None, None),
    }
}

/// Whether the status is a monthly-quota refusal, which no retry can clear
/// before the quota resets.
pub(crate) fn is_monthly_limit_exceeded(status: &tonic::Status) -> bool {
    status_error_info(status).0.as_deref() == Some("MONTHLY_LIMIT_EXCEEDED")
}

/// Convert a `tonic::Status` into the appropriate Python SDK exception.
///
/// Maps tonic status codes to the Pinecone Python exception hierarchy:
///   - NotFound          → pinecone.errors.NotFoundError        (404)
///   - AlreadyExists/Aborted → pinecone.errors.ConflictError    (409)
///   - Unauthenticated   → pinecone.errors.UnauthorizedError    (401)
///   - PermissionDenied  → pinecone.errors.ForbiddenError       (403)
///   - Internal/Unknown/DataLoss → pinecone.errors.ServiceError (500)
///   - Unimplemented     → pinecone.errors.ServiceError         (501)
///   - InvalidArgument/OutOfRange → pinecone.errors.ApiError    (400)
///   - FailedPrecondition → pinecone.errors.FailedPreconditionError (412)
///   - ResourceExhausted → pinecone.errors.RateLimitError       (429)
///   - Cancelled         → pinecone.errors.ApiError             (499)
///   - DeadlineExceeded  → pinecone.errors.PineconeTimeoutError (no status_code)
///   - Cancelled("Timeout expired") → pinecone.errors.PineconeTimeoutError (no status_code)
///   - Unavailable       → pinecone.errors.PineconeConnectionError (no status_code)
///   - Ok (never an error) → pinecone.errors.PineconeError      (no status_code)
///
/// Each ApiError class is the one the REST client raises for the same HTTP status,
/// so a caller sees the same class on either transport.
///
/// For ApiError subclasses the exception is constructed with:
///   (message,) positional + {status_code, body, code, request_id} kwargs,
///   plus reason and details when the status carries a
///   `google.rpc.ErrorInfo` (left out otherwise, so they read as None).
/// For non-ApiError subclasses only (message,) is passed. A PineconeConnectionError
/// also gets `grpc_status = "UNAVAILABLE"` and, when the status wraps a transport
/// error, a builtin `ConnectionError` naming that error as its `__cause__`.
///
/// Trailer extraction (x-request-id / x-pinecone-request-id) and body synthesis
/// are best-effort: any failure falls back to raising the typed exception without
/// those fields. The function never panics; every fallible step uses .ok() or match.
fn status_to_py_err(status: tonic::Status) -> PyErr {
    let code = status.code();
    // Use the raw status message as the user-facing text; the structured code
    // field carries the gRPC code name so the "gRPC NOT_FOUND: " prefix is no longer needed.
    let msg = status.message().to_string();
    let error_code = grpc_code_name(code);
    let (error_reason, error_details) = status_error_info(&status);

    // Extract request_id from gRPC trailers; try both header names for parity with REST.
    let request_id: Option<String> = status
        .metadata()
        .get("x-request-id")
        .or_else(|| status.metadata().get("x-pinecone-request-id"))
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let cause_text = if code == tonic::Code::Unavailable {
        transport_cause_text(&status)
    } else {
        None
    };

    Python::attach(|py| {
        let errors_mod = match py.import("pinecone.errors") {
            Ok(m) => m,
            Err(_) => return PyRuntimeError::new_err(msg),
        };

        // Determine which exception class to raise.
        // ApiError subclasses (those with an http_status) accept status_code/body/code/request_id.
        // Non-ApiError subclasses (PineconeTimeoutError, PineconeConnectionError, PineconeError)
        // accept only message.
        // tonic converts per-request timeout expiry (req.set_timeout) via TimeoutExpired
        // into Status::cancelled("Timeout expired") rather than DeadlineExceeded.
        let is_client_timeout = code == tonic::Code::Cancelled && msg == "Timeout expired";
        let exc_class_name = match code {
            tonic::Code::NotFound => "NotFoundError",
            tonic::Code::AlreadyExists | tonic::Code::Aborted => "ConflictError",
            tonic::Code::Unauthenticated => "UnauthorizedError",
            tonic::Code::PermissionDenied => "ForbiddenError",
            tonic::Code::FailedPrecondition => "FailedPreconditionError",
            tonic::Code::ResourceExhausted => "RateLimitError",
            tonic::Code::DeadlineExceeded => "PineconeTimeoutError",
            tonic::Code::Cancelled if is_client_timeout => "PineconeTimeoutError",
            tonic::Code::Unavailable => "PineconeConnectionError",
            tonic::Code::Internal
            | tonic::Code::Unknown
            | tonic::Code::DataLoss
            | tonic::Code::Unimplemented => "ServiceError",
            tonic::Code::InvalidArgument | tonic::Code::OutOfRange | tonic::Code::Cancelled => {
                "ApiError"
            }
            _ => "PineconeError",
        };

        let exc_class = match errors_mod.getattr(exc_class_name) {
            Ok(cls) => cls,
            Err(_) => return PyRuntimeError::new_err(msg),
        };

        let http_status = if is_client_timeout {
            None
        } else {
            grpc_code_to_http_status(code)
        };
        let exc_instance = if let Some(http_status) = http_status {
            // ApiError subclass: synthesize body and pass structured kwargs.
            // Body construction is best-effort; if it fails we still raise the typed exception.
            let body_opt: Option<pyo3::Bound<'_, PyDict>> =
                (|| -> pyo3::PyResult<pyo3::Bound<'_, PyDict>> {
                    let inner = PyDict::new(py);
                    inner.set_item("code", error_code)?;
                    inner.set_item("message", &msg)?;
                    if let Some(ref reason) = error_reason {
                        inner.set_item("reason", reason)?;
                    }
                    if let Some(ref details) = error_details {
                        inner.set_item("details", details)?;
                    }
                    let outer = PyDict::new(py);
                    outer.set_item("error", inner)?;
                    Ok(outer)
                })()
                .ok();

            let kwargs = PyDict::new(py);
            let _ = kwargs.set_item("status_code", http_status);
            let _ = kwargs.set_item("code", error_code);
            if let Some(ref body) = body_opt {
                let _ = kwargs.set_item("body", body);
            }
            if let Some(ref rid) = request_id {
                let _ = kwargs.set_item("request_id", rid.as_str());
            }
            if let Some(ref reason) = error_reason {
                let _ = kwargs.set_item("reason", reason);
            }
            if let Some(ref details) = error_details {
                let _ = kwargs.set_item("details", details);
            }
            // Fall back to positional-only construction if kwargs call fails.
            exc_class
                .call((&msg,), Some(&kwargs))
                .or_else(|_| exc_class.call1((&msg,)))
        } else {
            // Non-ApiError class: only message is accepted.
            exc_class.call1((&msg,))
        };

        match exc_instance {
            Ok(inst) => {
                if code == tonic::Code::Unavailable {
                    let _ = inst.setattr("grpc_status", error_code);
                }
                let err = PyErr::from_value(inst.into_any());
                if let Some(chain) = cause_text {
                    err.set_cause(py, Some(PyConnectionError::new_err(chain)));
                }
                err
            }
            Err(_) => PyRuntimeError::new_err(msg),
        }
    })
}

/// The transport errors beneath a status, outermost first, joined by `": "`.
///
/// tonic builds a connect failure's status from the transport error, so its
/// message is only the outermost layer ("tcp connect error") while the reason,
/// such as "Connection refused (os error 61)", sits further down the chain.
/// A layer whose text repeats the status message or the layer above is skipped.
fn transport_cause_text(status: &tonic::Status) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut next = std::error::Error::source(status);
    while let Some(err) = next {
        let text = err.to_string();
        let repeated = text.is_empty()
            || text == status.message()
            || parts.last().is_some_and(|prev| *prev == text);
        if !repeated {
            parts.push(text);
        }
        next = err.source();
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(": "))
    }
}

/// Raise a `pinecone.errors.PineconeValueError` for client-side validation failures.
///
/// Falls back to `PyValueError` if the Python exception class cannot be imported.
fn pinecone_value_error(py: Python<'_>, msg: &str) -> PyErr {
    let errors_mod = match py.import("pinecone.errors") {
        Ok(m) => m,
        Err(_) => return pyo3::exceptions::PyValueError::new_err(msg.to_string()),
    };
    let cls = match errors_mod.getattr("PineconeValueError") {
        Ok(c) => c,
        Err(_) => return pyo3::exceptions::PyValueError::new_err(msg.to_string()),
    };
    match cls.call1((msg,)) {
        Ok(inst) => PyErr::from_value(inst.into_any()),
        Err(_) => pyo3::exceptions::PyValueError::new_err(msg.to_string()),
    }
}

/// Raise a `pinecone.errors.PineconeError` for internal SDK failures.
///
/// Falls back to `PyRuntimeError` if the Python exception class cannot be imported.
fn pinecone_error(py: Python<'_>, msg: &str) -> PyErr {
    let errors_mod = match py.import("pinecone.errors") {
        Ok(m) => m,
        Err(_) => return PyRuntimeError::new_err(msg.to_string()),
    };
    let cls = match errors_mod.getattr("PineconeError") {
        Ok(c) => c,
        Err(_) => return PyRuntimeError::new_err(msg.to_string()),
    };
    match cls.call1((msg,)) {
        Ok(inst) => PyErr::from_value(inst.into_any()),
        Err(_) => PyRuntimeError::new_err(msg.to_string()),
    }
}

/// Raise a `pinecone.errors.ResponseParsingError` for upstream contract violations.
///
/// Falls back to `PyRuntimeError` if the Python exception class cannot be imported.
fn response_parsing_error(py: Python<'_>, msg: &str) -> PyErr {
    let errors_mod = match py.import("pinecone.errors") {
        Ok(m) => m,
        Err(_) => return PyRuntimeError::new_err(msg.to_string()),
    };
    let cls = match errors_mod.getattr("ResponseParsingError") {
        Ok(c) => c,
        Err(_) => return PyRuntimeError::new_err(msg.to_string()),
    };
    match cls.call1((msg,)) {
        Ok(inst) => PyErr::from_value(inst.into_any()),
        Err(_) => PyRuntimeError::new_err(msg.to_string()),
    }
}

/// Convert a seconds-as-f64 value to a `Duration`, returning `PineconeValueError` if the
/// value is negative, NaN, infinite, or otherwise out of range for `Duration`.
fn secs_to_duration(py: Python<'_>, secs: f64, field: &str) -> PyResult<Duration> {
    Duration::try_from_secs_f64(secs).map_err(|_| {
        pinecone_value_error(
            py,
            &format!("{field} must be a non-negative finite number; got {secs}"),
        )
    })
}

/// Human-readable name for a gRPC status code.
fn grpc_code_name(code: tonic::Code) -> &'static str {
    match code {
        tonic::Code::Ok => "OK",
        tonic::Code::Cancelled => "CANCELLED",
        tonic::Code::Unknown => "UNKNOWN",
        tonic::Code::InvalidArgument => "INVALID_ARGUMENT",
        tonic::Code::DeadlineExceeded => "DEADLINE_EXCEEDED",
        tonic::Code::NotFound => "NOT_FOUND",
        tonic::Code::AlreadyExists => "ALREADY_EXISTS",
        tonic::Code::PermissionDenied => "PERMISSION_DENIED",
        tonic::Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        tonic::Code::FailedPrecondition => "FAILED_PRECONDITION",
        tonic::Code::Aborted => "ABORTED",
        tonic::Code::OutOfRange => "OUT_OF_RANGE",
        tonic::Code::Unimplemented => "UNIMPLEMENTED",
        tonic::Code::Internal => "INTERNAL",
        tonic::Code::Unavailable => "UNAVAILABLE",
        tonic::Code::DataLoss => "DATA_LOSS",
        tonic::Code::Unauthenticated => "UNAUTHENTICATED",
    }
}

/// Convert a `prost_types::Struct` to a Python dict.
fn struct_to_py_dict(py: Python<'_>, s: &prost_types::Struct) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in &s.fields {
        dict.set_item(key, prost_value_to_py(py, value)?)?;
    }
    Ok(dict.unbind())
}

/// Convert a `prost_types::Value` to a Python object.
fn prost_value_to_py(py: Python<'_>, value: &prost_types::Value) -> PyResult<Py<PyAny>> {
    use prost_types::value::Kind;
    match &value.kind {
        Some(Kind::NullValue(_)) => Ok(py.None()),
        Some(Kind::NumberValue(n)) => Ok(n.into_pyobject(py)?.into_any().unbind()),
        Some(Kind::StringValue(s)) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Some(Kind::BoolValue(b)) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Some(Kind::StructValue(s)) => Ok(struct_to_py_dict(py, s)?.into_any()),
        Some(Kind::ListValue(list)) => {
            let items: Vec<Py<PyAny>> = list
                .values
                .iter()
                .map(|v| prost_value_to_py(py, v))
                .collect::<PyResult<_>>()?;
            Ok(pyo3::types::PyList::new(py, items)?.into_any().unbind())
        }
        None => Ok(py.None()),
    }
}

/// Convert a Python object to a `prost_types::Value`.
///
/// `None` becomes a `NullValue`, in metadata and filters alike, so the server
/// rejects it the way it rejects a JSON `null` over REST.
fn py_to_prost_value(obj: &Bound<'_, pyo3::PyAny>) -> PyResult<prost_types::Value> {
    use prost_types::value::Kind;

    if obj.is_none() {
        return Ok(prost_types::Value {
            kind: Some(Kind::NullValue(0)),
        });
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(prost_types::Value {
            kind: Some(Kind::BoolValue(b)),
        });
    }
    if let Ok(n) = obj.extract::<f64>() {
        return Ok(prost_types::Value {
            kind: Some(Kind::NumberValue(n)),
        });
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(prost_types::Value {
            kind: Some(Kind::StringValue(s)),
        });
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        return Ok(prost_types::Value {
            kind: Some(Kind::StructValue(py_dict_to_struct(dict)?)),
        });
    }
    if let Ok(list) = obj.cast::<pyo3::types::PyList>() {
        let values: Vec<prost_types::Value> = list
            .iter()
            .map(|item| py_to_prost_value(&item))
            .collect::<PyResult<_>>()?;
        return Ok(prost_types::Value {
            kind: Some(Kind::ListValue(prost_types::ListValue { values })),
        });
    }

    let type_name = obj.get_type().name()?;
    Python::attach(|py| {
        Err(pinecone_value_error(
            py,
            &format!("Unsupported metadata value type: {type_name}"),
        ))
    })
}

/// Convert a Python dict to a `prost_types::Struct`.
fn py_dict_to_struct(dict: &Bound<'_, PyDict>) -> PyResult<prost_types::Struct> {
    let mut fields = std::collections::BTreeMap::new();
    for (key, value) in dict.iter() {
        let key_str: String = key.extract()?;
        fields.insert(key_str, py_to_prost_value(&value)?);
    }
    Ok(prost_types::Struct { fields })
}

/// Convert a proto SparseValues into a Python dict with "indices" and "values" keys.
fn sparse_values_to_py_dict(py: Python<'_>, sv: &proto::SparseValues) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("indices", &sv.indices)?;
    dict.set_item("values", &sv.values)?;
    Ok(dict.unbind())
}

/// Extract sparse values from a Python dict.
fn py_dict_to_sparse_values(dict: &Bound<'_, PyDict>) -> PyResult<proto::SparseValues> {
    let py = dict.py();
    let indices: Vec<u32> = dict
        .get_item("indices")?
        .ok_or_else(|| response_parsing_error(py, "sparse_values missing 'indices'"))?
        .extract()?;
    let values: Vec<f32> = dict
        .get_item("values")?
        .ok_or_else(|| response_parsing_error(py, "sparse_values missing 'values'"))?
        .extract()?;
    Ok(proto::SparseValues { indices, values })
}

/// Convert a proto Vector to a Python dict.
fn vector_to_py_dict(py: Python<'_>, v: &proto::Vector) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &v.id)?;
    dict.set_item("values", &v.values)?;
    if let Some(ref sv) = v.sparse_values {
        dict.set_item("sparse_values", sparse_values_to_py_dict(py, sv)?)?;
    }
    if let Some(ref md) = v.metadata {
        dict.set_item("metadata", struct_to_py_dict(py, md)?)?;
    }
    Ok(dict.unbind())
}

/// Convert a proto ScoredVector to a Python dict.
fn scored_vector_to_py_dict(py: Python<'_>, sv: &proto::ScoredVector) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("id", &sv.id)?;
    dict.set_item("score", sv.score)?;
    dict.set_item("values", &sv.values)?;
    if let Some(ref sparse) = sv.sparse_values {
        dict.set_item("sparse_values", sparse_values_to_py_dict(py, sparse)?)?;
    }
    if let Some(ref md) = sv.metadata {
        dict.set_item("metadata", struct_to_py_dict(py, md)?)?;
    }
    Ok(dict.unbind())
}

/// Convert a proto `NamespaceDescription` to a Python dict.
fn namespace_description_to_py_dict(
    py: Python<'_>,
    ns: &proto::NamespaceDescription,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &ns.name)?;
    dict.set_item("record_count", ns.record_count)?;
    // Unconditional, unlike the two below: `size_bytes` is a non-optional proto
    // `uint64`, so there is no absent-vs-zero signal on the wire to forward.
    dict.set_item("size_bytes", ns.size_bytes)?;
    if let Some(ref schema) = ns.schema {
        let schema_dict = metadata_schema_to_py_dict(py, schema)?;
        dict.set_item("schema", schema_dict)?;
    }
    if let Some(ref indexed) = ns.indexed_fields {
        dict.set_item("indexed_fields", &indexed.fields)?;
    }
    Ok(dict.unbind())
}

/// Convert a proto `MetadataSchema` to a Python dict.
fn metadata_schema_to_py_dict(
    py: Python<'_>,
    schema: &proto::MetadataSchema,
) -> PyResult<Py<PyDict>> {
    let fields_dict = PyDict::new(py);
    for (name, props) in &schema.fields {
        let props_dict = PyDict::new(py);
        props_dict.set_item("filterable", props.filterable)?;
        fields_dict.set_item(name, props_dict)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("fields", fields_dict)?;
    Ok(dict.unbind())
}

/// Convert a Python dict to a proto `MetadataSchema`.
fn py_dict_to_metadata_schema(dict: &Bound<'_, PyDict>) -> PyResult<proto::MetadataSchema> {
    let py = dict.py();
    let fields_obj = dict
        .get_item("fields")?
        .ok_or_else(|| response_parsing_error(py, "schema missing 'fields'"))?;
    let fields_dict = fields_obj.cast::<PyDict>()?;
    let mut fields = std::collections::HashMap::new();
    for (key, value) in fields_dict.iter() {
        let key_str: String = key.extract()?;
        let props_dict = value.cast::<PyDict>()?;
        let filterable: bool = props_dict
            .get_item("filterable")?
            .ok_or_else(|| response_parsing_error(py, "field properties missing 'filterable'"))?
            .extract()?;
        fields.insert(key_str, proto::MetadataFieldProperties { filterable });
    }
    Ok(proto::MetadataSchema { fields })
}

/// Convert a proto `NamespaceAliasDescription` to a Python dict.
///
/// The timestamps become RFC 3339 strings, the form the REST API sends, so both
/// transports decode into the same model. Both are required by the API; a
/// response without one is a malformed response, not an alias without a time.
fn namespace_alias_description_to_py_dict(
    py: Python<'_>,
    alias: &proto::NamespaceAliasDescription,
) -> PyResult<Py<PyDict>> {
    let timestamp = |ts: &Option<prost_types::Timestamp>, field: &str| -> PyResult<String> {
        ts.as_ref().map(ToString::to_string).ok_or_else(|| {
            response_parsing_error(
                py,
                &format!("NamespaceAliasDescription is missing required field '{field}'"),
            )
        })
    };
    let dict = PyDict::new(py);
    dict.set_item("name", &alias.name)?;
    dict.set_item("target_namespace", &alias.target_namespace)?;
    dict.set_item("created_at", timestamp(&alias.created_at, "created_at")?)?;
    dict.set_item("updated_at", timestamp(&alias.updated_at, "updated_at")?)?;
    Ok(dict.unbind())
}

type VectorClient = VectorServiceClient<InterceptedService<Channel, MetadataInterceptor>>;
type AliasClient = NamespaceAliasServiceClient<InterceptedService<Channel, MetadataInterceptor>>;

/// A gRPC channel wrapper exposed to Python.
#[pyclass]
pub struct GrpcChannel {
    /// `None` once `close()` has run; the channel's connection closes when the
    /// last clone of the client drops.
    client: RwLock<Option<VectorClient>>,
    /// The `NamespaceAliasService` stub over the same connection as `client`;
    /// `None` once `close()` has run.
    alias_client: RwLock<Option<AliasClient>>,
    runtime: tokio::runtime::Runtime,
    retry_config: RetryConfig,
}

const CLOSED_CLIENT_MESSAGE: &str = "This client has been closed, so it cannot send requests. \
     Create a new client instead of reusing one after close() or after its with block exits.";

impl GrpcChannel {
    fn client(&self, py: Python<'_>) -> PyResult<VectorClient> {
        let guard = self.client.read().unwrap_or_else(|e| e.into_inner());
        guard
            .clone()
            .ok_or_else(|| pinecone_error(py, CLOSED_CLIENT_MESSAGE))
    }

    fn alias_client(&self, py: Python<'_>) -> PyResult<AliasClient> {
        let guard = self.alias_client.read().unwrap_or_else(|e| e.into_inner());
        guard
            .clone()
            .ok_or_else(|| pinecone_error(py, CLOSED_CLIENT_MESSAGE))
    }

    /// Send one `NamespaceAliasService` rpc with the channel's retry policy and an
    /// optional per-call timeout, releasing the GIL while it is in flight.
    fn call_alias_rpc<Req, Resp, F, Fut>(
        &self,
        py: Python<'_>,
        request: Req,
        timeout_s: Option<f64>,
        rpc: F,
    ) -> PyResult<Resp>
    where
        Req: Clone + Send,
        Resp: Send,
        F: Fn(AliasClient, tonic::Request<Req>) -> Fut + Send + Sync,
        Fut: std::future::Future<Output = Result<tonic::Response<Resp>, tonic::Status>> + Send,
    {
        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.alias_client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert`.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut req = tonic::Request::new(r);
                        if let Some(dur) = timeout {
                            req.set_timeout(dur);
                        }
                        rpc(client.clone(), req)
                    }))
            })
            .map_err(status_to_py_err)?;
        Ok(response.into_inner())
    }
}

#[pymethods]
impl GrpcChannel {
    /// Create a new gRPC channel connected to the given endpoint.
    ///
    /// Args:
    ///     endpoint: The gRPC endpoint URL (e.g. "https://my-index-abc123.svc.pinecone.io:443")
    ///     api_key: The Pinecone API key for authentication.
    ///     api_version: The Pinecone API version string (e.g. "2026-07").
    ///     version: The SDK version string (e.g. "0.1.0") used in the User-Agent header.
    ///     secure: Whether to use TLS encryption (default true).
    ///     timeout_s: Request timeout in seconds (default 20.0).
    ///     connect_timeout_s: Connection timeout in seconds (default 1.0).
    ///     max_retries: Max retry attempts on transient codes (UNAVAILABLE, RESOURCE_EXHAUSTED, ABORTED — default 5, 0 disables).
    ///     backoff_factor_s: Minimum backoff delay floor in seconds between retries (default 0.1).
    ///     max_wait_s: Maximum backoff delay in seconds (default 60.0). Bounds both the
    ///                 jitter path and a server-supplied `grpc-retry-pushback-ms` hint,
    ///                 so lowering it below a realistic pushback value means ignoring
    ///                 what the server asked for.
    ///     source_tag: Optional source tag appended to the User-Agent string.
    ///     proxy_url: Optional HTTP proxy URL (e.g. "http://proxy.example.com:8080").
    ///                When set, gRPC traffic is tunnelled through the proxy via HTTP CONNECT.
    ///                Percent-encoded userinfo ("http://user:pass@host:port") is sent as
    ///                `Proxy-Authorization: Basic ...`.
    ///     on_throttle: Optional Python callable invoked with the host string on every
    ///                  retryable error. Signature: ``(host: str) -> None``. Used by the
    ///                  SDK's adaptive concurrency limiter to self-tune bulk-operation
    ///                  concurrency in response to throttling.
    ///     additional_metadata: ``(name, value)`` pairs sent as metadata on every call,
    ///                  after the SDK's own, so a name the SDK also sends is replaced.
    ///     ca_certs_pem: PEM-encoded CA certificates. When given, the TLS handshake
    ///                  trusts exactly these instead of the system roots, as REST does
    ///                  with ``ssl_ca_certs``.
    ///     proxy_headers: ``(name, value)`` pairs sent on the proxy's CONNECT request.
    #[new]
    #[pyo3(signature = (endpoint, api_key, api_version, version, secure=true, timeout_s=None, connect_timeout_s=None, max_retries=None, backoff_factor_s=None, max_wait_s=None, source_tag=None, proxy_url=None, on_throttle=None, additional_metadata=None, ca_certs_pem=None, proxy_headers=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        endpoint: &str,
        api_key: &str,
        api_version: &str,
        version: &str,
        secure: bool,
        timeout_s: Option<f64>,
        connect_timeout_s: Option<f64>,
        max_retries: Option<u32>,
        backoff_factor_s: Option<f64>,
        max_wait_s: Option<f64>,
        source_tag: Option<&str>,
        proxy_url: Option<&str>,
        on_throttle: Option<Py<PyAny>>,
        additional_metadata: Option<Vec<(String, String)>>,
        ca_certs_pem: Option<Vec<u8>>,
        proxy_headers: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| pinecone_error(py, &format!("Failed to create tokio runtime: {e}")))?;

        let request_timeout = secs_to_duration(py, timeout_s.unwrap_or(20.0), "timeout_s")?;
        let connection_timeout =
            secs_to_duration(py, connect_timeout_s.unwrap_or(1.0), "connect_timeout_s")?;

        let endpoint_with_port = ensure_port(endpoint);

        let user_agent = build_grpc_user_agent(version, source_tag);

        let mut endpoint_builder = Channel::from_shared(endpoint_with_port)
            .map_err(|e| pinecone_value_error(py, &format!("Invalid endpoint: {e}")))?
            .user_agent(&user_agent)
            .map_err(|e| pinecone_value_error(py, &format!("Invalid user agent: {e}")))?
            .timeout(request_timeout)
            .connect_timeout(connection_timeout);

        if secure {
            let tls = match ca_certs_pem {
                Some(pem) => ClientTlsConfig::new().ca_certificate(Certificate::from_pem(pem)),
                None => ClientTlsConfig::new().with_native_roots(),
            };
            endpoint_builder = endpoint_builder
                .tls_config(tls)
                .map_err(|e| pinecone_value_error(py, &format!("Failed to configure TLS: {e}")))?;
        }

        // Use lazy connection — the channel establishes the actual TCP/TLS connection
        // on the first RPC call, not at construction time. This means GrpcIndex
        // construction never fails due to transient network issues; callers discover
        // connectivity problems only when they make an actual request.
        //
        // connect_lazy() must be called within a Tokio runtime context so that
        // hyper-util's TokioExecutor can register its executor. We use runtime.enter()
        // to set the context without actually running any async code.
        let channel = {
            let _guard = runtime.enter();
            if let Some(proxy_url_str) = proxy_url {
                let proxy_dst =
                    parse_proxy_url(proxy_url_str).map_err(|msg| pinecone_value_error(py, &msg))?;
                let headers = proxy_header_map(proxy_headers.as_deref().unwrap_or_default())
                    .map_err(|msg| pinecone_value_error(py, &msg))?;
                endpoint_builder.connect_with_connector_lazy(proxy_tunnel(proxy_dst, headers))
            } else {
                endpoint_builder.connect_lazy()
            }
        };

        let interceptor = MetadataInterceptor::new(
            api_key,
            api_version,
            additional_metadata.as_deref().unwrap_or_default(),
        )
        .map_err(|e| pinecone_value_error(py, &format!("Invalid gRPC metadata: {e}")))?;

        let host = parse_host_from_endpoint(endpoint).unwrap_or_else(|| endpoint.to_string());
        let on_throttle_cb: Option<ThrottleCallback> = on_throttle.map(|py_cb| {
            let cb: ThrottleCallback = Arc::new(move |h: String| {
                Python::attach(|py| {
                    if let Err(e) = py_cb.call1(py, (h,)) {
                        tracing::debug!("on_throttle callback raised, ignoring: {:?}", e);
                    }
                });
            });
            cb
        });
        let defaults = RetryConfig::default();
        let initial_backoff = match backoff_factor_s {
            Some(secs) => secs_to_duration(py, secs, "backoff_factor_s")?,
            None => defaults.initial_backoff,
        };
        let max_backoff = match max_wait_s {
            Some(secs) => secs_to_duration(py, secs, "max_wait_s")?,
            None => defaults.max_backoff,
        };
        let retry_config = RetryConfig {
            max_retries: max_retries.unwrap_or(defaults.max_retries),
            initial_backoff,
            max_backoff,
            on_throttle: on_throttle_cb,
            host,
            ..defaults
        };

        Ok(Self {
            alias_client: RwLock::new(Some(
                NamespaceAliasServiceClient::with_interceptor(channel.clone(), interceptor.clone())
                    .max_decoding_message_size(MAX_MESSAGE_SIZE)
                    .max_encoding_message_size(MAX_MESSAGE_SIZE),
            )),
            client: RwLock::new(Some(
                VectorServiceClient::with_interceptor(channel, interceptor)
                    .max_decoding_message_size(MAX_MESSAGE_SIZE)
                    .max_encoding_message_size(MAX_MESSAGE_SIZE),
            )),
            runtime,
            retry_config,
        })
    }

    /// Close the channel's connection. Later calls raise `PineconeError`.
    ///
    /// Calls already in flight finish first: each holds its own clone of the
    /// client, and the connection closes when the last clone drops.
    fn close(&self) {
        self.client
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.alias_client
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    /// Upsert vectors.
    ///
    /// Args:
    ///     vectors: List of dicts with keys: id, values, sparse_values (optional), metadata (optional)
    ///     namespace: Target namespace (default "")
    ///
    /// Returns:
    ///     Dict with "upserted_count".
    #[pyo3(signature = (vectors, namespace=None, timeout_s=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        vectors: Vec<Bound<'_, PyDict>>,
        namespace: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let mut proto_vectors = Vec::with_capacity(vectors.len());
        for v in &vectors {
            let id: String = v
                .get_item("id")?
                .ok_or_else(|| response_parsing_error(py, "vector missing 'id'"))?
                .extract()?;
            let values: Vec<f32> = v
                .get_item("values")?
                .ok_or_else(|| response_parsing_error(py, "vector missing 'values'"))?
                .extract()?;
            let sparse_values = match v.get_item("sparse_values")? {
                Some(sv) => Some(py_dict_to_sparse_values(&sv.cast_into::<PyDict>()?)?),
                None => None,
            };
            let metadata = match v.get_item("metadata")? {
                Some(md) => Some(py_dict_to_struct(&md.cast_into::<PyDict>()?)?),
                None => None,
            };
            proto_vectors.push(proto::Vector {
                id,
                values,
                sparse_values,
                metadata,
            });
        }

        let request = proto::UpsertRequest {
            vectors: proto_vectors,
            namespace: namespace.unwrap_or("").to_string(),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: this closure's return type is `Result<Response<_>, tonic::Status>`
        // (from `retry_on_transient_request`); the lint fires on the closure itself, not just
        // fn signatures, so the statement-level allow below is load-bearing, not vestigial.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.upsert(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let dict = PyDict::new(py);
        dict.set_item("upserted_count", inner.upserted_count)?;
        Ok(dict.unbind())
    }

    /// Query vectors.
    ///
    /// Args:
    ///     top_k: Number of results to return.
    ///     vector: Query vector (optional).
    ///     id: Query by vector ID (optional).
    ///     namespace: Namespace to query (default "").
    ///     filter: Metadata filter dict (optional).
    ///     include_values: Include vector values in response (default false).
    ///     include_metadata: Include metadata in response (default false).
    ///
    /// Returns:
    ///     Dict with "matches" (list of scored vector dicts) and "namespace".
    #[pyo3(signature = (top_k, vector=None, id=None, namespace=None, filter=None, include_values=false, include_metadata=false, sparse_vector=None, scan_factor=None, max_candidates=None, timeout_s=None))]
    #[allow(clippy::too_many_arguments)]
    fn query(
        &self,
        py: Python<'_>,
        top_k: u32,
        vector: Option<Vec<f32>>,
        id: Option<&str>,
        namespace: Option<&str>,
        filter: Option<Bound<'_, PyDict>>,
        include_values: bool,
        include_metadata: bool,
        sparse_vector: Option<Bound<'_, PyDict>>,
        scan_factor: Option<f32>,
        max_candidates: Option<u32>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let has_vector = vector.as_ref().is_some_and(|v| !v.is_empty());
        let has_id = id.is_some_and(|s| !s.is_empty());
        if has_vector && has_id {
            return Err(pinecone_value_error(
                py,
                "Cannot specify both 'id' and 'vector' in a query",
            ));
        }

        #[allow(deprecated)]
        let request = proto::QueryRequest {
            namespace: namespace.unwrap_or("").to_string(),
            top_k,
            filter: filter.map(|f| py_dict_to_struct(&f)).transpose()?,
            include_values,
            include_metadata,
            queries: vec![],
            vector: vector.unwrap_or_default(),
            sparse_vector: sparse_vector
                .map(|sv| py_dict_to_sparse_values(&sv))
                .transpose()?,
            id: id.unwrap_or("").to_string(),
            scan_factor,
            max_candidates,
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.query(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let matches: Vec<Py<PyDict>> = inner
            .matches
            .iter()
            .map(|m| scored_vector_to_py_dict(py, m))
            .collect::<PyResult<_>>()?;

        let dict = PyDict::new(py);
        dict.set_item("matches", matches)?;
        dict.set_item("namespace", &inner.namespace)?;
        if let Some(usage) = &inner.usage {
            let usage_dict = PyDict::new(py);
            usage_dict.set_item("read_units", usage.read_units)?;
            if let Some(egress_bytes) = usage.egress_bytes {
                usage_dict.set_item("egress_bytes", egress_bytes)?;
            }
            dict.set_item("usage", usage_dict)?;
        }
        Ok(dict.unbind())
    }

    /// Fetch vectors by ID.
    ///
    /// Args:
    ///     ids: List of vector IDs to fetch.
    ///     namespace: Namespace (default "").
    ///
    /// Returns:
    ///     Dict with "vectors" (map of id → vector dict) and "namespace".
    #[pyo3(signature = (ids, namespace=None, timeout_s=None))]
    fn fetch(
        &self,
        py: Python<'_>,
        ids: Vec<String>,
        namespace: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::FetchRequest {
            ids,
            namespace: namespace.unwrap_or("").to_string(),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.fetch(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let vectors_dict = PyDict::new(py);
        for (id, vector) in &inner.vectors {
            vectors_dict.set_item(id, vector_to_py_dict(py, vector)?)?;
        }

        let dict = PyDict::new(py);
        dict.set_item("vectors", vectors_dict)?;
        dict.set_item("namespace", &inner.namespace)?;
        if let Some(usage) = &inner.usage {
            let usage_dict = PyDict::new(py);
            usage_dict.set_item("read_units", usage.read_units)?;
            if let Some(egress_bytes) = usage.egress_bytes {
                usage_dict.set_item("egress_bytes", egress_bytes)?;
            }
            dict.set_item("usage", usage_dict)?;
        }
        Ok(dict.unbind())
    }

    /// Delete vectors.
    ///
    /// Args:
    ///     ids: List of vector IDs to delete (optional).
    ///     delete_all: Delete all vectors in namespace (default false).
    ///     namespace: Namespace (default "").
    ///     filter: Metadata filter dict (optional).
    ///
    /// Returns:
    ///     Empty dict (delete has no response fields).
    #[pyo3(signature = (ids=None, delete_all=false, namespace=None, filter=None, timeout_s=None))]
    fn delete(
        &self,
        py: Python<'_>,
        ids: Option<Vec<String>>,
        delete_all: bool,
        namespace: Option<&str>,
        filter: Option<Bound<'_, PyDict>>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::DeleteRequest {
            ids: ids.unwrap_or_default(),
            delete_all,
            namespace: namespace.unwrap_or("").to_string(),
            filter: filter.map(|f| py_dict_to_struct(&f)).transpose()?,
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        py.detach(|| {
            self.runtime
                .block_on(retry_on_transient_request(&retry_config, request, |r| {
                    let mut c = client.clone();
                    async move {
                        let mut req = tonic::Request::new(r);
                        if let Some(dur) = timeout {
                            req.set_timeout(dur);
                        }
                        c.delete(req).await
                    }
                }))
        })
        .map_err(status_to_py_err)?;

        let dict = PyDict::new(py);
        Ok(dict.unbind())
    }

    /// Update a vector.
    ///
    /// Args:
    ///     id: The unique ID of the vector to update.
    ///     values: New dense vector values (optional).
    ///     sparse_values: New sparse vector values dict with "indices" and "values" keys (optional).
    ///     set_metadata: Metadata dict to set/overwrite (optional).
    ///     namespace: Namespace (default "").
    ///     filter: Metadata filter for bulk update (optional).
    ///     dry_run: If true, return matched count without executing (optional).
    ///
    /// Returns:
    ///     Dict with optional "matched_records" count.
    #[pyo3(signature = (id, values=None, sparse_values=None, set_metadata=None, namespace=None, filter=None, dry_run=None, timeout_s=None))]
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        py: Python<'_>,
        id: &str,
        values: Option<Vec<f32>>,
        sparse_values: Option<Bound<'_, PyDict>>,
        set_metadata: Option<Bound<'_, PyDict>>,
        namespace: Option<&str>,
        filter: Option<Bound<'_, PyDict>>,
        dry_run: Option<bool>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::UpdateRequest {
            id: id.to_string(),
            values: values.unwrap_or_default(),
            sparse_values: sparse_values
                .map(|sv| py_dict_to_sparse_values(&sv))
                .transpose()?,
            set_metadata: set_metadata.map(|md| py_dict_to_struct(&md)).transpose()?,
            namespace: namespace.unwrap_or("").to_string(),
            filter: filter.map(|f| py_dict_to_struct(&f)).transpose()?,
            dry_run,
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.update(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let dict = PyDict::new(py);
        if let Some(matched) = inner.matched_records {
            dict.set_item("matched_records", matched)?;
        }
        Ok(dict.unbind())
    }

    /// List vector IDs.
    ///
    /// Args:
    ///     prefix: ID prefix filter (optional).
    ///     limit: Max number of IDs to return (optional).
    ///     pagination_token: Token to continue a previous listing (optional).
    ///     namespace: Namespace (default "").
    ///
    /// Returns:
    ///     Dict with "vectors" (list of dicts with "id"), optional "pagination" dict,
    ///     "namespace", and optional "usage" dict.
    #[pyo3(signature = (prefix=None, limit=None, pagination_token=None, namespace=None, timeout_s=None))]
    fn list(
        &self,
        py: Python<'_>,
        prefix: Option<&str>,
        limit: Option<u32>,
        pagination_token: Option<&str>,
        namespace: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::ListRequest {
            prefix: prefix.map(|s| s.to_string()),
            limit,
            pagination_token: pagination_token.map(|s| s.to_string()),
            namespace: namespace.unwrap_or("").to_string(),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.list(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let vectors: Vec<Py<PyDict>> = inner
            .vectors
            .iter()
            .map(|item| {
                let d = PyDict::new(py);
                d.set_item("id", &item.id)?;
                Ok(d.unbind())
            })
            .collect::<PyResult<_>>()?;

        let dict = PyDict::new(py);
        dict.set_item("vectors", vectors)?;
        if let Some(ref pag) = inner.pagination {
            let pag_dict = PyDict::new(py);
            pag_dict.set_item("next", &pag.next)?;
            dict.set_item("pagination", pag_dict)?;
        }
        dict.set_item("namespace", &inner.namespace)?;
        if let Some(ref usage) = inner.usage {
            let usage_dict = PyDict::new(py);
            usage_dict.set_item("read_units", usage.read_units)?;
            if let Some(egress_bytes) = usage.egress_bytes {
                usage_dict.set_item("egress_bytes", egress_bytes)?;
            }
            dict.set_item("usage", usage_dict)?;
        }
        Ok(dict.unbind())
    }

    /// Get index statistics.
    ///
    /// Args:
    ///     filter: Metadata filter dict (optional). If present, stats reflect only
    ///             vectors matching the filter.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "namespaces" (map of namespace → {"vector_count"}), "dimension",
    ///     "index_fullness", "total_vector_count", and optional "metric", "vector_type",
    ///     "memory_fullness", "storage_fullness".
    #[pyo3(signature = (filter=None, timeout_s=None))]
    fn describe_index_stats(
        &self,
        py: Python<'_>,
        filter: Option<Bound<'_, PyDict>>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::DescribeIndexStatsRequest {
            filter: filter.map(|f| py_dict_to_struct(&f)).transpose()?,
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.describe_index_stats(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let namespaces_dict = PyDict::new(py);
        for (name, summary) in &inner.namespaces {
            let ns_dict = PyDict::new(py);
            ns_dict.set_item("vector_count", summary.vector_count)?;
            namespaces_dict.set_item(name, ns_dict)?;
        }

        let dict = PyDict::new(py);
        dict.set_item("namespaces", namespaces_dict)?;
        if let Some(dim) = inner.dimension {
            dict.set_item("dimension", dim)?;
        }
        dict.set_item("index_fullness", inner.index_fullness)?;
        dict.set_item("total_vector_count", inner.total_vector_count)?;
        if let Some(ref metric) = inner.metric {
            dict.set_item("metric", metric)?;
        }
        if let Some(ref vt) = inner.vector_type {
            dict.set_item("vector_type", vt)?;
        }
        if let Some(mf) = inner.memory_fullness {
            dict.set_item("memory_fullness", mf)?;
        }
        if let Some(sf) = inner.storage_fullness {
            dict.set_item("storage_fullness", sf)?;
        }
        Ok(dict.unbind())
    }

    /// List namespaces.
    ///
    /// Args:
    ///     pagination_token: Token to continue a previous listing (optional).
    ///     limit: Max number of namespaces to return (optional).
    ///     prefix: Namespace prefix filter (optional).
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "namespaces" (list of namespace description dicts),
    ///     optional "pagination" dict, and "total_count" when the server sends it.
    #[pyo3(signature = (pagination_token=None, limit=None, prefix=None, timeout_s=None))]
    fn list_namespaces(
        &self,
        py: Python<'_>,
        pagination_token: Option<&str>,
        limit: Option<u32>,
        prefix: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::ListNamespacesRequest {
            pagination_token: pagination_token.map(|s| s.to_string()),
            limit,
            prefix: prefix.map(|s| s.to_string()),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.list_namespaces(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let namespaces: Vec<Py<PyDict>> = inner
            .namespaces
            .iter()
            .map(|ns| namespace_description_to_py_dict(py, ns))
            .collect::<PyResult<_>>()?;

        let dict = PyDict::new(py);
        dict.set_item("namespaces", namespaces)?;
        if let Some(ref pag) = inner.pagination {
            let pag_dict = PyDict::new(py);
            pag_dict.set_item("next", &pag.next)?;
            dict.set_item("pagination", pag_dict)?;
        }
        if let Some(total_count) = inner.total_count {
            dict.set_item("total_count", total_count)?;
        }
        Ok(dict.unbind())
    }

    /// Describe a namespace.
    ///
    /// Args:
    ///     namespace: The namespace to describe.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "name", "record_count", "size_bytes", and optional "schema"
    ///     and "indexed_fields".
    #[pyo3(signature = (namespace, timeout_s=None))]
    fn describe_namespace(
        &self,
        py: Python<'_>,
        namespace: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::DescribeNamespaceRequest {
            namespace: namespace.to_string(),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.describe_namespace(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        namespace_description_to_py_dict(py, &inner)
    }

    /// Delete a namespace.
    ///
    /// Args:
    ///     namespace: The namespace to delete.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Empty dict.
    #[pyo3(signature = (namespace, timeout_s=None))]
    fn delete_namespace(
        &self,
        py: Python<'_>,
        namespace: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::DeleteNamespaceRequest {
            namespace: namespace.to_string(),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        py.detach(|| {
            self.runtime
                .block_on(retry_on_transient_request(&retry_config, request, |r| {
                    let mut c = client.clone();
                    async move {
                        let mut req = tonic::Request::new(r);
                        if let Some(dur) = timeout {
                            req.set_timeout(dur);
                        }
                        c.delete_namespace(req).await
                    }
                }))
        })
        .map_err(status_to_py_err)?;

        let dict = PyDict::new(py);
        Ok(dict.unbind())
    }

    /// Create a namespace alias.
    ///
    /// Args:
    ///     name: The name of the alias to create.
    ///     target_namespace: The namespace the alias resolves to.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "name", "target_namespace", "created_at" and "updated_at".
    #[pyo3(signature = (name, target_namespace, timeout_s=None))]
    fn create_namespace_alias(
        &self,
        py: Python<'_>,
        name: &str,
        target_namespace: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::CreateNamespaceAliasRequest {
            name: name.to_string(),
            target_namespace: target_namespace.to_string(),
        };
        let inner = self.call_alias_rpc(py, request, timeout_s, |mut c, req| async move {
            c.create_namespace_alias(req).await
        })?;
        namespace_alias_description_to_py_dict(py, &inner)
    }

    /// Describe a namespace alias.
    ///
    /// Args:
    ///     alias_name: The name of the alias to describe.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "name", "target_namespace", "created_at" and "updated_at".
    #[pyo3(signature = (alias_name, timeout_s=None))]
    fn describe_namespace_alias(
        &self,
        py: Python<'_>,
        alias_name: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::DescribeNamespaceAliasRequest {
            alias_name: alias_name.to_string(),
        };
        let inner = self.call_alias_rpc(py, request, timeout_s, |mut c, req| async move {
            c.describe_namespace_alias(req).await
        })?;
        namespace_alias_description_to_py_dict(py, &inner)
    }

    /// Repoint a namespace alias at a different namespace.
    ///
    /// Args:
    ///     alias_name: The name of the alias to repoint.
    ///     target_namespace: The namespace the alias resolves to after the repoint.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "name", "target_namespace", "created_at" and "updated_at".
    #[pyo3(signature = (alias_name, target_namespace, timeout_s=None))]
    fn repoint_namespace_alias(
        &self,
        py: Python<'_>,
        alias_name: &str,
        target_namespace: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::RepointNamespaceAliasRequest {
            alias_name: alias_name.to_string(),
            target_namespace: target_namespace.to_string(),
        };
        let inner = self.call_alias_rpc(py, request, timeout_s, |mut c, req| async move {
            c.repoint_namespace_alias(req).await
        })?;
        namespace_alias_description_to_py_dict(py, &inner)
    }

    /// Delete a namespace alias.
    ///
    /// Args:
    ///     alias_name: The name of the alias to delete.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     None.
    #[pyo3(signature = (alias_name, timeout_s=None))]
    fn delete_namespace_alias(
        &self,
        py: Python<'_>,
        alias_name: &str,
        timeout_s: Option<f64>,
    ) -> PyResult<()> {
        let request = proto::DeleteNamespaceAliasRequest {
            alias_name: alias_name.to_string(),
        };
        self.call_alias_rpc(py, request, timeout_s, |mut c, req| async move {
            c.delete_namespace_alias(req).await
        })?;
        Ok(())
    }

    /// List namespace aliases (single page).
    ///
    /// Args:
    ///     pagination_token: Token to continue a previous listing (optional).
    ///     limit: Max number of aliases to return (optional).
    ///     prefix: Alias name prefix filter (optional).
    ///     target_namespace: Return only aliases resolving to this namespace (optional).
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "namespace_aliases" (list of alias description dicts),
    ///     optional "pagination" dict, and "total_count" when the server sends it.
    #[pyo3(signature = (pagination_token=None, limit=None, prefix=None, target_namespace=None, timeout_s=None))]
    fn list_namespace_aliases(
        &self,
        py: Python<'_>,
        pagination_token: Option<&str>,
        limit: Option<u32>,
        prefix: Option<&str>,
        target_namespace: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::ListNamespaceAliasesRequest {
            pagination_token: pagination_token.map(str::to_string),
            limit,
            prefix: prefix.map(str::to_string),
            target_namespace: target_namespace.map(str::to_string),
        };
        let inner = self.call_alias_rpc(py, request, timeout_s, |mut c, req| async move {
            c.list_namespace_aliases(req).await
        })?;

        let aliases: Vec<Py<PyDict>> = inner
            .namespace_aliases
            .iter()
            .map(|alias| namespace_alias_description_to_py_dict(py, alias))
            .collect::<PyResult<_>>()?;
        let dict = PyDict::new(py);
        dict.set_item("namespace_aliases", aliases)?;
        if let Some(ref pag) = inner.pagination {
            let pag_dict = PyDict::new(py);
            pag_dict.set_item("next", &pag.next)?;
            dict.set_item("pagination", pag_dict)?;
        }
        if let Some(total_count) = inner.total_count {
            dict.set_item("total_count", total_count)?;
        }
        Ok(dict.unbind())
    }

    /// Create a namespace.
    ///
    /// Args:
    ///     name: The name of the namespace to create.
    ///     schema: Optional metadata schema dict with "fields" mapping field names
    ///             to {"filterable": bool}.
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "name", "record_count", "size_bytes", and optional "schema"
    ///     and "indexed_fields".
    #[pyo3(signature = (name, schema=None, timeout_s=None))]
    fn create_namespace(
        &self,
        py: Python<'_>,
        name: &str,
        schema: Option<Bound<'_, PyDict>>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let metadata_schema = schema.map(|s| py_dict_to_metadata_schema(&s)).transpose()?;

        let request = proto::CreateNamespaceRequest {
            name: name.to_string(),
            schema: metadata_schema,
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.create_namespace(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        namespace_description_to_py_dict(py, &inner)
    }

    /// Fetch vectors by metadata filter.
    ///
    /// Args:
    ///     namespace: Namespace to fetch from (default "").
    ///     filter: Metadata filter dict (optional).
    ///     limit: Max number of vectors to return (optional).
    ///     pagination_token: Token to continue a previous listing (optional).
    ///     timeout_s: Per-call timeout in seconds. None uses the client-level default.
    ///
    /// Returns:
    ///     Dict with "vectors" (map of id → vector dict), "namespace",
    ///     optional "usage" dict, and optional "pagination" dict.
    #[pyo3(signature = (namespace=None, filter=None, limit=None, pagination_token=None, timeout_s=None))]
    fn fetch_by_metadata(
        &self,
        py: Python<'_>,
        namespace: Option<&str>,
        filter: Option<Bound<'_, PyDict>>,
        limit: Option<u32>,
        pagination_token: Option<&str>,
        timeout_s: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let request = proto::FetchByMetadataRequest {
            namespace: namespace.unwrap_or("").to_string(),
            filter: filter.map(|f| py_dict_to_struct(&f)).transpose()?,
            limit,
            pagination_token: pagination_token.map(|s| s.to_string()),
        };

        let timeout = timeout_s
            .map(|secs| secs_to_duration(py, secs, "timeout_s"))
            .transpose()?;
        let client = self.client(py)?;
        let retry_config = self.retry_config.clone();
        // result_large_err: same closure-return pattern as the first site in `upsert` above.
        #[allow(clippy::result_large_err)]
        let response = py
            .detach(|| {
                self.runtime
                    .block_on(retry_on_transient_request(&retry_config, request, |r| {
                        let mut c = client.clone();
                        async move {
                            let mut req = tonic::Request::new(r);
                            if let Some(dur) = timeout {
                                req.set_timeout(dur);
                            }
                            c.fetch_by_metadata(req).await
                        }
                    }))
            })
            .map_err(status_to_py_err)?;

        let inner = response.into_inner();
        let vectors_dict = PyDict::new(py);
        for (id, vector) in &inner.vectors {
            vectors_dict.set_item(id, vector_to_py_dict(py, vector)?)?;
        }

        let dict = PyDict::new(py);
        dict.set_item("vectors", vectors_dict)?;
        dict.set_item("namespace", &inner.namespace)?;
        if let Some(ref usage) = inner.usage {
            let usage_dict = PyDict::new(py);
            usage_dict.set_item("read_units", usage.read_units)?;
            if let Some(egress_bytes) = usage.egress_bytes {
                usage_dict.set_item("egress_bytes", egress_bytes)?;
            }
            dict.set_item("usage", usage_dict)?;
        }
        if let Some(ref pag) = inner.pagination {
            let pag_dict = PyDict::new(py);
            pag_dict.set_item("next", &pag.next)?;
            dict.set_item("pagination", pag_dict)?;
        }
        Ok(dict.unbind())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::time::Duration;
    use tonic::service::Interceptor;

    #[test]
    fn redact_url_userinfo_masks_credentials() {
        assert_eq!(
            redact_url_userinfo("http://user:SENTINEL-SECRET-1234@proxy:8080/path"),
            "http://***@proxy:8080/path"
        );
        assert_eq!(redact_url_userinfo("http://proxy:8080/a@b"), "http://***@b");
        assert_eq!(
            redact_url_userinfo("http://proxy:8080"),
            "http://proxy:8080"
        );
    }

    #[test]
    fn parse_proxy_url_accepts_only_http() {
        for url in [
            "http://proxy:8080",
            "HTTP://user:pass@proxy:8080",
            "Http://[::1]:8080",
        ] {
            assert!(parse_proxy_url(url).is_ok(), "input: {url}");
        }
        for url in [
            "https://user:SENTINEL-SECRET-1234@proxy:443",
            "socks5://user:SENTINEL-SECRET-1234@proxy:1080",
            "socks5h://proxy:1080",
            "ftp://user:SENTINEL-SECRET-1234@proxy:21",
            "user:SENTINEL-SECRET-1234@proxy:8080",
            "proxy:8080",
        ] {
            let err = parse_proxy_url(url).expect_err(url);
            assert!(
                err.starts_with("gRPC supports only http:// proxies; got '"),
                "{err}"
            );
            assert!(!err.contains("SENTINEL-SECRET-1234"), "{err}");
        }
    }

    #[test]
    fn redact_proxy_url_hides_unparsed_and_encoded_separators() {
        for url in [
            "http://u:SENTINEL-SECRET-1234%40proxy:3128",
            "http://u:SENTINEL-SECRET-1234\u{ff20}proxy:3128",
            "http://u:SENTINEL SECRET/x@proxy:3128",
        ] {
            let parsed = url.parse::<http::Uri>().ok();
            let redacted = redact_proxy_url(url, parsed.as_ref());
            assert_eq!(redacted, "http://***", "input: {url}");
        }
        let url = "https://u:SENTINEL-SECRET-1234@proxy:443";
        let parsed = url.parse::<http::Uri>().ok();
        assert_eq!(
            redact_proxy_url(url, parsed.as_ref()),
            "https://***@proxy:443"
        );
        let err = parse_proxy_url(url).unwrap_err();
        assert!(!err.contains("SENTINEL"), "{err}");
        assert!(err.ends_with(GRPC_PROXY_REMEDY), "{err}");
    }

    #[test]
    fn redact_url_userinfo_edge_cases() {
        for (url, expected) in [
            ("http://user:pa#ss@proxy:8080", "http://***@proxy:8080"),
            ("http://user:pa/ss@proxy:8080", "http://***@proxy:8080"),
            ("http://user:pa?ss@proxy:8080", "http://***@proxy:8080"),
            ("http://user:pa ss/x@proxy:8080", "http://***@proxy:8080"),
            (
                "user:pass@proxy:8080/?next=http://x",
                "***@proxy:8080/?next=http://x",
            ),
            ("http://user:p@ss@proxy:8080", "http://***@proxy:8080"),
            ("http://user:p%40ss@proxy:8080", "http://***@proxy:8080"),
            ("http://user@proxy:8080", "http://***@proxy:8080"),
            ("user:pass@proxy:8080", "***@proxy:8080"),
            ("http://user:pass@[::1]:8080", "http://***@[::1]:8080"),
            (
                "http://user:pass@[fe80::1%25en0]:8080",
                "http://***@[fe80::1%25en0]:8080",
            ),
            ("HTTP://user:pass@proxy:8080", "HTTP://***@proxy:8080"),
            ("socks5://user:pass@proxy:1080", "socks5://***@proxy:1080"),
            ("http://[::1]:8080", "http://[::1]:8080"),
        ] {
            assert_eq!(redact_url_userinfo(url), expected, "input: {url}");
        }
    }

    fn size_bytes_through_converter(size_bytes: u64) -> u64 {
        Python::initialize();
        Python::attach(|py| {
            let ns = proto::NamespaceDescription {
                name: "movies-en".to_string(),
                record_count: 42,
                size_bytes,
                ..Default::default()
            };
            let dict = namespace_description_to_py_dict(py, &ns).expect("converter succeeds");
            dict.bind(py)
                .get_item("size_bytes")
                .expect("lookup succeeds")
                .expect("size_bytes is always emitted")
                .extract::<u64>()
                .expect("size_bytes extracts as u64")
        })
    }

    #[test]
    fn namespace_description_to_py_dict_emits_zero_size_bytes() {
        assert_eq!(size_bytes_through_converter(0), 0);
    }

    #[test]
    fn namespace_description_to_py_dict_does_not_truncate_size_bytes() {
        for value in [
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
            1_099_511_627_776,
            u64::MAX - 1,
            u64::MAX,
        ] {
            assert_eq!(
                size_bytes_through_converter(value),
                value,
                "size_bytes {value} truncated crossing the PyO3 boundary"
            );
        }
    }

    #[test]
    fn namespace_description_to_py_dict_emits_the_full_key_set() {
        Python::initialize();
        Python::attach(|py| {
            let ns = proto::NamespaceDescription {
                name: "movies-en".to_string(),
                record_count: 42,
                size_bytes: 1_048_576,
                schema: Some(proto::MetadataSchema {
                    fields: std::collections::HashMap::new(),
                }),
                indexed_fields: Some(proto::IndexedFields {
                    fields: vec!["genre".to_string(), "year".to_string()],
                }),
            };
            let dict = namespace_description_to_py_dict(py, &ns).expect("converter succeeds");
            let bound = dict.bind(py);
            let mut keys: Vec<String> = bound
                .keys()
                .iter()
                .map(|k| k.extract::<String>().expect("keys are strings"))
                .collect();
            keys.sort();
            assert_eq!(
                keys,
                [
                    "indexed_fields",
                    "name",
                    "record_count",
                    "schema",
                    "size_bytes"
                ]
            );
            assert_eq!(
                bound
                    .get_item("indexed_fields")
                    .unwrap()
                    .unwrap()
                    .extract::<Vec<String>>()
                    .expect("indexed_fields is a bare list of names"),
                ["genre", "year"]
            );
        });
    }

    #[test]
    fn namespace_description_to_py_dict_omits_absent_optionals() {
        Python::initialize();
        Python::attach(|py| {
            let dict =
                namespace_description_to_py_dict(py, &proto::NamespaceDescription::default())
                    .expect("converter succeeds");
            let bound = dict.bind(py);
            let mut keys: Vec<String> = bound
                .keys()
                .iter()
                .map(|k| k.extract::<String>().expect("keys are strings"))
                .collect();
            keys.sort();
            assert_eq!(keys, ["name", "record_count", "size_bytes"]);
        });
    }

    #[test]
    fn none_in_metadata_becomes_null_value() {
        use prost_types::value::Kind;
        Python::initialize();
        Python::attach(|py| {
            let dict = PyDict::new(py);
            dict.set_item("tag", py.None()).unwrap();
            dict.set_item("genre", "comedy").unwrap();

            let s = py_dict_to_struct(&dict).unwrap();
            assert_eq!(s.fields.len(), 2);
            assert!(matches!(s.fields["tag"].kind, Some(Kind::NullValue(_))));
        });
    }

    #[test]
    fn none_in_nested_dicts_and_lists_becomes_null_value() {
        use prost_types::value::Kind;
        Python::initialize();
        Python::attach(|py| {
            let inner = PyDict::new(py);
            inner.set_item("gone", py.None()).unwrap();
            let items: Vec<Py<PyAny>> = vec![
                "a".into_pyobject(py).unwrap().into_any().unbind(),
                py.None(),
            ];
            let outer = PyDict::new(py);
            outer.set_item("nested", inner).unwrap();
            outer
                .set_item("tags", pyo3::types::PyList::new(py, items).unwrap())
                .unwrap();

            let s = py_dict_to_struct(&outer).unwrap();
            let Some(Kind::StructValue(ref nested)) = s.fields["nested"].kind else {
                panic!("nested dict should convert to a StructValue");
            };
            assert!(matches!(
                nested.fields["gone"].kind,
                Some(Kind::NullValue(_))
            ));
            let Some(Kind::ListValue(ref lv)) = s.fields["tags"].kind else {
                panic!("list should convert to a ListValue");
            };
            assert!(matches!(lv.values[1].kind, Some(Kind::NullValue(_))));
        });
    }

    #[test]
    fn normalize_source_tag_lowercases_and_strips() {
        assert_eq!(normalize_source_tag("MyApp"), "myapp");
        assert_eq!(normalize_source_tag("My App"), "my_app");
        assert_eq!(normalize_source_tag("my-app!@#v2"), "myappv2");
        assert_eq!(normalize_source_tag("tag:value"), "tag:value");
        assert_eq!(normalize_source_tag("HELLO WORLD 123"), "hello_world_123");
    }

    #[test]
    fn normalize_source_tag_empty_input() {
        assert_eq!(normalize_source_tag(""), "");
        assert_eq!(normalize_source_tag("!!!"), "");
    }

    #[test]
    fn build_grpc_user_agent_without_source_tag() {
        let ua = build_grpc_user_agent("1.2.3", None);
        assert_eq!(ua, "python-client[grpc]/1.2.3");
    }

    #[test]
    fn build_grpc_user_agent_with_source_tag() {
        let ua = build_grpc_user_agent("1.2.3", Some("My App"));
        assert_eq!(ua, "python-client[grpc]/1.2.3 source_tag:my_app");
    }

    #[test]
    fn build_grpc_user_agent_with_empty_source_tag() {
        let ua = build_grpc_user_agent("1.2.3", Some(""));
        assert_eq!(ua, "python-client[grpc]/1.2.3");
    }

    #[test]
    fn build_grpc_user_agent_with_special_chars_source_tag() {
        let ua = build_grpc_user_agent("0.1.0", Some("My-App!@#v2"));
        assert_eq!(ua, "python-client[grpc]/0.1.0 source_tag:myappv2");
    }

    #[test]
    fn interceptor_attaches_all_metadata_headers() {
        let mut interceptor = MetadataInterceptor::new("test-api-key-123", "2026-07", &[]).unwrap();
        let request = tonic::Request::new(());
        let result = interceptor.call(request).unwrap();
        let metadata = result.metadata();

        assert_eq!(
            metadata.get("api-key").unwrap().to_str().unwrap(),
            "test-api-key-123"
        );
        assert_eq!(
            metadata
                .get("x-pinecone-api-version")
                .unwrap()
                .to_str()
                .unwrap(),
            "2026-07"
        );

        let request_id = metadata.get("x-request-id").unwrap().to_str().unwrap();
        // Validate UUID v4 format (8-4-4-4-12 hex chars)
        assert_eq!(request_id.len(), 36);
        assert!(uuid::Uuid::parse_str(request_id).is_ok());
    }

    #[test]
    fn tls_enabled_endpoint_builder_succeeds() {
        // Verify that configuring TLS on a valid endpoint does not error
        let endpoint = Channel::from_shared("https://example.pinecone.io:443".to_string())
            .expect("valid endpoint");
        let result = endpoint.tls_config(ClientTlsConfig::new());
        assert!(
            result.is_ok(),
            "TLS config should succeed on a valid endpoint"
        );
    }

    #[test]
    fn insecure_endpoint_builder_succeeds() {
        // Verify that creating an endpoint without TLS config does not error
        let endpoint = Channel::from_shared("http://localhost:5080".to_string());
        assert!(
            endpoint.is_ok(),
            "Insecure endpoint should be constructable"
        );
    }

    #[test]
    fn default_timeouts_are_applied() {
        // Verify that endpoint builder accepts default timeout values without error.
        // Default: request timeout = 20s, connection timeout = 1s.
        let endpoint = Channel::from_shared("https://example.pinecone.io:443".to_string())
            .expect("valid endpoint")
            .timeout(Duration::from_secs_f64(20.0))
            .connect_timeout(Duration::from_secs_f64(1.0));
        // If timeouts were invalid, the builder methods would panic or error.
        // Verify TLS still works after timeouts are set.
        let result = endpoint.tls_config(ClientTlsConfig::new());
        assert!(
            result.is_ok(),
            "Endpoint with default timeouts should be configurable"
        );
    }

    #[test]
    fn custom_timeouts_are_accepted() {
        // Verify that custom timeout values are accepted.
        let endpoint = Channel::from_shared("https://example.pinecone.io:443".to_string())
            .expect("valid endpoint")
            .timeout(Duration::from_secs_f64(60.0))
            .connect_timeout(Duration::from_secs_f64(5.0));
        let result = endpoint.tls_config(ClientTlsConfig::new());
        assert!(
            result.is_ok(),
            "Endpoint with custom timeouts should be configurable"
        );
    }

    #[test]
    fn fractional_timeouts_are_accepted() {
        // Verify that fractional second timeouts work correctly.
        let endpoint = Channel::from_shared("https://example.pinecone.io:443".to_string())
            .expect("valid endpoint")
            .timeout(Duration::from_secs_f64(0.5))
            .connect_timeout(Duration::from_secs_f64(0.1));
        let result = endpoint.tls_config(ClientTlsConfig::new());
        assert!(
            result.is_ok(),
            "Endpoint with fractional timeouts should be configurable"
        );
    }

    #[test]
    fn grpc_code_name_covers_all_variants() {
        // Verify that every tonic::Code variant has a human-readable name.
        let codes = vec![
            (tonic::Code::Ok, "OK"),
            (tonic::Code::Cancelled, "CANCELLED"),
            (tonic::Code::Unknown, "UNKNOWN"),
            (tonic::Code::InvalidArgument, "INVALID_ARGUMENT"),
            (tonic::Code::DeadlineExceeded, "DEADLINE_EXCEEDED"),
            (tonic::Code::NotFound, "NOT_FOUND"),
            (tonic::Code::AlreadyExists, "ALREADY_EXISTS"),
            (tonic::Code::PermissionDenied, "PERMISSION_DENIED"),
            (tonic::Code::ResourceExhausted, "RESOURCE_EXHAUSTED"),
            (tonic::Code::FailedPrecondition, "FAILED_PRECONDITION"),
            (tonic::Code::Aborted, "ABORTED"),
            (tonic::Code::OutOfRange, "OUT_OF_RANGE"),
            (tonic::Code::Unimplemented, "UNIMPLEMENTED"),
            (tonic::Code::Internal, "INTERNAL"),
            (tonic::Code::Unavailable, "UNAVAILABLE"),
            (tonic::Code::DataLoss, "DATA_LOSS"),
            (tonic::Code::Unauthenticated, "UNAUTHENTICATED"),
        ];
        for (code, expected_name) in codes {
            assert_eq!(grpc_code_name(code), expected_name);
        }
    }

    #[test]
    fn grpc_code_to_http_status_maps_api_error_codes() {
        // ApiError subclasses should get an HTTP status code.
        assert_eq!(grpc_code_to_http_status(tonic::Code::NotFound), Some(404));
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::AlreadyExists),
            Some(409)
        );
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::Unauthenticated),
            Some(401)
        );
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::PermissionDenied),
            Some(403)
        );
        assert_eq!(grpc_code_to_http_status(tonic::Code::Internal), Some(500));
        assert_eq!(grpc_code_to_http_status(tonic::Code::Unknown), Some(500));
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::InvalidArgument),
            Some(400)
        );
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::ResourceExhausted),
            Some(429)
        );
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::FailedPrecondition),
            Some(412)
        );
    }

    #[test]
    fn grpc_code_to_http_status_returns_none_for_non_api_errors() {
        // Non-ApiError exception types (no status_code) should return None.
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::DeadlineExceeded),
            None
        );
        assert_eq!(grpc_code_to_http_status(tonic::Code::Unavailable), None);
        assert_eq!(grpc_code_to_http_status(tonic::Code::Ok), None);
    }

    #[test]
    fn grpc_code_to_http_status_matches_the_rest_status_for_the_same_error() {
        assert_eq!(grpc_code_to_http_status(tonic::Code::Aborted), Some(409));
        assert_eq!(grpc_code_to_http_status(tonic::Code::OutOfRange), Some(400));
        assert_eq!(
            grpc_code_to_http_status(tonic::Code::Unimplemented),
            Some(501)
        );
        assert_eq!(grpc_code_to_http_status(tonic::Code::DataLoss), Some(500));
        assert_eq!(grpc_code_to_http_status(tonic::Code::Cancelled), Some(499));
    }

    #[test]
    fn grpc_code_name_is_used_as_error_code() {
        // Verify grpc_code_name returns the string that becomes code in exceptions.
        assert_eq!(grpc_code_name(tonic::Code::NotFound), "NOT_FOUND");
        assert_eq!(
            grpc_code_name(tonic::Code::InvalidArgument),
            "INVALID_ARGUMENT"
        );
        assert_eq!(grpc_code_name(tonic::Code::Unavailable), "UNAVAILABLE");
        assert_eq!(
            grpc_code_name(tonic::Code::DeadlineExceeded),
            "DEADLINE_EXCEEDED"
        );
        assert_eq!(
            grpc_code_name(tonic::Code::ResourceExhausted),
            "RESOURCE_EXHAUSTED"
        );
    }

    #[test]
    fn interceptor_sends_additional_metadata_and_lets_it_replace_the_sdks() {
        let extra = [
            ("X-Team".to_string(), "search".to_string()),
            ("Api-Key".to_string(), "override".to_string()),
        ];
        let mut interceptor = MetadataInterceptor::new("key", "2026-07", &extra).unwrap();
        let result = interceptor.call(tonic::Request::new(())).unwrap();
        let metadata = result.metadata();
        assert_eq!(metadata.get("x-team").unwrap().to_str().unwrap(), "search");
        let api_keys: Vec<_> = metadata.get_all("api-key").iter().collect();
        assert_eq!(api_keys.len(), 1);
        assert_eq!(api_keys[0].to_str().unwrap(), "override");
    }

    #[test]
    fn interceptor_sends_bin_headers_as_binary_metadata() {
        let extra = [("X-Trace-Bin".to_string(), "trace\u{1}bytes".to_string())];
        let mut interceptor = MetadataInterceptor::new("key", "2026-07", &extra).unwrap();
        let result = interceptor.call(tonic::Request::new(())).unwrap();
        let value = result.metadata().get_bin("x-trace-bin").unwrap();
        assert_eq!(value.to_bytes().unwrap().as_ref(), b"trace\x01bytes");
        let (metadata, _, _) = result.into_parts();
        let headers = metadata.into_headers();
        let wire = headers.get("x-trace-bin").unwrap().to_str().unwrap();
        assert_eq!(
            base64::engine::general_purpose::STANDARD_NO_PAD
                .decode(wire)
                .unwrap(),
            b"trace\x01bytes"
        );
    }

    #[test]
    fn interceptor_rejects_invalid_additional_metadata() {
        let bad_name = [("bad name".to_string(), "v".to_string())];
        let err = MetadataInterceptor::new("key", "2026-07", &bad_name)
            .err()
            .unwrap();
        assert!(err.contains("\"bad name\""), "{err}");
        let bad_value = [("x-ok".to_string(), "line\nbreak".to_string())];
        let err = MetadataInterceptor::new("key", "2026-07", &bad_value)
            .err()
            .unwrap();
        assert!(err.contains("\"x-ok\""), "{err}");
    }

    #[test]
    fn each_call_gets_distinct_request_id() {
        let mut interceptor = MetadataInterceptor::new("key", "2026-07", &[]).unwrap();
        let mut ids = HashSet::new();

        for _ in 0..100 {
            let request = tonic::Request::new(());
            let result = interceptor.call(request).unwrap();
            let request_id = result
                .metadata()
                .get("x-request-id")
                .unwrap()
                .to_str()
                .unwrap()
                .to_string();
            ids.insert(request_id);
        }

        assert_eq!(ids.len(), 100, "All 100 request IDs should be unique");
    }

    #[test]
    fn ensure_port_appends_443_when_no_port() {
        assert_eq!(
            ensure_port("https://my-index.svc.pinecone.io"),
            "https://my-index.svc.pinecone.io:443"
        );
    }

    #[test]
    fn ensure_port_preserves_existing_port() {
        assert_eq!(
            ensure_port("https://my-index.svc.pinecone.io:8443"),
            "https://my-index.svc.pinecone.io:8443"
        );
        assert_eq!(
            ensure_port("https://my-index.svc.pinecone.io:443"),
            "https://my-index.svc.pinecone.io:443"
        );
    }

    #[test]
    fn ensure_port_handles_http_scheme() {
        assert_eq!(ensure_port("http://localhost"), "http://localhost:443");
        assert_eq!(
            ensure_port("http://localhost:5080"),
            "http://localhost:5080"
        );
    }

    #[test]
    fn ensure_port_preserves_path() {
        assert_eq!(
            ensure_port("https://my-index.svc.pinecone.io/some/path"),
            "https://my-index.svc.pinecone.io:443/some/path"
        );
    }

    #[test]
    fn ensure_port_no_scheme_passthrough() {
        // If there's no scheme, return as-is (shouldn't happen in practice)
        assert_eq!(
            ensure_port("my-index.svc.pinecone.io"),
            "my-index.svc.pinecone.io"
        );
    }

    #[test]
    fn max_message_size_constant_is_128mb() {
        assert_eq!(MAX_MESSAGE_SIZE, 128 * 1024 * 1024);
        assert_eq!(MAX_MESSAGE_SIZE, 134_217_728);
    }

    #[test]
    fn test_channel_creates_without_proxy() {
        // Verify the default path (no proxy) configures an endpoint successfully.
        let endpoint = Channel::from_shared("https://example.pinecone.io:443".to_string())
            .expect("valid endpoint");
        let result = endpoint.tls_config(ClientTlsConfig::new());
        assert!(
            result.is_ok(),
            "Endpoint without proxy should configure TLS successfully"
        );
    }

    #[test]
    fn test_channel_accepts_proxy_url() {
        // Verify that a valid proxy URL is parsed correctly and a Tunnel connector
        // can be created from it — this is the configuration path that GrpcChannel::new()
        // exercises when proxy_url is Some.
        let proxy_url = "http://proxy.example.com:8080";
        let proxy_dst: http::Uri = proxy_url.parse().expect("valid proxy URL");
        assert_eq!(proxy_dst.host(), Some("proxy.example.com"));
        assert_eq!(proxy_dst.port_u16(), Some(8080));

        let mut http_connector = HttpConnector::new();
        http_connector.enforce_http(false);
        // Constructing the Tunnel connector must not panic or error.
        let _tunnel = Tunnel::new(proxy_dst, http_connector);
    }

    fn basic_auth(proxy_url: &str) -> Option<String> {
        proxy_basic_auth(&proxy_url.parse().unwrap()).map(|v| v.to_str().unwrap().to_string())
    }

    #[test]
    fn proxy_basic_auth_decodes_userinfo() {
        // base64("proxyuser:s3cret")
        assert_eq!(
            basic_auth("http://proxyuser:s3cret@proxy:8080").as_deref(),
            Some("Basic cHJveHl1c2VyOnMzY3JldA==")
        );
        // base64("us@r:p:ss w") — percent-decoded, split on the first ':'
        assert_eq!(
            basic_auth("http://us%40r:p%3Ass%20w@proxy:8080").as_deref(),
            Some("Basic dXNAcjpwOnNzIHc=")
        );
        // base64("proxyuser:")
        assert_eq!(
            basic_auth("http://proxyuser@proxy:8080").as_deref(),
            Some("Basic cHJveHl1c2VyOg==")
        );
        assert_eq!(basic_auth("http://proxy:8080"), None);
    }

    /// Open a tunnel through a one-shot fake proxy and return the CONNECT request it saw.
    async fn captured_connect(proxy_userinfo: &str, extra_headers: &[(String, String)]) -> String {
        use std::io::{BufRead, BufReader, Write};
        use tonic::codegen::Service;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let proxy = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut request = String::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                request.push_str(&line);
            }
            reader
                .get_mut()
                .write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")
                .unwrap();
            request
        });

        let proxy_dst = format!("http://{proxy_userinfo}127.0.0.1:{port}")
            .parse()
            .unwrap();
        let mut tunnel = proxy_tunnel(proxy_dst, proxy_header_map(extra_headers).unwrap());
        tunnel
            .call("http://idx.svc.example.test:443".parse().unwrap())
            .await
            .expect("tunnel established");
        proxy.join().unwrap()
    }

    fn proxy_authorization(request: &str) -> Vec<&str> {
        request
            .lines()
            .filter_map(|line| {
                let (name, value) = line.split_once(": ")?;
                name.eq_ignore_ascii_case("proxy-authorization")
                    .then_some(value)
            })
            .collect()
    }

    #[tokio::test]
    async fn tunnel_sends_basic_auth_from_proxy_url() {
        let request = captured_connect("proxyuser:s3cret@", &[]).await;
        assert!(request.starts_with("CONNECT idx.svc.example.test:443 HTTP/1.1\r\n"));
        assert_eq!(
            proxy_authorization(&request),
            ["Basic cHJveHl1c2VyOnMzY3JldA=="]
        );
    }

    #[tokio::test]
    async fn tunnel_decodes_percent_encoded_credentials() {
        let request = captured_connect("us%40r:p%3Ass%20w@", &[]).await;
        assert_eq!(proxy_authorization(&request), ["Basic dXNAcjpwOnNzIHc="]);
    }

    fn header_values<'a>(request: &'a str, name: &str) -> Vec<&'a str> {
        request
            .lines()
            .filter_map(|line| {
                let (n, value) = line.split_once(": ")?;
                n.eq_ignore_ascii_case(name).then_some(value)
            })
            .collect()
    }

    #[tokio::test]
    async fn tunnel_sends_proxy_headers() {
        let headers = [("X-Proxy-Team".to_string(), "search".to_string())];
        let request = captured_connect("", &headers).await;
        assert_eq!(header_values(&request, "x-proxy-team"), ["search"]);
        assert!(proxy_authorization(&request).is_empty(), "{request}");
    }

    #[tokio::test]
    async fn tunnel_url_credentials_win_over_a_proxy_authorization_header() {
        let headers = [
            (
                "Proxy-Authorization".to_string(),
                "Bearer from-headers".to_string(),
            ),
            ("X-Proxy-Team".to_string(), "search".to_string()),
        ];
        let request = captured_connect("proxyuser:s3cret@", &headers).await;
        assert_eq!(
            proxy_authorization(&request),
            ["Basic cHJveHl1c2VyOnMzY3JldA=="]
        );
        assert_eq!(header_values(&request, "x-proxy-team"), ["search"]);
    }

    #[test]
    fn proxy_header_map_rejects_invalid_headers() {
        let err = proxy_header_map(&[("bad name".to_string(), "v".to_string())]).unwrap_err();
        assert!(err.contains("\"bad name\""), "{err}");
        let err = proxy_header_map(&[("x-ok".to_string(), "a\nb".to_string())]).unwrap_err();
        assert!(err.contains("\"x-ok\""), "{err}");
    }

    #[tokio::test]
    async fn tunnel_without_userinfo_sends_no_auth() {
        let request = captured_connect("", &[]).await;
        assert!(proxy_authorization(&request).is_empty(), "{request}");
    }

    #[test]
    fn secs_to_duration_rejects_negative() {
        // secs_to_duration delegates to try_from_secs_f64; verify that returns Err.
        assert!(Duration::try_from_secs_f64(-1.0).is_err());
    }

    #[test]
    fn secs_to_duration_rejects_nan_and_inf() {
        assert!(Duration::try_from_secs_f64(f64::NAN).is_err());
        assert!(Duration::try_from_secs_f64(f64::INFINITY).is_err());
    }

    #[test]
    fn secs_to_duration_accepts_zero_and_positive() {
        assert!(Duration::try_from_secs_f64(0.0).is_ok());
        assert!(Duration::try_from_secs_f64(0.5).is_ok());
        assert!(Duration::try_from_secs_f64(60.0).is_ok());
    }

    // Verify that `tonic::Code::Cancelled` with message "Timeout expired" routes to the same
    // exception class as `DeadlineExceeded`. This guards the fix for the tonic behaviour where
    // per-request `req.set_timeout()` expiry is surfaced as `Status::cancelled("Timeout expired")`
    // rather than `Status::deadline_exceeded(...)`.
    // Stands in for the `pinecone.errors` module (under a fake `pinecone` package) so these tests run under `cargo test` with no
    // project venv. Each class records the positional args and kwargs it was built with.
    // This proves which class name and arguments `status_to_py_err` picks for a status;
    // it does not prove the real Python classes accept them (the e2e tests in
    // tests/unit/grpc/test_status_to_py_err_e2e.py cover that).
    const FAKE_ERRORS_MODULE: &std::ffi::CStr = c"
class _Recorded(Exception):
    def __init__(self, *args, **kwargs):
        super().__init__(*args)
        self.kwargs = kwargs

for _name in (
    'ApiError', 'NotFoundError', 'ConflictError', 'UnauthorizedError', 'ForbiddenError',
    'ServiceError', 'PineconeError', 'PineconeTimeoutError', 'PineconeConnectionError',
    'FailedPreconditionError', 'RateLimitError',
):
    globals()[_name] = type(_name, (_Recorded,), {})
";

    struct MappedError {
        class_name: String,
        args: Vec<String>,
        kwargs: Vec<(String, String)>,
    }

    fn map_status(status: tonic::Status) -> MappedError {
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                FAKE_ERRORS_MODULE,
                c"fake_pinecone_errors.py",
                c"pinecone.errors",
            )
            .expect("fake module compiles");
            let package = PyModule::new(py, "pinecone").expect("fake package");
            package
                .setattr("__path__", Vec::<String>::new())
                .and_then(|_| package.setattr("errors", &module))
                .expect("fake package wires up");
            let modules = py
                .import("sys")
                .and_then(|sys| sys.getattr("modules"))
                .expect("sys.modules");
            modules
                .set_item("pinecone", package)
                .and_then(|_| modules.set_item("pinecone.errors", module))
                .expect("fake modules install");

            let value = status_to_py_err(status).into_value(py).into_bound(py);
            let class_name = value.get_type().name().expect("class name").to_string();
            let args = value
                .getattr("args")
                .and_then(|a| a.extract::<Vec<String>>())
                .expect("args are strings");
            let kwargs_dict = value
                .getattr("kwargs")
                .expect("built through the fake class")
                .cast_into::<PyDict>()
                .expect("kwargs is a dict");
            let mut kwargs: Vec<(String, String)> = kwargs_dict
                .iter()
                .map(|(k, v)| (k.to_string(), v.repr().expect("repr").to_string()))
                .collect();
            kwargs.sort();
            MappedError {
                class_name,
                args,
                kwargs,
            }
        })
    }

    fn api_error_kwargs(status_code: u16, code: &str, msg: &str) -> Vec<(String, String)> {
        vec![
            (
                "body".to_string(),
                format!("{{'error': {{'code': '{code}', 'message': '{msg}'}}}}"),
            ),
            ("code".to_string(), format!("'{code}'")),
            ("status_code".to_string(), status_code.to_string()),
        ]
    }

    #[test]
    fn status_to_py_err_maps_api_error_codes_with_structured_kwargs() {
        let cases = [
            (tonic::Code::NotFound, "NotFoundError", 404, "NOT_FOUND"),
            (
                tonic::Code::AlreadyExists,
                "ConflictError",
                409,
                "ALREADY_EXISTS",
            ),
            (
                tonic::Code::Unauthenticated,
                "UnauthorizedError",
                401,
                "UNAUTHENTICATED",
            ),
            (
                tonic::Code::PermissionDenied,
                "ForbiddenError",
                403,
                "PERMISSION_DENIED",
            ),
            (tonic::Code::Internal, "ServiceError", 500, "INTERNAL"),
            (tonic::Code::Unknown, "ServiceError", 500, "UNKNOWN"),
            (
                tonic::Code::InvalidArgument,
                "ApiError",
                400,
                "INVALID_ARGUMENT",
            ),
            (
                tonic::Code::FailedPrecondition,
                "FailedPreconditionError",
                412,
                "FAILED_PRECONDITION",
            ),
            (
                tonic::Code::ResourceExhausted,
                "RateLimitError",
                429,
                "RESOURCE_EXHAUSTED",
            ),
            (tonic::Code::Aborted, "ConflictError", 409, "ABORTED"),
            (tonic::Code::OutOfRange, "ApiError", 400, "OUT_OF_RANGE"),
            (
                tonic::Code::Unimplemented,
                "ServiceError",
                501,
                "UNIMPLEMENTED",
            ),
            (tonic::Code::DataLoss, "ServiceError", 500, "DATA_LOSS"),
            (tonic::Code::Cancelled, "ApiError", 499, "CANCELLED"),
        ];
        for (code, class_name, status_code, code_name) in cases {
            let mapped = map_status(tonic::Status::new(code, "boom"));
            assert_eq!(mapped.class_name, class_name, "{code:?}");
            assert_eq!(mapped.args, vec!["boom".to_string()], "{code:?}");
            assert_eq!(
                mapped.kwargs,
                api_error_kwargs(status_code, code_name, "boom"),
                "{code:?}"
            );
        }
    }

    #[test]
    fn status_to_py_err_passes_request_id_from_trailer() {
        let mut metadata = tonic::metadata::MetadataMap::new();
        metadata.insert("x-pinecone-request-id", "req-fallback".parse().unwrap());
        let mapped = map_status(tonic::Status::with_metadata(
            tonic::Code::NotFound,
            "missing",
            metadata.clone(),
        ));
        let mut expected = api_error_kwargs(404, "NOT_FOUND", "missing");
        expected.push(("request_id".to_string(), "'req-fallback'".to_string()));
        expected.sort();
        assert_eq!(mapped.kwargs, expected);

        metadata.insert("x-request-id", "req-primary".parse().unwrap());
        let mapped = map_status(tonic::Status::with_metadata(
            tonic::Code::NotFound,
            "missing",
            metadata,
        ));
        let mut expected = api_error_kwargs(404, "NOT_FOUND", "missing");
        expected.push(("request_id".to_string(), "'req-primary'".to_string()));
        expected.sort();
        assert_eq!(mapped.kwargs, expected);
    }

    #[tokio::test]
    async fn monthly_limit_resource_exhausted_is_not_retried() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let config = crate::retry::RetryConfig {
            max_retries: 3,
            initial_backoff: std::time::Duration::from_millis(1),
            max_backoff: std::time::Duration::from_millis(2),
            ..Default::default()
        };
        let counter = calls.clone();
        let result: Result<(), tonic::Status> = crate::retry::retry_on_transient(&config, || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async {
                Err(status_with_error_info(
                    tonic::Code::ResourceExhausted,
                    "monthly limit",
                    Some(RpcErrorInfo {
                        reason: "MONTHLY_LIMIT_EXCEEDED".to_string(),
                        domain: "pinecone.io".to_string(),
                        metadata: Default::default(),
                    }),
                    ERROR_INFO_TYPE_URL,
                ))
            }
        })
        .await;
        assert!(result.is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn rate_limit_resource_exhausted_is_retried() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let config = crate::retry::RetryConfig {
            max_retries: 2,
            initial_backoff: std::time::Duration::from_millis(1),
            max_backoff: std::time::Duration::from_millis(2),
            ..Default::default()
        };
        let counter = calls.clone();
        let result: Result<(), tonic::Status> = crate::retry::retry_on_transient(&config, || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async {
                Err(status_with_error_info(
                    tonic::Code::ResourceExhausted,
                    "slow down",
                    Some(RpcErrorInfo {
                        reason: "RATE_LIMIT_EXCEEDED".to_string(),
                        domain: "pinecone.io".to_string(),
                        metadata: Default::default(),
                    }),
                    ERROR_INFO_TYPE_URL,
                ))
            }
        })
        .await;
        assert!(result.is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    fn status_with_error_info(
        code: tonic::Code,
        msg: &str,
        info: Option<RpcErrorInfo>,
        type_url: &str,
    ) -> tonic::Status {
        use prost::Message as _;
        let details = info
            .map(|info| {
                vec![prost_types::Any {
                    type_url: type_url.to_string(),
                    value: info.encode_to_vec(),
                }]
            })
            .unwrap_or_default();
        let rpc = RpcStatus {
            code: code as i32,
            message: msg.to_string(),
            details,
        };
        tonic::Status::with_details(code, msg, tonic::codegen::Bytes::from(rpc.encode_to_vec()))
    }

    #[test]
    fn status_to_py_err_passes_error_info_reason_and_metadata() {
        let info = RpcErrorInfo {
            reason: "NAME_IN_USE_BY_ALIAS".to_string(),
            domain: "pinecone.io".to_string(),
            metadata: [
                ("alias_name".to_string(), "films".to_string()),
                ("target_namespace".to_string(), "movies".to_string()),
            ]
            .into(),
        };
        let mapped = map_status(status_with_error_info(
            tonic::Code::AlreadyExists,
            "taken",
            Some(info),
            ERROR_INFO_TYPE_URL,
        ));
        assert_eq!(mapped.class_name, "ConflictError");
        let details: std::collections::HashMap<String, String> = mapped
            .kwargs
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(details["code"], "'ALREADY_EXISTS'");
        assert_eq!(details["reason"], "'NAME_IN_USE_BY_ALIAS'");
        assert_eq!(details["status_code"], "409");
        assert!(details["details"].contains("'alias_name': 'films'"));
        assert!(details["details"].contains("'target_namespace': 'movies'"));
        assert!(details["body"].contains("'reason': 'NAME_IN_USE_BY_ALIAS'"));
    }

    #[test]
    fn status_to_py_err_maps_failed_precondition_with_error_info() {
        let info = RpcErrorInfo {
            reason: "NAMESPACE_TARGETED_BY_ALIAS".to_string(),
            domain: "pinecone.io".to_string(),
            metadata: [("namespace".to_string(), "movies".to_string())].into(),
        };
        let mapped = map_status(status_with_error_info(
            tonic::Code::FailedPrecondition,
            "aliased",
            Some(info),
            ERROR_INFO_TYPE_URL,
        ));
        assert_eq!(mapped.class_name, "FailedPreconditionError");
        assert_eq!(mapped.args, vec!["aliased".to_string()]);
        let mut expected = vec![
            (
                "body".to_string(),
                "{'error': {'code': 'FAILED_PRECONDITION', 'message': 'aliased', \
                 'reason': 'NAMESPACE_TARGETED_BY_ALIAS', 'details': {'namespace': 'movies'}}}"
                    .to_string(),
            ),
            ("code".to_string(), "'FAILED_PRECONDITION'".to_string()),
            ("details".to_string(), "{'namespace': 'movies'}".to_string()),
            (
                "reason".to_string(),
                "'NAMESPACE_TARGETED_BY_ALIAS'".to_string(),
            ),
            ("status_code".to_string(), "412".to_string()),
        ];
        expected.sort();
        assert_eq!(mapped.kwargs, expected);
    }

    #[test]
    fn status_to_py_err_keeps_error_info_on_every_api_error_code() {
        let codes = [
            tonic::Code::NotFound,
            tonic::Code::AlreadyExists,
            tonic::Code::Aborted,
            tonic::Code::Unauthenticated,
            tonic::Code::PermissionDenied,
            tonic::Code::Internal,
            tonic::Code::Unknown,
            tonic::Code::DataLoss,
            tonic::Code::Unimplemented,
            tonic::Code::InvalidArgument,
            tonic::Code::OutOfRange,
            tonic::Code::FailedPrecondition,
            tonic::Code::ResourceExhausted,
            tonic::Code::Cancelled,
        ];
        for code in codes {
            let info = RpcErrorInfo {
                reason: "SOME_REASON".to_string(),
                domain: "pinecone.io".to_string(),
                metadata: [("limit".to_string(), "100".to_string())].into(),
            };
            let mapped = map_status(status_with_error_info(
                code,
                "boom",
                Some(info),
                ERROR_INFO_TYPE_URL,
            ));
            let kwargs: std::collections::HashMap<String, String> =
                mapped.kwargs.into_iter().collect();
            assert_eq!(kwargs["reason"], "'SOME_REASON'", "{code:?}");
            assert_eq!(kwargs["details"], "{'limit': '100'}", "{code:?}");
            assert_eq!(
                kwargs["code"],
                format!("'{}'", grpc_code_name(code)),
                "{code:?}"
            );
        }
    }

    #[test]
    fn status_to_py_err_leaves_out_reason_without_error_info() {
        let empty_metadata = RpcErrorInfo {
            reason: "INVALID_NAME".to_string(),
            domain: "pinecone.io".to_string(),
            metadata: Default::default(),
        };
        let mapped = map_status(status_with_error_info(
            tonic::Code::InvalidArgument,
            "bad",
            Some(empty_metadata),
            ERROR_INFO_TYPE_URL,
        ));
        let mut expected = vec![
            (
                "body".to_string(),
                "{'error': {'code': 'INVALID_ARGUMENT', 'message': 'bad', 'reason': 'INVALID_NAME'}}"
                    .to_string(),
            ),
            ("code".to_string(), "'INVALID_ARGUMENT'".to_string()),
            ("reason".to_string(), "'INVALID_NAME'".to_string()),
            ("status_code".to_string(), "400".to_string()),
        ];
        expected.sort();
        assert_eq!(mapped.kwargs, expected);

        let cases = [
            status_with_error_info(tonic::Code::InvalidArgument, "bad", None, ""),
            status_with_error_info(
                tonic::Code::InvalidArgument,
                "bad",
                Some(RpcErrorInfo {
                    reason: "OTHER".to_string(),
                    ..Default::default()
                }),
                "type.googleapis.com/google.rpc.BadRequest",
            ),
            tonic::Status::with_details(
                tonic::Code::InvalidArgument,
                "bad",
                tonic::codegen::Bytes::from_static(b"\xff\xff not protobuf"),
            ),
        ];
        for status in cases {
            let mapped = map_status(status);
            assert_eq!(
                mapped.kwargs,
                api_error_kwargs(400, "INVALID_ARGUMENT", "bad")
            );
        }
    }

    #[test]
    fn status_to_py_err_maps_other_codes_with_message_only() {
        let cases = [
            (
                tonic::Status::deadline_exceeded("slow"),
                "PineconeTimeoutError",
            ),
            (
                tonic::Status::cancelled("Timeout expired"),
                "PineconeTimeoutError",
            ),
            (
                tonic::Status::unavailable("down"),
                "PineconeConnectionError",
            ),
        ];
        for (status, class_name) in cases {
            let msg = status.message().to_string();
            let mapped = map_status(status);
            assert_eq!(mapped.class_name, class_name, "{msg}");
            assert_eq!(mapped.args, vec![msg.clone()], "{msg}");
            assert!(mapped.kwargs.is_empty(), "{msg}: {:?}", mapped.kwargs);
        }
    }

    #[derive(Debug)]
    struct Layer(&'static str, Option<Box<Layer>>);

    impl std::fmt::Display for Layer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Layer {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.1.as_deref().map(|e| e as _)
        }
    }

    fn unavailable_with_source(source: Layer) -> tonic::Status {
        let mut status = tonic::Status::unavailable("tcp connect error");
        status.set_source(Arc::new(source));
        status
    }

    #[test]
    fn transport_cause_text_walks_the_chain_and_skips_repeats() {
        let status = unavailable_with_source(Layer(
            "transport error",
            Some(Box::new(Layer(
                "tcp connect error",
                Some(Box::new(Layer(
                    "Connection refused (os error 61)",
                    Some(Box::new(Layer("Connection refused (os error 61)", None))),
                ))),
            ))),
        ));
        assert_eq!(
            transport_cause_text(&status).as_deref(),
            Some("transport error: Connection refused (os error 61)")
        );
    }

    #[test]
    fn transport_cause_text_is_none_without_a_source() {
        assert_eq!(
            transport_cause_text(&tonic::Status::unavailable("down")),
            None
        );
    }

    #[test]
    fn unavailable_maps_to_connection_error_with_grpc_status_and_cause() {
        Python::initialize();
        let status = unavailable_with_source(Layer("Connection refused (os error 61)", None));
        let mapped = map_status(status);
        assert_eq!(mapped.class_name, "PineconeConnectionError");
        Python::attach(|py| {
            let err = status_to_py_err(unavailable_with_source(Layer(
                "Connection refused (os error 61)",
                None,
            )));
            let value = err.value(py);
            let grpc_status: String = value
                .getattr("grpc_status")
                .and_then(|v| v.extract())
                .expect("grpc_status is set");
            assert_eq!(grpc_status, "UNAVAILABLE");
            let cause = err.cause(py).expect("cause is set");
            assert!(cause.is_instance_of::<PyConnectionError>(py));
            assert_eq!(
                cause.value(py).to_string(),
                "Connection refused (os error 61)"
            );
        });
    }
}
