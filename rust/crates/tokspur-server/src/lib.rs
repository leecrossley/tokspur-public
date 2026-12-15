//! Owned HTTP/SSE serving layer, ported one to one from `native/src/http.cpp`, `serve_protocol.cpp`, `serve.cpp` and the server half of `text.mm`.

#![forbid(unsafe_code)]

pub mod admission;
mod agent_queue;
pub mod http;
pub mod native_text;
mod pattern;
pub mod protocols;
pub mod request_timing;
pub mod serve;
pub mod session;

/// XNU `socket(2)` and `socketpair(2)` have no `SOCK_CLOEXEC` flag, so `posix_spawn`
/// on a parallel unit-test thread can inherit a raw descriptor before `F_SETFD`.
#[cfg(test)]
pub(crate) static TEST_SUBPROCESS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
