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
