//! Rust hot paths for chess_time.
//!
//! The pure-Rust modules are usable (and tested) without Python; the `python`
//! feature adds the PyO3 bindings that maturin builds into the extension module.

#[cfg(feature = "python")]
mod py;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
