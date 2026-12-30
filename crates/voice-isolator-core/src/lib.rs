//! CPU-only Rust inference core for the Inworld Voice Isolator v1.5
//! offline model. No Python, no PyTorch, no native ML runtime: the
//! network, kernels, STFT and audio handling are implemented here.
//! The only third-party code is audio decoding (symphonia, pure Rust).

pub mod audio;
pub mod fft;
pub mod json;
pub mod kernels;
pub mod model;
pub mod weights;

pub use audio::Audio;
pub use model::{IsolateOptions, Model, Policy, RendererState, Scratch, Stems, WindowRenderer};
pub use weights::{convert_model, ConvertReport, Recipe};

use std::fmt;

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}
