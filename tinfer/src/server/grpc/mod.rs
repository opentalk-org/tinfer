mod capabilities;
mod elements;
mod feed;
mod output;
mod pump;
mod server;
mod service;
mod setup;
mod sources;
mod ssml;

#[cfg(test)]
mod tests;

pub use server::GrpcServer;

use tonic::Status;

use crate::Error;
use ssml::{Code, SsmlError};

pub mod pb {
    tonic::include_proto!("speech.v1");
}

fn status(error: Error) -> Status {
    match error {
        Error::Validation(message) => Status::invalid_argument(message),
        Error::Catalog(message) => Status::not_found(message),
        Error::Cancelled => Status::cancelled("cancelled"),
        Error::Inference(message) => Status::internal(message),
        Error::Unsupported { message, .. } => Status::unimplemented(message),
        Error::Busy(message) => Status::resource_exhausted(message),
        Error::Shutdown => Status::unavailable("engine is shutting down"),
    }
}

/// SSML errors name the byte offset in the original document.
fn ssml_status(error: &SsmlError) -> Status {
    let message = format!("SSML byte {}: {}", error.offset, error.message);
    match error.code {
        Code::InvalidArgument => Status::invalid_argument(message),
        Code::Unimplemented => Status::unimplemented(message),
        Code::FailedPrecondition => Status::failed_precondition(message),
        Code::ResourceExhausted => Status::resource_exhausted(message),
    }
}
