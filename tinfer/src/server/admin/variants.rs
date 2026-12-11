//! A model's variants on the admin port: weights of the model's own kind that change how it
//! speaks. A stream asks for one as `model/variant`, with any voice of the model.

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};

use super::{Admin, AdminError};
use crate::Error;

/// The largest file a variant is taken from.
const VARIANT_BYTES: usize = 1 << 30;

pub(super) fn routes() -> Router<Admin> {
    Router::new()
        .route("/admin/models/{id}/variants", get(list))
        .route("/admin/models/{id}/variants/{variant}", post(add).delete(remove).layer(DefaultBodyLimit::max(VARIANT_BYTES)))
}

async fn list(State(admin): State<Admin>, Path(id): Path<String>) -> Result<Json<Vec<String>>, AdminError> {
    Ok(Json(admin.engine.variants(&id).await?))
}

/// Takes the variant in the body, a file of the model's own kind. Responds once it is served.
async fn add(State(admin): State<Admin>, Path((id, variant)): Path<(String, String)>, body: Bytes) -> Result<StatusCode, AdminError> {
    if body.is_empty() {
        return Err(Error::Validation("the body is the variant's file".into()).into());
    }
    admin.engine.add_variant(&id, &variant, body.to_vec()).await?;
    Ok(StatusCode::CREATED)
}

async fn remove(State(admin): State<Admin>, Path((id, variant)): Path<(String, String)>) -> Result<StatusCode, AdminError> {
    admin.engine.remove_variant(&id, &variant).await?;
    Ok(StatusCode::NO_CONTENT)
}
