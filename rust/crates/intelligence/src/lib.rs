pub mod embeddings;
pub mod index;
pub mod retriever;

pub use embeddings::{EmbeddingModel, SimpleHashEmbedding};
#[cfg(feature = "semantic")]
pub use embeddings::FastEmbedModel;
pub use index::{IndexEntry, VectorIndex};
pub use retriever::{RetrievedContext, SessionRetriever};
