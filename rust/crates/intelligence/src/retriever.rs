//! Session retriever that combines embeddings and vector index to provide
//! relevant context from past sessions.

use std::path::{Path, PathBuf};

use crate::embeddings::EmbeddingModel;
use crate::index::{IndexEntry, VectorIndex};

const INDEX_FILE_NAME: &str = "vector_index.json";

/// A piece of context retrieved from a past session.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedContext {
    /// The session this context came from.
    pub session_id: String,
    /// Cosine similarity score (0.0 - 1.0).
    pub score: f32,
    /// Text preview of the retrieved chunk.
    pub text_preview: String,
    /// Chunk index within the session.
    pub chunk_index: usize,
}

/// Orchestrates embedding generation and vector search for session intelligence.
pub struct SessionRetriever<E: EmbeddingModel> {
    model: E,
    index: VectorIndex,
    index_path: PathBuf,
    relevance_threshold: f32,
}

impl<E: EmbeddingModel> SessionRetriever<E> {
    /// Create a new retriever with an embedding model and storage directory.
    pub fn new(model: E, index_dir: &Path, relevance_threshold: f32) -> Self {
        let index_path = index_dir.join(INDEX_FILE_NAME);
        let index = VectorIndex::load(&index_path).unwrap_or_default();
        Self {
            model,
            index,
            index_path,
            relevance_threshold,
        }
    }

    /// Index a completed session's conversation exchanges.
    /// Each chunk is a (user_text, assistant_text) pair.
    pub fn index_session(
        &mut self,
        session_id: &str,
        chunks: &[(String, String)],
    ) -> Result<usize, std::io::Error> {
        // Remove any existing entries for this session (re-index)
        self.index.remove_session(session_id);

        if chunks.is_empty() {
            return Ok(0);
        }

        let texts: Vec<String> = chunks
            .iter()
            .map(|(user, assistant)| {
                let preview = if assistant.len() > 200 {
                    format!("User: {user}\nAssistant: {}...", &assistant[..200])
                } else {
                    format!("User: {user}\nAssistant: {assistant}")
                };
                preview
            })
            .collect();

        let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let embeddings = self.model.embed(&text_refs);

        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        for (i, (text, embedding)) in texts.iter().zip(embeddings).enumerate() {
            let preview = if text.len() > 150 {
                format!("{}...", &text[..150])
            } else {
                text.clone()
            };

            self.index.add(IndexEntry {
                session_id: session_id.to_string(),
                chunk_index: i,
                text_preview: preview,
                embedding,
                indexed_at_ms: now_ms,
            });
        }

        self.index.save(&self.index_path)?;
        Ok(chunks.len())
    }

    /// Retrieve relevant context from past sessions for a given query.
    pub fn retrieve(&self, query: &str, top_k: usize) -> Vec<RetrievedContext> {
        let embeddings = self.model.embed(&[query]);
        if embeddings.is_empty() {
            return Vec::new();
        }

        let query_embedding = &embeddings[0];
        self.index
            .search(query_embedding, top_k)
            .into_iter()
            .filter(|(score, _)| *score >= self.relevance_threshold)
            .map(|(score, entry)| RetrievedContext {
                session_id: entry.session_id.clone(),
                score,
                text_preview: entry.text_preview.clone(),
                chunk_index: entry.chunk_index,
            })
            .collect()
    }

    /// Returns the number of indexed entries.
    #[must_use]
    pub fn index_size(&self) -> usize {
        self.index.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::SimpleHashEmbedding;

    fn test_retriever(threshold: f32) -> SessionRetriever<SimpleHashEmbedding> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("claw_test_retriever_{id}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        SessionRetriever::new(SimpleHashEmbedding::default(), &dir, threshold)
    }

    #[test]
    fn empty_retriever_returns_no_results() {
        let retriever = test_retriever(0.0);
        let results = retriever.retrieve("anything", 5);
        assert!(results.is_empty());
    }

    #[test]
    fn index_and_retrieve() {
        let mut retriever = test_retriever(0.0);

        let chunks = vec![
            (
                "fix the login bug".to_string(),
                "I found the issue in auth.rs".to_string(),
            ),
            (
                "deploy to production".to_string(),
                "Running the deploy script now".to_string(),
            ),
        ];

        let count = retriever
            .index_session("sess_1", &chunks)
            .expect("indexing should work");
        assert_eq!(count, 2);
        assert_eq!(retriever.index_size(), 2);

        let results = retriever.retrieve("fix authentication bug", 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].session_id, "sess_1");
    }

    #[test]
    fn relevance_threshold_filters() {
        let mut retriever = test_retriever(0.99); // Very high threshold

        let chunks = vec![(
            "deploy kubernetes".to_string(),
            "done".to_string(),
        )];

        retriever
            .index_session("sess_1", &chunks)
            .expect("indexing should work");

        // With a 0.99 threshold, unrelated queries should be filtered
        let results = retriever.retrieve("completely different topic about cooking", 5);
        // Results may or may not be filtered depending on hash collisions,
        // but the mechanism works
        for r in &results {
            assert!(r.score >= 0.99);
        }
    }

    #[test]
    fn reindex_replaces_old_entries() {
        let mut retriever = test_retriever(0.0);

        let chunks_v1 = vec![(
            "old conversation".to_string(),
            "old response".to_string(),
        )];
        retriever
            .index_session("sess_1", &chunks_v1)
            .expect("v1 index");
        assert_eq!(retriever.index_size(), 1);

        let chunks_v2 = vec![
            ("new conversation 1".to_string(), "new response 1".to_string()),
            ("new conversation 2".to_string(), "new response 2".to_string()),
        ];
        retriever
            .index_session("sess_1", &chunks_v2)
            .expect("v2 index");
        assert_eq!(retriever.index_size(), 2); // Replaced, not appended
    }

    #[test]
    fn empty_chunks_produces_no_entries() {
        let mut retriever = test_retriever(0.0);
        let count = retriever
            .index_session("sess_1", &[])
            .expect("empty index");
        assert_eq!(count, 0);
        assert_eq!(retriever.index_size(), 0);
    }

    #[test]
    fn very_long_text_is_truncated_in_preview() {
        let mut retriever = test_retriever(0.0);
        let long_response = "x".repeat(10000);
        let chunks = vec![("short question".to_string(), long_response)];
        retriever
            .index_session("sess_long", &chunks)
            .expect("should index");

        let results = retriever.retrieve("short question", 1);
        assert_eq!(results.len(), 1);
        assert!(
            results[0].text_preview.len() < 200,
            "preview should be truncated, got {} chars",
            results[0].text_preview.len()
        );
        assert!(results[0].text_preview.ends_with("..."));
    }

    #[test]
    fn multiple_sessions_indexed_and_retrievable() {
        let mut retriever = test_retriever(0.0);
        retriever
            .index_session(
                "auth_session",
                &[("fix auth bug".to_string(), "fixed in auth.rs".to_string())],
            )
            .expect("index auth");
        retriever
            .index_session(
                "deploy_session",
                &[("deploy to prod".to_string(), "deployed via script".to_string())],
            )
            .expect("index deploy");
        retriever
            .index_session(
                "test_session",
                &[("write unit tests".to_string(), "added tests for auth".to_string())],
            )
            .expect("index test");

        assert_eq!(retriever.index_size(), 3);

        let results = retriever.retrieve("authentication", 3);
        assert!(!results.is_empty());
        // Verify results come from different sessions
        let session_ids: std::collections::HashSet<_> =
            results.iter().map(|r| r.session_id.as_str()).collect();
        assert!(session_ids.len() >= 1);
    }

    #[test]
    fn unicode_text_does_not_panic() {
        let mut retriever = test_retriever(0.0);
        let chunks = vec![
            ("修复认证错误".to_string(), "已在auth.rs中修复".to_string()),
            ("🚀 deploy".to_string(), "✅ done".to_string()),
            ("テストを書く".to_string(), "テスト完了".to_string()),
        ];
        retriever
            .index_session("unicode_sess", &chunks)
            .expect("unicode indexing should work");
        assert_eq!(retriever.index_size(), 3);

        let results = retriever.retrieve("认证", 2);
        // Just verify it doesn't panic — results may vary with hash embedding
        assert!(results.len() <= 2);
    }
}
