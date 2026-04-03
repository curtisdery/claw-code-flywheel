//! Flat vector index with cosine similarity search.
//!
//! Uses brute-force search, which is efficient for <10K entries.
//! Persists to JSON for simplicity.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// A single indexed entry representing a chunk of a past session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexEntry {
    /// The session this chunk came from.
    pub session_id: String,
    /// Which chunk within the session (0-indexed).
    pub chunk_index: usize,
    /// A short text preview for display purposes.
    pub text_preview: String,
    /// The embedding vector for this chunk.
    pub embedding: Vec<f32>,
    /// When this entry was indexed (Unix ms).
    pub indexed_at_ms: u64,
}

/// A brute-force vector index with cosine similarity search.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VectorIndex {
    entries: Vec<IndexEntry>,
}

impl VectorIndex {
    /// Create a new empty index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Load an index from a JSON file. Returns empty index if file doesn't exist.
    pub fn load(path: &Path) -> Result<Self, std::io::Error> {
        match std::fs::read_to_string(path) {
            Ok(contents) if contents.trim().is_empty() => Ok(Self::new()),
            Ok(contents) => serde_json::from_str(&contents)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e),
        }
    }

    /// Save the index to a JSON file.
    pub fn save(&self, path: &Path) -> Result<(), std::io::Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    /// Add an entry to the index.
    pub fn add(&mut self, entry: IndexEntry) {
        self.entries.push(entry);
    }

    /// Number of entries in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Search the index for the most similar entries to a query embedding.
    /// Returns `(similarity_score, &IndexEntry)` pairs, sorted descending.
    #[must_use]
    pub fn search(&self, query_embedding: &[f32], top_k: usize) -> Vec<(f32, &IndexEntry)> {
        let mut scored: Vec<(f32, &IndexEntry)> = self
            .entries
            .iter()
            .map(|entry| {
                let sim = cosine_similarity(query_embedding, &entry.embedding);
                (sim, entry)
            })
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    /// Remove all entries for a given session.
    pub fn remove_session(&mut self, session_id: &str) {
        self.entries.retain(|e| e.session_id != session_id);
    }
}

/// Compute cosine similarity between two vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_identical() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_different_lengths() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn empty_index_returns_no_results() {
        let index = VectorIndex::new();
        let results = index.search(&[1.0, 0.0, 0.0], 5);
        assert!(results.is_empty());
    }

    #[test]
    fn search_returns_top_k() {
        let mut index = VectorIndex::new();
        index.add(IndexEntry {
            session_id: "s1".to_string(),
            chunk_index: 0,
            text_preview: "auth bug fix".to_string(),
            embedding: vec![1.0, 0.0, 0.0],
            indexed_at_ms: 1000,
        });
        index.add(IndexEntry {
            session_id: "s2".to_string(),
            chunk_index: 0,
            text_preview: "deploy script".to_string(),
            embedding: vec![0.0, 1.0, 0.0],
            indexed_at_ms: 2000,
        });
        index.add(IndexEntry {
            session_id: "s3".to_string(),
            chunk_index: 0,
            text_preview: "auth refactor".to_string(),
            embedding: vec![0.9, 0.1, 0.0],
            indexed_at_ms: 3000,
        });

        let query = vec![1.0, 0.0, 0.0];
        let results = index.search(&query, 2);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].1.session_id, "s1"); // Most similar
        assert_eq!(results[1].1.session_id, "s3"); // Second most similar
    }

    #[test]
    fn round_trip_persistence() {
        let temp = std::env::temp_dir().join("claw_test_index.json");
        let _ = std::fs::remove_file(&temp);

        let mut index = VectorIndex::new();
        index.add(IndexEntry {
            session_id: "sess_1".to_string(),
            chunk_index: 0,
            text_preview: "test entry".to_string(),
            embedding: vec![0.5, 0.5, 0.0],
            indexed_at_ms: 12345,
        });

        index.save(&temp).expect("should save");
        let loaded = VectorIndex::load(&temp).expect("should load");

        assert_eq!(loaded.len(), 1);
        let results = loaded.search(&[0.5, 0.5, 0.0], 1);
        assert_eq!(results[0].1.session_id, "sess_1");

        let _ = std::fs::remove_file(&temp);
    }

    #[test]
    fn load_nonexistent_returns_empty() {
        let path = std::path::Path::new("/tmp/claw_nonexistent_index.json");
        let index = VectorIndex::load(path).expect("should handle missing file");
        assert!(index.is_empty());
    }

    #[test]
    fn remove_session() {
        let mut index = VectorIndex::new();
        index.add(IndexEntry {
            session_id: "keep".to_string(),
            chunk_index: 0,
            text_preview: "keep this".to_string(),
            embedding: vec![1.0],
            indexed_at_ms: 0,
        });
        index.add(IndexEntry {
            session_id: "remove".to_string(),
            chunk_index: 0,
            text_preview: "remove this".to_string(),
            embedding: vec![1.0],
            indexed_at_ms: 0,
        });

        index.remove_session("remove");
        assert_eq!(index.len(), 1);
        assert_eq!(index.entries[0].session_id, "keep");
    }

    #[test]
    fn large_index_returns_correct_top_k() {
        let mut index = VectorIndex::new();
        for i in 0..100 {
            // Each entry gets a unique embedding with a dominant dimension
            let mut embedding = vec![0.0f32; 10];
            embedding[i % 10] = 1.0;
            // Add a small unique component so no two entries are identical
            embedding[(i / 10) % 10] += 0.01 * (i as f32);
            index.add(IndexEntry {
                session_id: format!("s{i}"),
                chunk_index: 0,
                text_preview: format!("entry {i}"),
                embedding,
                indexed_at_ms: i as u64,
            });
        }
        let query = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let results = index.search(&query, 5);
        assert_eq!(results.len(), 5, "should return exactly 5 results from 100 entries");
        // Results should be in descending similarity order
        for window in results.windows(2) {
            assert!(window[0].0 >= window[1].0, "results should be sorted descending");
        }
        // All top results should have positive similarity to the query
        assert!(results[0].0 > 0.5, "top result should be strongly similar");
    }

    #[test]
    fn zero_vector_returns_zero_similarity() {
        let a = vec![0.0, 0.0, 0.0];
        let b = vec![1.0, 2.0, 3.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn negative_embeddings_compute_correctly() {
        let a = vec![1.0, 0.0];
        let b = vec![-1.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - (-1.0)).abs() < 0.001, "opposite vectors should have -1.0 similarity, got {sim}");
    }

    #[test]
    fn remove_session_removes_all_duplicates() {
        let mut index = VectorIndex::new();
        for i in 0..5 {
            index.add(IndexEntry {
                session_id: "dup".to_string(),
                chunk_index: i,
                text_preview: format!("chunk {i}"),
                embedding: vec![1.0],
                indexed_at_ms: 0,
            });
        }
        index.add(IndexEntry {
            session_id: "other".to_string(),
            chunk_index: 0,
            text_preview: "other".to_string(),
            embedding: vec![1.0],
            indexed_at_ms: 0,
        });
        assert_eq!(index.len(), 6);
        index.remove_session("dup");
        assert_eq!(index.len(), 1);
        assert_eq!(index.entries[0].session_id, "other");
    }
}
