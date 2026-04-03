//! Embedding model abstraction for generating text embeddings.
//!
//! Provides a trait-based interface so different backends can be plugged in
//! (e.g., ONNX-based models via fastembed, or a simple hash-based fallback).

/// Trait for text embedding models.
pub trait EmbeddingModel {
    /// Returns the dimensionality of the embedding vectors.
    fn dimension(&self) -> usize;

    /// Embed a batch of text strings into vectors.
    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>>;
}

/// A simple hash-based embedding that works without any ML model.
/// Uses character n-gram hashing to produce a fixed-size vector.
/// This is NOT semantically meaningful — it's a lightweight fallback
/// for testing and environments without ONNX support.
#[derive(Debug, Clone)]
pub struct SimpleHashEmbedding {
    dimension: usize,
}

impl Default for SimpleHashEmbedding {
    fn default() -> Self {
        Self { dimension: 128 }
    }
}

impl SimpleHashEmbedding {
    /// Create a new hash-based embedding with the given dimension.
    #[must_use]
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }
}

impl EmbeddingModel for SimpleHashEmbedding {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        texts
            .iter()
            .map(|text| {
                let mut vector = vec![0.0f32; self.dimension];
                let lowered = text.to_lowercase();
                let chars: Vec<char> = lowered.chars().collect();

                // Character trigram hashing
                for window in chars.windows(3) {
                    let hash = hash_trigram(window);
                    let idx = (hash as usize) % self.dimension;
                    vector[idx] += 1.0;
                }

                // Word unigram hashing
                for word in lowered.split_whitespace() {
                    let hash = hash_str(word);
                    let idx = (hash as usize) % self.dimension;
                    vector[idx] += 2.0;
                }

                // L2 normalize
                let norm: f32 = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    for v in &mut vector {
                        *v /= norm;
                    }
                }

                vector
            })
            .collect()
    }
}

fn hash_trigram(chars: &[char]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &ch in chars {
        h = h.wrapping_mul(0x0100_0193);
        h ^= ch as u32;
    }
    h
}

fn hash_str(s: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for byte in s.bytes() {
        h = h.wrapping_mul(0x0100_0193);
        h ^= u32::from(byte);
    }
    h
}

/// Semantic embedding model using fastembed (ONNX runtime) with AllMiniLML6V2.
/// Produces 384-dimensional embeddings with real semantic understanding.
/// Requires the `semantic` feature flag.
#[cfg(feature = "semantic")]
pub struct FastEmbedModel {
    inner: fastembed::TextEmbedding,
}

#[cfg(feature = "semantic")]
impl FastEmbedModel {
    /// Create a new semantic embedding model.
    /// Downloads the ONNX model on first use to the given cache directory.
    pub fn new(cache_dir: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let options = fastembed::InitOptions::new(fastembed::EmbeddingModel::AllMiniLML6V2)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(false);
        let inner = fastembed::TextEmbedding::try_new(options)?;
        Ok(Self { inner })
    }
}

#[cfg(feature = "semantic")]
impl EmbeddingModel for FastEmbedModel {
    fn dimension(&self) -> usize {
        384
    }

    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let docs: Vec<String> = texts.iter().map(|s| (*s).to_string()).collect();
        self.inner
            .embed(docs, None)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_dimension() {
        let model = SimpleHashEmbedding::default();
        assert_eq!(model.dimension(), 128);
    }

    #[test]
    fn embedding_has_correct_dimension() {
        let model = SimpleHashEmbedding::new(64);
        let embeddings = model.embed(&["hello world"]);
        assert_eq!(embeddings.len(), 1);
        assert_eq!(embeddings[0].len(), 64);
    }

    #[test]
    fn similar_texts_produce_similar_embeddings() {
        let model = SimpleHashEmbedding::default();
        let vecs = model.embed(&[
            "fix the authentication bug in login.rs",
            "fix the auth bug in login.rs",
            "deploy kubernetes cluster to production",
        ]);

        let sim_01 = cosine_similarity(&vecs[0], &vecs[1]);
        let sim_02 = cosine_similarity(&vecs[0], &vecs[2]);

        // Similar texts should have higher similarity than dissimilar ones
        assert!(
            sim_01 > sim_02,
            "similar texts ({sim_01}) should have higher similarity than dissimilar ({sim_02})"
        );
    }

    #[test]
    fn identical_texts_have_similarity_one() {
        let model = SimpleHashEmbedding::default();
        let vecs = model.embed(&["exact same text", "exact same text"]);
        let sim = cosine_similarity(&vecs[0], &vecs[1]);
        assert!((sim - 1.0).abs() < 0.001, "identical texts should have ~1.0 similarity, got {sim}");
    }

    #[test]
    fn batch_embedding() {
        let model = SimpleHashEmbedding::default();
        let vecs = model.embed(&["text one", "text two", "text three"]);
        assert_eq!(vecs.len(), 3);
        for v in &vecs {
            assert_eq!(v.len(), 128);
        }
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }
}
