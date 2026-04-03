//! Plugin marketplace client for searching, downloading, and verifying plugins.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{PluginError, PluginRuntime, WasmCapability};

const DEFAULT_MARKETPLACE_URL: &str = "https://marketplace.claw.dev/api/v1";

fn urlencoded(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '-' | '_' | '.' | '~' => c.to_string(),
            ' ' => "+".to_string(),
            _ => format!("%{:02X}", c as u32),
        })
        .collect()
}

/// A plugin entry in the marketplace registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketplaceEntry {
    pub name: String,
    pub version: String,
    pub description: String,
    pub runtime: PluginRuntime,
    pub download_url: String,
    pub sha256: String,
    pub capabilities: Vec<WasmCapability>,
}

/// Search results from the marketplace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketplaceSearchResult {
    pub entries: Vec<MarketplaceEntry>,
    pub total: usize,
}

/// Client for interacting with the plugin marketplace.
#[derive(Debug, Clone)]
pub struct MarketplaceClient {
    base_url: String,
}

impl Default for MarketplaceClient {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_MARKETPLACE_URL.to_string(),
        }
    }
}

impl MarketplaceClient {
    /// Create a new marketplace client with a custom base URL.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
        }
    }

    /// Returns the configured base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Search for plugins matching the given query.
    /// Search for plugins matching the given query.
    /// When the `marketplace` feature is enabled, makes a real HTTP request.
    /// Without the feature, returns an empty result.
    pub fn search(&self, query: &str) -> Result<MarketplaceSearchResult, PluginError> {
        #[cfg(feature = "marketplace")]
        {
            let url = format!("{}/plugins/search?q={}", self.base_url, urlencoded(query));
            let response = reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .map_err(|e| PluginError::CommandFailed(format!("HTTP client error: {e}")))?
                .get(&url)
                .send()
                .map_err(|e| {
                    PluginError::CommandFailed(format!("marketplace search failed: {e}"))
                })?;

            if !response.status().is_success() {
                return Err(PluginError::CommandFailed(format!(
                    "marketplace returned HTTP {}",
                    response.status()
                )));
            }

            response.json::<MarketplaceSearchResult>().map_err(|e| {
                PluginError::CommandFailed(format!("failed to parse marketplace response: {e}"))
            })
        }

        #[cfg(not(feature = "marketplace"))]
        {
            let _ = query;
            Ok(MarketplaceSearchResult {
                entries: Vec::new(),
                total: 0,
            })
        }
    }

    /// Download a plugin package to the given destination directory.
    /// Returns the path to the downloaded file.
    pub fn download(
        &self,
        entry: &MarketplaceEntry,
        dest_dir: &Path,
    ) -> Result<PathBuf, PluginError> {
        let file_name = format!("{}-{}.tar.gz", entry.name, entry.version);
        let dest_path = dest_dir.join(&file_name);

        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                PluginError::CommandFailed(format!("failed to create download dir: {e}"))
            })?;
        }

        #[cfg(feature = "marketplace")]
        {
            let response = reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .map_err(|e| PluginError::CommandFailed(format!("HTTP client error: {e}")))?
                .get(&entry.download_url)
                .send()
                .map_err(|e| {
                    PluginError::CommandFailed(format!("download failed: {e}"))
                })?;

            if !response.status().is_success() {
                return Err(PluginError::CommandFailed(format!(
                    "download returned HTTP {}",
                    response.status()
                )));
            }

            let bytes = response.bytes().map_err(|e| {
                PluginError::CommandFailed(format!("failed to read download body: {e}"))
            })?;
            std::fs::write(&dest_path, &bytes).map_err(|e| {
                PluginError::CommandFailed(format!("failed to write downloaded file: {e}"))
            })?;
            Ok(dest_path)
        }

        #[cfg(not(feature = "marketplace"))]
        {
            let _ = entry;
            Err(PluginError::CommandFailed(
                "marketplace download requires the 'marketplace' feature".to_string(),
            ))
        }
    }

    /// Verify the SHA-256 checksum of a downloaded file.
    #[cfg(feature = "marketplace")]
    pub fn verify_checksum(
        path: &Path,
        expected_sha256: &str,
    ) -> Result<bool, PluginError> {
        use sha2::{Digest, Sha256};

        let bytes = std::fs::read(path).map_err(|e| {
            PluginError::CommandFailed(format!(
                "failed to read file for checksum: {}",
                e
            ))
        })?;

        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let result = hasher.finalize();
        let hex = format!("{result:x}");

        Ok(hex == expected_sha256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_client_uses_default_url() {
        let client = MarketplaceClient::default();
        assert_eq!(client.base_url(), DEFAULT_MARKETPLACE_URL);
    }

    #[test]
    fn custom_url_client() {
        let client = MarketplaceClient::new("https://custom.example.com/api");
        assert_eq!(client.base_url(), "https://custom.example.com/api");
    }

    #[test]
    fn search_returns_empty_for_now() {
        let client = MarketplaceClient::default();
        let result = client.search("test-plugin").expect("search should not error");
        assert!(result.entries.is_empty());
        assert_eq!(result.total, 0);
    }

    #[test]
    fn marketplace_entry_serializes() {
        let entry = MarketplaceEntry {
            name: "test-plugin".to_string(),
            version: "1.0.0".to_string(),
            description: "A test plugin".to_string(),
            runtime: PluginRuntime::Wasm,
            download_url: "https://example.com/test-plugin-1.0.0.tar.gz".to_string(),
            sha256: "abc123".to_string(),
            capabilities: vec![WasmCapability::FsRead, WasmCapability::NetHttp],
        };
        let json = serde_json::to_string(&entry).expect("should serialize");
        assert!(json.contains("test-plugin"));
        assert!(json.contains("fs-read"));
        assert!(json.contains("net-http"));

        let deserialized: MarketplaceEntry =
            serde_json::from_str(&json).expect("should deserialize");
        assert_eq!(deserialized, entry);
    }
}
