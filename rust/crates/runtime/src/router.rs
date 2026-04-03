use std::collections::BTreeMap;

use crate::config::RouterConfig;
use crate::conversation::{ApiClient, ApiRequest, AssistantEvent, RuntimeError};
use crate::session::ContentBlock;
use crate::usage::{pricing_for_model, TokenUsage};

/// Complexity tier for routing decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexityTier {
    Simple,
    Default,
    Complex,
}

/// A model router that dispatches API requests to different model clients
/// based on request complexity and cumulative cost.
pub struct ModelRouter<C> {
    simple_client: Option<(String, C)>,
    default_client: (String, C),
    complex_client: Option<(String, C)>,
    config: RouterConfig,
    cumulative_cost_cents: u64,
    per_model_usage: BTreeMap<String, TokenUsage>,
}

impl<C: ApiClient> ModelRouter<C> {
    /// Create a new model router with the required default client and optional
    /// simple/complex tier clients.
    pub fn new(
        default_model: String,
        default_client: C,
        simple: Option<(String, C)>,
        complex: Option<(String, C)>,
        config: RouterConfig,
    ) -> Self {
        Self {
            simple_client: simple,
            default_client: (default_model, default_client),
            complex_client: complex,
            config,
            cumulative_cost_cents: 0,
            per_model_usage: BTreeMap::new(),
        }
    }

    /// Returns accumulated cost in cents across all models.
    #[must_use]
    pub fn cumulative_cost_cents(&self) -> u64 {
        self.cumulative_cost_cents
    }

    /// Returns per-model token usage breakdown.
    #[must_use]
    pub fn per_model_usage(&self) -> &BTreeMap<String, TokenUsage> {
        &self.per_model_usage
    }

    fn record_usage(&mut self, model: &str, usage: TokenUsage) {
        let entry = self.per_model_usage.entry(model.to_string()).or_default();
        entry.input_tokens += usage.input_tokens;
        entry.output_tokens += usage.output_tokens;
        entry.cache_creation_input_tokens += usage.cache_creation_input_tokens;
        entry.cache_read_input_tokens += usage.cache_read_input_tokens;

        if let Some(pricing) = pricing_for_model(model) {
            let cost = usage.estimate_cost_usd_with_pricing(pricing);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let cost_cents = (cost.total_cost_usd() * 100.0) as u64;
            self.cumulative_cost_cents += cost_cents;
        }
    }

    fn is_budget_constrained(&self) -> bool {
        if let Some(ceiling) = self.config.cost_ceiling_cents {
            // Trigger constraint at 80% of ceiling
            self.cumulative_cost_cents >= ceiling * 80 / 100
        } else {
            false
        }
    }
}

impl<C: ApiClient> ApiClient for ModelRouter<C> {
    fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
        let tier = if self.is_budget_constrained() {
            ComplexityTier::Simple
        } else {
            classify_request(&request, &self.config)
        };

        let (model, events) = match tier {
            ComplexityTier::Simple => {
                if let Some((model, client)) = &mut self.simple_client {
                    let m = model.clone();
                    (m, client.stream(request)?)
                } else {
                    let m = self.default_client.0.clone();
                    (m, self.default_client.1.stream(request)?)
                }
            }
            ComplexityTier::Default => {
                let m = self.default_client.0.clone();
                (m, self.default_client.1.stream(request)?)
            }
            ComplexityTier::Complex => {
                if let Some((model, client)) = &mut self.complex_client {
                    let m = model.clone();
                    (m, client.stream(request)?)
                } else {
                    let m = self.default_client.0.clone();
                    (m, self.default_client.1.stream(request)?)
                }
            }
        };

        // Extract usage from events and record
        for event in &events {
            if let AssistantEvent::Usage(usage) = event {
                self.record_usage(&model, *usage);
            }
        }

        // Prepend a ModelSelected event so the terminal can display which model was used
        let mut result = vec![AssistantEvent::ModelSelected(model)];
        result.extend(events);
        Ok(result)
    }
}

/// Classify a request into a complexity tier based on heuristics and
/// user-defined routing rules.
#[must_use]
pub fn classify_request(request: &ApiRequest, config: &RouterConfig) -> ComplexityTier {
    let tool_use_count = request
        .messages
        .iter()
        .flat_map(|msg| &msg.blocks)
        .filter(|block| matches!(block, ContentBlock::ToolUse { .. }))
        .count();
    let message_count = request.messages.len();

    // Check user-defined rules first (in order)
    for rule in &config.rules {
        let matches = match rule.condition {
            crate::config::RoutingCondition::ToolCountAbove(threshold) => {
                tool_use_count > threshold
            }
            crate::config::RoutingCondition::MessageCountAbove(threshold) => {
                message_count > threshold
            }
            crate::config::RoutingCondition::ExtendedThinking => {
                // Check if system prompt mentions extended thinking
                request
                    .system_prompt
                    .iter()
                    .any(|s| s.contains("extended") || s.contains("thinking"))
            }
        };
        if matches {
            // Map the model name in the rule to a tier
            if config.complex_model.as_deref() == Some(&rule.model) {
                return ComplexityTier::Complex;
            }
            if config.simple_model.as_deref() == Some(&rule.model) {
                return ComplexityTier::Simple;
            }
            return ComplexityTier::Default;
        }
    }

    // Default heuristics
    if tool_use_count > 5 || message_count > 20 {
        return ComplexityTier::Complex;
    }
    if tool_use_count == 0 && message_count <= 4 {
        return ComplexityTier::Simple;
    }

    ComplexityTier::Default
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{RouterConfig, RoutingCondition, RoutingRule};
    use crate::conversation::{ApiClient, ApiRequest, AssistantEvent, RuntimeError};
    use crate::session::{ContentBlock, ConversationMessage, MessageRole};
    use crate::usage::TokenUsage;

    /// A mock API client that returns configurable events.
    struct MockApiClient {
        events: Vec<AssistantEvent>,
    }

    impl MockApiClient {
        fn new(events: Vec<AssistantEvent>) -> Self {
            Self { events }
        }
    }

    impl ApiClient for MockApiClient {
        fn stream(&mut self, _request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            Ok(self.events.clone())
        }
    }

    fn simple_config() -> RouterConfig {
        RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: Some("opus".to_string()),
            simple_model: Some("haiku".to_string()),
            cost_ceiling_cents: None,
            rules: Vec::new(),
        }
    }

    fn make_request(tool_count: usize, message_count: usize) -> ApiRequest {
        let mut messages = Vec::new();
        for _ in 0..message_count {
            let mut blocks = vec![ContentBlock::Text {
                text: "hello".to_string(),
            }];
            for i in 0..tool_count {
                blocks.push(ContentBlock::ToolUse {
                    id: format!("tool_{i}"),
                    name: "bash".to_string(),
                    input: "{}".to_string(),
                });
            }
            messages.push(ConversationMessage {
                role: MessageRole::User,
                blocks,
                usage: None,
            });
        }
        ApiRequest {
            system_prompt: Vec::new(),
            messages,
        }
    }

    #[test]
    fn classifies_simple_request() {
        let config = simple_config();
        let request = make_request(0, 2);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Simple);
    }

    #[test]
    fn classifies_default_request() {
        let config = simple_config();
        // 1 tool * 5 messages = 5 tool uses (not >5), 5 messages (not <=4 and not >20)
        let request = make_request(1, 5);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Default);
    }

    #[test]
    fn classifies_complex_request_by_tool_count() {
        let config = simple_config();
        let request = make_request(6, 5);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Complex);
    }

    #[test]
    fn classifies_complex_request_by_message_count() {
        let config = simple_config();
        let request = make_request(0, 21);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Complex);
    }

    #[test]
    fn custom_rules_take_precedence() {
        let config = RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: Some("opus".to_string()),
            simple_model: Some("haiku".to_string()),
            cost_ceiling_cents: None,
            rules: vec![RoutingRule {
                condition: RoutingCondition::ToolCountAbove(2),
                model: "opus".to_string(),
            }],
        };
        // 3 tools normally would be Default, but rule forces Complex
        let request = make_request(3, 5);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Complex);
    }

    #[test]
    fn budget_constraint_forces_simple() {
        let usage_event = AssistantEvent::Usage(TokenUsage {
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
        });
        let default_client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("ok".to_string()),
            usage_event.clone(),
            AssistantEvent::MessageStop,
        ]);
        let simple_client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("cheap".to_string()),
            usage_event,
            AssistantEvent::MessageStop,
        ]);

        let config = RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: None,
            simple_model: Some("haiku".to_string()),
            cost_ceiling_cents: Some(100), // $1.00 ceiling
            rules: Vec::new(),
        };

        let mut router = ModelRouter::new(
            "sonnet".to_string(),
            default_client,
            Some(("haiku".to_string(), simple_client)),
            None,
            config,
        );

        // Artificially set cost to 85% of ceiling
        router.cumulative_cost_cents = 85;

        let request = make_request(0, 10); // Normally Default tier
        let events = router.stream(request).expect("stream should succeed");

        // Should have been routed to simple (haiku) due to budget constraint
        assert!(events
            .iter()
            .any(|e| matches!(e, AssistantEvent::TextDelta(t) if t == "cheap")));
    }

    #[test]
    fn fallback_to_default_when_tier_missing() {
        let usage_event = AssistantEvent::Usage(TokenUsage {
            input_tokens: 0,
            output_tokens: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
        });
        let default_client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("default".to_string()),
            usage_event,
            AssistantEvent::MessageStop,
        ]);

        let config = RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: Some("opus".to_string()),
            simple_model: None, // No simple client
            cost_ceiling_cents: None,
            rules: Vec::new(),
        };

        let mut router = ModelRouter::new(
            "sonnet".to_string(),
            default_client,
            None, // No simple client provided
            None,
            config,
        );

        let request = make_request(0, 2); // Would be Simple tier
        let events = router.stream(request).expect("stream should succeed");

        // Should fall back to default since simple is unavailable
        assert!(events
            .iter()
            .any(|e| matches!(e, AssistantEvent::TextDelta(t) if t == "default")));
    }

    #[test]
    fn per_model_usage_tracks_correctly() {
        let usage_event = AssistantEvent::Usage(TokenUsage {
            input_tokens: 100,
            output_tokens: 50,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
        });
        let default_client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("ok".to_string()),
            usage_event,
            AssistantEvent::MessageStop,
        ]);

        let config = simple_config();
        let mut router = ModelRouter::new(
            "claude-sonnet-4-20250514".to_string(),
            default_client,
            None,
            None,
            config,
        );

        let request = make_request(2, 10);
        router.stream(request).expect("stream should succeed");

        let usage = router.per_model_usage();
        assert!(usage.contains_key("claude-sonnet-4-20250514"));
        let sonnet_usage = usage.get("claude-sonnet-4-20250514").unwrap();
        assert_eq!(sonnet_usage.input_tokens, 100);
        assert_eq!(sonnet_usage.output_tokens, 50);
    }

    #[test]
    fn empty_messages_classifies_as_simple() {
        let config = simple_config();
        let request = ApiRequest {
            system_prompt: Vec::new(),
            messages: Vec::new(),
        };
        assert_eq!(classify_request(&request, &config), ComplexityTier::Simple);
    }

    #[test]
    fn zero_tool_threshold_rule_triggers() {
        let config = RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: Some("opus".to_string()),
            simple_model: None,
            cost_ceiling_cents: None,
            rules: vec![RoutingRule {
                condition: RoutingCondition::ToolCountAbove(0),
                model: "opus".to_string(),
            }],
        };
        let request = make_request(1, 1);
        assert_eq!(classify_request(&request, &config), ComplexityTier::Complex);
    }

    #[test]
    fn cost_accumulates_across_multiple_calls() {
        let usage_event = AssistantEvent::Usage(TokenUsage {
            input_tokens: 1000,
            output_tokens: 500,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
        });
        let client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("ok".to_string()),
            usage_event,
            AssistantEvent::MessageStop,
        ]);

        let config = RouterConfig {
            default_model: "claude-sonnet-4-20250514".to_string(),
            complex_model: None,
            simple_model: None,
            cost_ceiling_cents: None,
            rules: Vec::new(),
        };

        let mut router = ModelRouter::new(
            "claude-sonnet-4-20250514".to_string(),
            client,
            None,
            None,
            config,
        );

        for _ in 0..3 {
            let request = make_request(1, 5);
            router.stream(request).expect("should succeed");
        }

        assert!(
            router.cumulative_cost_cents() > 0,
            "cost should accumulate after 3 calls"
        );
        let usage = router.per_model_usage();
        let sonnet = usage.get("claude-sonnet-4-20250514").unwrap();
        assert_eq!(sonnet.input_tokens, 3000);
        assert_eq!(sonnet.output_tokens, 1500);
    }

    #[test]
    fn all_tiers_missing_uses_default() {
        let client = MockApiClient::new(vec![
            AssistantEvent::TextDelta("default".to_string()),
            AssistantEvent::Usage(TokenUsage::default()),
            AssistantEvent::MessageStop,
        ]);

        let config = RouterConfig {
            default_model: "sonnet".to_string(),
            complex_model: None,
            simple_model: None,
            cost_ceiling_cents: None,
            rules: Vec::new(),
        };

        let mut router = ModelRouter::new(
            "sonnet".to_string(),
            client,
            None,
            None,
            config,
        );

        // This would classify as Complex (21 messages), but no complex client
        let request = make_request(0, 21);
        let events = router.stream(request).expect("should succeed");
        assert!(events
            .iter()
            .any(|e| matches!(e, AssistantEvent::TextDelta(t) if t == "default")));
    }
}
