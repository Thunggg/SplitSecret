"""Unified LLM client package (AWS Bedrock Converse API, Local HF/vLLM, Mock)."""

from splitsecret.llm.client import (
    BaseLLMClient,
    BedrockLLMClient,
    LLMResponse,
    LocalHFLLMClient,
    MockLLMClient,
    ModelSpec,
    create_llm_client,
    get_bedrock_auth_mode,
    has_aws_credentials,
    load_models_config,
    load_project_dotenv,
)

__all__ = [
    "BaseLLMClient",
    "BedrockLLMClient",
    "LLMResponse",
    "LocalHFLLMClient",
    "MockLLMClient",
    "ModelSpec",
    "create_llm_client",
    "get_bedrock_auth_mode",
    "has_aws_credentials",
    "load_models_config",
    "load_project_dotenv",
]
