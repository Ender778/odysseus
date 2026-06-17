"""Regression tests for the tool-support heuristic in stream_agent_loop.

Verifies the key cases:
  1. deepseek-r1 on a local Ollama endpoint must NOT enable native tool schemas
     (Ollama returns HTTP 400 for these models when tools are sent).
  2. Any local Ollama model — reached via the native /api URL OR the
     OpenAI-compatible /v1 URL — must take the text-only (fenced tool-block)
     path, because models like gemma4/qwen3.5 emit a single native tool_call
     token then stop (or an empty completion over /v1), which the agent loop
     can't act on (issues #1567, /v1-bypass follow-up).
  3. The per-endpoint supports_tools=True override still forces native tools.
  4. api.deepseek.com / other cloud hosts must still be treated as tool-capable
     via the host allow-list (_API_HOSTS), so cloud users keep working.
"""
import pytest
from src.agent_loop import _API_HOSTS
from src.llm_core import _is_ollama_endpoint


def _compute_is_api_model(model: str, endpoint_url: str, endpoint_supports=None) -> bool:
    """Replicate the heuristic from stream_agent_loop without side effects.

    Mirrors the real gate, including the Ollama-endpoint check that routes local
    Ollama (any path) to the text-only tool path. Uses the production
    _is_ollama_endpoint so the two can't silently drift.
    """
    model_lc = model.lower()

    model_supports_tools = any(kw in model_lc for kw in (
        "gpt-4", "gpt-5", "gpt-o", "claude", "gemini", "gemma",
        "qwen3", "qwen2.5", "mixtral", "mistral", "llama-3.1", "llama-3.2",
        "llama-3.3", "llama-4",
        "minimax", "kimi", "yi-", "phi-3", "phi-4", "command-r",
        "glm-4", "internlm", "hermes",
        "deepseek-v", "deepseek-chat",
    ))
    model_no_tools = any(kw in model_lc for kw in (
        "deepseek-r1",
    ))
    is_ollama = _is_ollama_endpoint(endpoint_url or "")

    if endpoint_supports is True:
        return True
    if endpoint_supports is False or model_no_tools or is_ollama:
        return False
    return any(h in endpoint_url for h in _API_HOSTS) or model_supports_tools


class TestDeepSeekToolSupport:
    # --- local Ollama cases (must NOT get tool schemas) ---

    def test_deepseek_r1_7b_local_ollama_no_tools(self):
        result = _compute_is_api_model(
            "deepseek-r1:7b", "http://localhost:11434/v1"
        )
        assert result is False, (
            "deepseek-r1:7b on Ollama must not enable tool schemas "
            "(Ollama returns HTTP 400 for this model)"
        )

    def test_deepseek_r1_14b_local_no_tools(self):
        assert _compute_is_api_model("deepseek-r1:14b", "http://localhost:11434/v1") is False

    def test_deepseek_r1_70b_local_no_tools(self):
        assert _compute_is_api_model("deepseek-r1:70b", "http://127.0.0.1:11434/v1") is False

    def test_deepseek_r1_via_docker_no_tools(self):
        assert _compute_is_api_model(
            "deepseek-r1:7b", "http://host.docker.internal:11434/v1"
        ) is False

    # --- cloud API cases (must still get tool schemas) ---

    def test_deepseek_cloud_api_gets_tools(self):
        result = _compute_is_api_model(
            "deepseek-chat", "https://api.deepseek.com/v1"
        )
        assert result is True, (
            "api.deepseek.com must be treated as tool-capable via _API_HOSTS"
        )

    def test_deepseek_v3_cloud_gets_tools(self):
        assert _compute_is_api_model("deepseek-v3", "https://api.deepseek.com/v1") is True

    def test_deepseek_v2_cloud_gets_tools(self):
        assert _compute_is_api_model("deepseek-v2.5", "https://api.deepseek.com/v1") is True

    # --- endpoint_supports override takes priority ---

    def test_endpoint_supports_true_overrides_blocklist(self):
        """A user who explicitly sets supports_tools=True on their endpoint
        can force tool schemas even for deepseek-r1 (e.g. custom server)."""
        result = _compute_is_api_model(
            "deepseek-r1:7b", "http://localhost:11434/v1", endpoint_supports=True
        )
        assert result is True

    def test_endpoint_supports_false_overrides_cloud(self):
        """supports_tools=False on an endpoint gates even cloud APIs."""
        result = _compute_is_api_model(
            "deepseek-chat", "https://api.deepseek.com/v1", endpoint_supports=False
        )
        assert result is False


class TestLocalOllamaToolGate:
    """Local Ollama models take the text-only path on BOTH /api and /v1 URLs.

    Native function calling on local Ollama is unreliable for these models
    (gemma/qwen emit a native tool_call token then stop, or return an empty
    completion over /v1). The /api form was already gated; these tests pin the
    /v1 form to the same behavior so a /v1-registered endpoint can't slip past.
    """

    def test_gemma4_local_v1_no_tools(self):
        # The original bug report: gemma4 over /v1 in agent mode returned an
        # empty response because 21 native tool schemas were sent.
        assert _compute_is_api_model("gemma4:latest", "http://127.0.0.1:11434/v1") is False

    def test_gemma4_local_api_no_tools(self):
        assert _compute_is_api_model("gemma4:latest", "http://127.0.0.1:11434/api/chat") is False

    def test_qwen_local_v1_no_tools(self):
        assert _compute_is_api_model("qwen2.5:14b", "http://localhost:11434/v1") is False

    def test_qwen_local_api_no_tools(self):
        assert _compute_is_api_model("qwen2.5:14b", "http://localhost:11434/api/chat") is False

    def test_llama_local_v1_no_tools(self):
        assert _compute_is_api_model("llama3.2:3b", "http://localhost:11434/v1") is False

    def test_local_ollama_tools_restored_by_override(self):
        """A user whose local server genuinely supports native tools can opt back
        in per-endpoint, even on /v1."""
        assert _compute_is_api_model(
            "qwen2.5:14b", "http://localhost:11434/v1", endpoint_supports=True
        ) is True

    def test_local_vllm_other_port_still_gets_tools(self):
        """A local vLLM/LM Studio server (non-11434 port) is not Ollama, so a
        tool-capable model served there keeps native function calling."""
        assert _compute_is_api_model("qwen2.5:14b", "http://localhost:8000/v1") is True


class TestIsOllamaEndpoint:
    """Direct coverage for the path-agnostic Ollama detector used by the gate."""

    def test_local_v1_is_ollama(self):
        assert _is_ollama_endpoint("http://127.0.0.1:11434/v1/chat/completions") is True

    def test_local_api_is_ollama(self):
        assert _is_ollama_endpoint("http://localhost:11434/api/chat") is True

    def test_port_11434_any_host_is_ollama(self):
        assert _is_ollama_endpoint("http://192.168.1.50:11434/v1") is True

    def test_ollama_cloud_is_ollama(self):
        assert _is_ollama_endpoint("https://ollama.com/v1/chat/completions") is True

    def test_deepseek_cloud_is_not_ollama(self):
        assert _is_ollama_endpoint("https://api.deepseek.com/v1") is False

    def test_openai_cloud_is_not_ollama(self):
        assert _is_ollama_endpoint("https://api.openai.com/v1") is False

    def test_local_vllm_other_port_is_not_ollama(self):
        # A local vLLM / LM Studio server on a non-11434 port supports native
        # tools and must NOT be forced onto the text-only path.
        assert _is_ollama_endpoint("http://localhost:8000/v1") is False
        assert _is_ollama_endpoint("http://127.0.0.1:1234/v1") is False

    def test_empty_url_is_not_ollama(self):
        assert _is_ollama_endpoint("") is False


class TestApiHostsContainsDeepSeek:
    def test_api_deepseek_com_in_api_hosts(self):
        assert "api.deepseek.com" in _API_HOSTS

    def test_deepseek_com_in_api_hosts(self):
        assert "deepseek.com" in _API_HOSTS
