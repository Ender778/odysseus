"""Tests for URL-aware tool augmentation in stream_agent_loop.

When a user names a concrete URL/domain, the fetch tools (web_fetch/web_search)
must be offered even if semantic tool-RAG didn't surface them — otherwise the
model has no way to reach the link and declines with "I can't access that".
"""
import pytest
from src.agent_loop import _query_has_url


class TestQueryHasUrl:
    @pytest.mark.parametrize("text", [
        "check out my repo here: https://github.com/Ender778/iiSU, and lets diagnose",
        "what does http://example.com say",
        "look at www.example.org/path for details",
        "fetch example.com please",
        "see github.com/foo/bar",
        "read https://docs.python.org/3/library/re.html",
        "user@example.com sent this",  # email domain still implies a fetchable host
    ])
    def test_detects_urls(self, text):
        assert _query_has_url(text) is True

    @pytest.mark.parametrize("text", [
        "",
        "fix the bug in main.py",            # filename, .py not a TLD
        "bump to v1.2.3 today",              # version string
        "run gemma4:latest in agent mode",   # model tag
        "the issue is with ES-DE artwork",   # hyphenated, no TLD
        "diagnose my screen scraping issue", # plain prose
        "the readme.md file is wrong",       # .md not a TLD
    ])
    def test_ignores_non_urls(self, text):
        assert _query_has_url(text) is False

    def test_none_is_safe(self):
        assert _query_has_url(None) is False


def _augment(relevant_tools, query, disabled_tools=None):
    """Replicate the augmentation step from stream_agent_loop."""
    if relevant_tools is not None and _query_has_url(query):
        url_tools = {"web_fetch", "web_search"} - (disabled_tools or set())
        if url_tools - relevant_tools:
            return set(relevant_tools) | url_tools
    return relevant_tools


class TestAugmentation:
    def test_adds_fetch_tools_when_url_present(self):
        before = {"manage_memory", "create_document"}
        after = _augment(before, "diagnose https://github.com/u/r")
        assert {"web_fetch", "web_search"} <= after
        assert {"manage_memory", "create_document"} <= after

    def test_no_change_without_url(self):
        before = {"manage_memory"}
        assert _augment(before, "just chat with me") == before

    def test_none_means_all_tools_left_untouched(self):
        # None = "all tools available"; nothing to augment.
        assert _augment(None, "see https://example.com") is None

    def test_respects_disabled_tools(self):
        before = {"manage_memory"}
        after = _augment(before, "fetch example.com", disabled_tools={"web_search"})
        assert "web_fetch" in after
        assert "web_search" not in after

    def test_idempotent_when_already_present(self):
        before = {"web_fetch", "web_search", "manage_memory"}
        # url_tools - relevant_tools is empty -> returns the original object
        assert _augment(before, "see example.com") is before
