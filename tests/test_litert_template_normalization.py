"""Focused tests for the LiteRT-LM chat template rewrite."""

import pytest

from export_moonbeam_litert import _normalize_jinja_for_litert_lm


SYSTEM_MARKER = "{#- ==================== system message ==================== -#}\n"


def test_normalizer_rejects_template_without_system_marker():
  template = "{{ messages[0].content }} {%- set _sys0 = messages[0].content -%} message.content is sequence"

  with pytest.raises(ValueError, match="system message marker is missing"):
    _normalize_jinja_for_litert_lm(template)


def test_normalizer_injects_sys0_definition_at_system_marker():
  template = SYSTEM_MARKER + "{{ messages[0].content }}"

  normalized = _normalize_jinja_for_litert_lm(template)

  assert "{%- set _sys0 = messages[0].content -%}" in normalized
  assert "{{ _sys0 }}" in normalized
  assert _normalize_jinja_for_litert_lm(normalized) == normalized


def test_unrelated_sys0_text_does_not_skip_normalization():
  template = SYSTEM_MARKER + "{# _sys0 appears in an unrelated comment #}{{ messages[0].content }}"

  normalized = _normalize_jinja_for_litert_lm(template)

  assert "{%- set _sys0 = messages[0].content -%}" in normalized
  assert "{{ _sys0 }}" in normalized


def test_normalization_is_idempotent():
  template = SYSTEM_MARKER + """{{ messages[0].content }}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    '<role>HUMAN</role>' + message.content + '<|role_end|>'
"""

  normalized = _normalize_jinja_for_litert_lm(template)

  assert _normalize_jinja_for_litert_lm(normalized) == normalized
