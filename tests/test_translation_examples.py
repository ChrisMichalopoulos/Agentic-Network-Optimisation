"""Translation accuracy evaluation against tests/fixtures/translation_examples.json.

These tests make real OpenAI API calls and are skipped by default. Run them
explicitly with:

    RUN_LIVE_LLM_TESTS=1 pytest tests/test_translation_examples.py -v
"""

import json
import os
from pathlib import Path

import pytest

from agents import translation_agent

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_TESTS") != "1",
    reason="set RUN_LIVE_LLM_TESTS=1 to run live OpenAI translation accuracy tests",
)

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "translation_examples.json"
EXAMPLES = json.loads(FIXTURES_PATH.read_text())


@pytest.mark.parametrize("example", EXAMPLES, ids=[ex["nl_input"] for ex in EXAMPLES])
def test_translation_extracts_expected_parameters(example):
    result = translation_agent.run(example["nl_input"])

    hard_params = {c.parameter for c in result.hard}
    soft_params = {c.parameter for c in result.soft}

    assert hard_params == set(example["expected_hard_parameters"])
    assert soft_params == set(example["expected_soft_parameters"])
