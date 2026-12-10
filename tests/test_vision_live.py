"""Live smoke test for the multimodal (base64 image) path.

Opt-in - it makes a real, paid vision API call. Run with:
    RUN_LIVE_LLM_TESTS=1 pytest tests/test_vision_live.py -v -s

It renders a tiny image whose only feature is a big red square, base64-encodes it
with the Explainability Agent's OWN encoder (`_data_url`), and sends it to the
Explainability Agent's OWN vision client/model (OpenRouter). This validates the exact request shape the agent uses
end to end - data URL, message format, provider auth - and confirms the model
actually *sees* the image (its answer must mention "red"). `-s` prints the reply.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from agents import explainability_agent as xai

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_TESTS") != "1",
    reason="set RUN_LIVE_LLM_TESTS=1 to run the live vision (base64 image) test",
)


def _render_red_square(path: str) -> None:
    """A plain image that is mostly a big red square on white."""

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.add_patch(plt.Rectangle((0.2, 0.2), 0.6, 0.6, color="red"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.savefig(path, format="png", dpi=100)
    plt.close(fig)


def test_vision_model_reads_a_base64_image(tmp_path):
    image_path = tmp_path / "red_square.png"
    _render_red_square(str(image_path))

    data_url = xai._data_url(str(image_path))  # the agent's own base64 data-URL encoder
    assert data_url.startswith("data:image/png;base64,") and len(data_url) > 200

    client = xai._get_narration_client()  # same OpenRouter client as the agent
    model = xai._narration_model()

    response = client.chat.completions.create(
        model=model,
        max_tokens=50,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single colour is the large shape in this image? Answer in one word."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )

    answer = (response.choices[0].message.content or "").strip().lower()
    usage = getattr(response, "usage", None)
    print(f"\n[model={model}] vision answer: {answer!r}")
    if usage is not None:
        print(f"[usage] prompt(input incl. image)={getattr(usage, 'prompt_tokens', '?')} "
              f"completion(output)={getattr(usage, 'completion_tokens', '?')} "
              f"total={getattr(usage, 'total_tokens', '?')}")

    assert answer, "empty response from the vision model"
    assert "red" in answer, f"expected the model to see red; got: {answer!r}"
