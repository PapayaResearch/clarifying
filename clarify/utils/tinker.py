import dataclasses
import logging
from typing import Any, Dict, List, Optional, Tuple

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from clarify.utils.schema import Completion


def make_renderer(base_model: str, tokenizer, thinking: bool) -> Any:
    name = model_info.get_recommended_renderer_name(base_model)
    if not thinking:
        name = f"{name}_disable_thinking"
    return renderers.get_renderer(name, tokenizer)


def make_sampling_params(renderer, max_tokens: int):
    return tinker.types.SamplingParams(max_tokens=max_tokens, stop=renderer.get_stop_sequences())


def split_reasoning(message: Any) -> Tuple[str, str, bool]:
    """The visible text, the reasoning, and whether the response was well formed, for either shape the renderer returns."""
    content = message["content"]
    if isinstance(content, list):
        text = "".join(p["text"] for p in content if p["type"] == "text")
        reasoning = "\n".join(p["thinking"] for p in content if p["type"] == "thinking")  # the renderer's own keys
    else:
        text, reasoning = content, ""
    well_formed = "<think>" not in text and "</think>" not in text
    if "<think>" in text:
        before, _, rest = text.partition("<think>")
        block, _, after = rest.partition("</think>")
        reasoning = "\n".join(x for x in (reasoning, block) if x)
        text = before + after
    if "</think>" in text:
        before, _, text = text.rpartition("</think>")
        reasoning = "\n".join(x for x in (reasoning, before) if x)
    return text.strip(), reasoning.strip(), well_formed


@dataclasses.dataclass
class TinkerModel:
    """The model under test, served by Tinker: one completion per call."""

    sampling_client: Any
    renderer: Any
    sampling_params: Any

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        prompt = self.renderer.build_generation_prompt(messages)
        for _ in range(2):
            result = self.sampling_client.sample(
                prompt=prompt, sampling_params=self.sampling_params, num_samples=1
            ).result()
            sequence = result.sequences[0]
            # The renderer splits a clean response into its reasoning and its visible text
            message, termination = self.renderer.parse_response(sequence.tokens)
            text, reasoning, well_formed = split_reasoning(message)
            if termination.is_clean and well_formed:
                break
            # A completion that hit max_tokens or left a think tag in its text loses its answer: resample once
            logging.warning("%s completion (%d tokens), resampling",
                            "Truncated" if not termination.is_clean else "Malformed", len(sequence.tokens))
        # Token ids and logprobs for the training update
        prompt_tokens = prompt.to_ints()
        meta = {
            "prompt_tokens": prompt_tokens,
            "tokens": list(sequence.tokens),
            "logprobs": list(sequence.logprobs),
        }
        return Completion(
            text=text, meta=meta, reasoning=reasoning or None,
            n_tokens=len(sequence.tokens), n_prompt_tokens=len(prompt_tokens), truncated=not termination.is_clean,
        )


def load_model(checkpoint: Optional[str], base_model: str, max_tokens: int, thinking: bool) -> TinkerModel:
    """Base weights (checkpoint null) or a trained sampler checkpoint as a TinkerModel."""
    service_client = tinker.ServiceClient()
    if checkpoint:
        sampling_client = service_client.create_sampling_client(model_path=checkpoint)
    else:
        sampling_client = service_client.create_sampling_client(base_model=base_model)
    renderer = make_renderer(base_model, get_tokenizer(base_model), thinking)
    return TinkerModel(sampling_client, renderer, make_sampling_params(renderer, max_tokens))
