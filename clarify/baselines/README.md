# Baselines

We adapt questioning policies of other papers, and run them using our evaluation environment under fixed asking. In
each, only the method of clarification is theirs: the model, the question budget, the user simulator, the final
description step and the judge are the same as ours.

## [Proactive Agents for Multi-Turn Text-to-Image Generation Under Uncertainty](https://arxiv.org/abs/2412.06771) (Hahn et al., 2025)

`proactive_asker.py` adapts their principle-prompted agent (Ag3), the best agent in their paper, to fixed asking, and
serves our `ChatModel` through their `LLM` interface in place of their Vertex AI client. Their code
(`proactive_t2i_agents`) is unchanged.

We skip the Ag3 agent's belief-graph parsing, which its questions never use. A failed question is retried.

## [Agentic Model Predictive Questioning Control in Visual Design](https://openreview.net/forum?id=hvrnTzLyM7) (Wang et al., ICML 2026)

`ampqc_asker.py` follows their adaptive MPQC mode: an initial plan, then rounds of question plans with a plan update
and replanning after each round. Their code (`a_mpqc`) is unchanged, and its prompt loader builds every message.
`ampqc_prompts/` holds the prompts we adapted; all others are read from their repository.

Adaptations:

- **Prompts:** we change banner terms to match a general image generation task.
- **Budget:** our question budget k is split over their 3 rounds, ceil(k / 3) questions per round.
- **Rejections:** their user simulator can reject a question. Ours cannot, so its deflection of an overly broad
  question is read as a rejection.
- **"No preference" answers:** their simulator never gives these. We list such questions as resolved, in neither
  their accepted nor their rejected list.
- **NEXT:** our simulator sees only the question, so no question is rejected for its NEXT.
- **Retries:** an invalid plan or an empty question is retried.
