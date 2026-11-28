# Baselines

We adapt questioning policies of other papers, and run them using our evaluation environment under fixed asking. In
each, only the method of clarification is theirs: the model, the question budget, the user simulator, the final
description step and the judge are the same as ours.

## [Proactive Agents for Multi-Turn Text-to-Image Generation Under Uncertainty](https://arxiv.org/abs/2412.06771) (Hahn et al., 2025)

`proactive_asker.py` adapts their principle-prompted agent (Ag3), the best agent in their paper, to fixed asking, and
serves our `ChatModel` through their `LLM` interface in place of their Vertex AI client. Their code
(`proactive_t2i_agents`) is unchanged.

We skip the Ag3 agent's belief-graph parsing, which its questions never use. A failed question is retried.
