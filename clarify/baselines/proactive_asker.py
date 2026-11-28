import dataclasses
import logging
import os
import sys
import types
from typing import Callable, List, Tuple

from clarify.utils.agents import Asker, build_transcript_messages
from clarify.utils.schema import Completion, Turn
from clarify.utils.wrappers import ChatModel


class LLM:
    """Our model behind their LLM interface: one user message in, the model's visible text out."""

    def __init__(self, model: ChatModel):
        self._model = model

    def generate(self, prompt: str) -> str:
        return self._model.complete([{"role": "user", "content": prompt}]).text


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "proactive_t2i_agents"))
sys.modules["agent.utility_classes"] = types.SimpleNamespace(LLM=LLM)

from agent import agent_classes as ac
from agent import data_classes as dc

# Ag3's questions never read the belief graph, so it is not parsed
ac.get_belief_state_from_prompt = lambda prompt, *parsers: dc.BeliefState(all_entities=[], all_relations=[], prompt=prompt)


@dataclasses.dataclass
class ProactiveAsker(Asker):
    """The principle-prompted agent (Ag3) of Hahn et al. (2025) as the questioning policy."""

    def run(
        self,
        request: str,
        answer: Callable[[str, List[Turn]], str],
        max_questions: int,
    ) -> Tuple[List[Turn], Completion, int]:
        if self.mode != "fixed":
            raise ValueError("The proactive baseline is only defined for fixed asking")
        agent = ac.LLMAgent(request, LLM(self.model))
        turns: List[Turn] = []
        for n in range(max_questions):
            question = self._select_action(agent)
            reply = answer(question, turns)
            turns.append(Turn(role="agent_question", text=question))
            turns.append(Turn(role="user_answer", text=reply))
            # No update after the last answer
            if n + 1 < max_questions:
                agent.transition(question, reply)
        final = self.model.complete(build_transcript_messages(self.final_prompt, request, turns))
        return turns, final, len(turns) // 2

    @staticmethod
    def _select_action(agent: ac.Agent, attempts: int = 3) -> str:
        """Their question selection, retried when the reply has no <question> markers."""
        for attempt in range(attempts):
            try:
                return agent.select_action()
            except Exception:
                if attempt + 1 == attempts:
                    raise
                logging.warning("Proactive baseline: question selection failed, retrying")
