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

from agent.llm_parser import ActionParser


@dataclasses.dataclass
class ProactiveAsker(Asker):
    """The principle-prompted agent (Ag3) of Hahn et al. (2025) as the questioning policy."""

    prompts: dict[str, str]

    def run(
        self,
        request: str,
        answer: Callable[[str, List[Turn]], str],
        max_questions: int,
    ) -> Tuple[List[Turn], Completion, int]:
        if self.mode != "fixed":
            raise ValueError("The proactive baseline is only defined for fixed asking")
        llm = LLM(self.model)
        parser = ActionParser(llm)
        description = request
        history: List[str] = []
        turns: List[Turn] = []
        for n in range(max_questions):
            if description == request:
                prompt = self.prompts["first_question"].format(user_request=request)
            else:
                prompt = self.prompts["follow_up_question"].format(chat_history="\n".join(history))
            question = self._select_action(parser, prompt + "\n" + self.prompts["question_instructions"])
            reply = answer(question, turns)
            turns.append(Turn(role="agent_question", text=question))
            turns.append(Turn(role="user_answer", text=reply))
            # No update after the last answer
            if n + 1 < max_questions:
                history.append(f"<question> {question} </question>\n<answer> {reply} </answer>")
                statement = llm.generate(self.prompts["rewrite_exchange"].format(question=question, answer=reply))
                description = llm.generate(
                    self.prompts["update_description"].format(description=description, statement=statement)
                )
        final = self.model.complete(build_transcript_messages(self.final_prompt, request, turns))
        return turns, final, len(turns) // 2

    @staticmethod
    def _select_action(parser: ActionParser, prompt: str, attempts: int = 3) -> str:
        """Their question selection, retried when the reply has no <question> markers."""
        for attempt in range(attempts):
            try:
                return parser.run_generate(prompt)
            except Exception:
                if attempt + 1 == attempts:
                    raise
                logging.warning("Proactive baseline: question selection failed, retrying")
