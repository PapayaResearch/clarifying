import dataclasses
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from clarify.utils.agents import Asker, build_transcript_messages
from clarify.utils.schema import Completion, Turn

sys.path.insert(0, str(Path(__file__).parent / "a_mpqc" / "banner_qa_experiments" / "src"))

import banner_prompt_loader as pl

# Our adapted prompts take precedence over theirs
OUR_PROMPTS = Path(__file__).parent / "ampqc_prompts"
read_their_prompt = pl._read_prompt


def read_prompt(name: str) -> str:
    path = OUR_PROMPTS / name
    return path.read_text(encoding="utf-8").strip() if path.exists() else read_their_prompt(name)


pl._read_prompt = read_prompt

# A banner-specific rule in their replanning message, and our wording of it
BANNER_RULE = (
    "- After copy is settled, do not move to color or typography while visible\n"
    "  non-text elements beyond logo and CTA remain ungrounded; prefer one short\n"
)
IMAGE_RULE = (
    "- After the main subject is settled, do not move to color or style while other\n"
    "  visible elements remain ungrounded; prefer one short\n"
)

# "Ask me about one specific thing." stands in for their reject channel
DEFLECTION = re.compile(r"(?i)one specific thing")
# "I have no preference." is listed as resolved, in neither their accepted nor their rejected list
NO_PREFERENCE = re.compile(r"(?i)no preference")

# The resolved list is inserted before this point of their replanning message
REPLAN_INSTRUCTION = "\n\nInstruction:\nPropose ONE new question plan"
RESOLVED_BLOCK = (
    "\nQuestion plans the user has no preference on (resolved; do not ask about these again, move to a different"
    " ambiguity):\n{}"
)


@dataclasses.dataclass
class AMPQCAsker(Asker):
    """A-MPQC (Wang et al., 2026) as the questioning policy"""

    # Replanning rounds (their n = 3)
    rounds: int = 3

    def run(
        self,
        request: str,
        answer: Callable[[str, List[Turn]], str],
        max_questions: int,
    ) -> Tuple[List[Turn], Completion, int]:
        if self.mode != "fixed":
            raise ValueError("The A-MPQC baseline is only defined for fixed asking")
        system = pl.load_qa_system_prompt()
        format_instruction = pl.load_format_instruction("adaptive")
        per_round = math.ceil(max_questions / self.rounds) if max_questions else 0

        plan, failures = self._initial_plan(request)
        turns: List[Turn] = []
        history: List[Tuple[str, str]] = []  # answered pairs only, as in their code
        accepted_plans: List[str] = []
        rejected_plans: List[str] = []
        resolved_plans: List[str] = []  # answered with "no preference"
        asked = 0
        for cycle in range(self.rounds):
            new_pairs, rejected = [], []
            for _ in range(min(per_round, max_questions - asked)):
                user_text = pl.build_question_agent_user_message(
                    request,
                    plan,
                    history,
                    format_instruction,
                    is_mpqc_replanning=cycle > 0,
                    is_mpqc_round1=cycle == 0,
                    accepted_question_plans=accepted_plans if cycle > 0 else None,
                    rejected_question_plans=rejected_plans if cycle > 0 else None,
                )
                if cycle > 0:
                    user_text = user_text.replace(BANNER_RULE, IMAGE_RULE, 1)
                if cycle > 0 and resolved_plans:
                    user_text = user_text.replace(REPLAN_INSTRUCTION, RESOLVED_BLOCK.format("\n".join(resolved_plans)) + REPLAN_INSTRUCTION, 1)
                completion, raw_plan, question = self._question(system, user_text)
                reply = answer(question, turns)
                turns.append(Turn(role="agent_question", text=question, reasoning=completion.reasoning))
                turns.append(Turn(role="user_answer", text=reply))
                asked += 1
                if NO_PREFERENCE.search(reply) and not DEFLECTION.search(reply):
                    resolved_plans.append(raw_plan)
                    history.append((question, reply))
                elif DEFLECTION.search(reply):
                    rejected_plans.append(raw_plan)
                    rejected.append({"question_text": question, "raw_question_text": raw_plan, "reason": "Rejected by answerer"})
                else:
                    accepted_plans.append(raw_plan)
                    history.append((question, reply))
                    new_pairs.append((question, reply))
            # No update after the last question
            if new_pairs and asked < max_questions:
                plan, failed = self._update_plan(plan, new_pairs, rejected)
                failures += failed
        if failures:
            logging.warning("A-MPQC baseline: %d plan calls could not be parsed and kept the previous plan", failures)
        final = self.model.complete(build_transcript_messages(self.final_prompt, request, turns))
        return turns, final, asked

    def _question(self, system: str, user_text: str, attempts: int = 3) -> Tuple[Completion, str, str]:
        """Returns (completion, raw `QUESTION | NEXT` line, question for the user)."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
        for _ in range(attempts):
            completion = self.model.complete(messages)
            raw_plan = completion.text.strip()
            question = pl.prepare_user_agent_question(raw_plan)
            if question:
                return completion, raw_plan, question
            logging.warning("A-MPQC baseline: empty question, retrying")
        raise ValueError("A-MPQC baseline: no question after %d attempts" % attempts)

    def _initial_plan(self, request: str) -> Tuple[Dict, int]:
        """Their initial plan. Falls back to the request itself if it cannot be parsed."""
        prompt = pl.build_initial_plan_prompt(request, has_logo=False)
        plan = self._plan_call([{"role": "user", "content": prompt}])
        if plan is None:
            return {"image_plan": {"description": request}}, 1
        return plan.get("design_plan", plan), 0

    def _update_plan(self, plan: Dict, new_pairs: List[Tuple[str, str]], rejected: List[Dict]) -> Tuple[Dict, int]:
        """Their plan update from the round's accepted pairs. Keeps the previous plan if it cannot be parsed."""
        system, user_text = pl.load_plan_updater_messages(plan, new_pairs)
        updated = self._plan_call([{"role": "system", "content": system}, {"role": "user", "content": user_text}])
        if updated is None:
            return plan, 1
        if rejected:
            updated["avoid_designs"] = rejected
        return updated, 0

    def _plan_call(self, messages: List[Dict[str, str]], attempts: int = 3):
        """A plan as JSON, retried when invalid. None if every attempt fails."""
        for _ in range(attempts):
            match = re.search(r"\{.*\}", self.model.complete(messages).text, re.DOTALL)
            try:
                plan = json.loads(match.group(0)) if match else None
            except ValueError:
                plan = None
            if isinstance(plan, dict):
                return plan
            logging.warning("A-MPQC baseline: plan is not valid JSON, retrying")
        return None
