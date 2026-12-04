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

# "Ask me about one specific thing." stands in for their reject channel
DEFLECTION = re.compile(r"(?i)one specific thing")
# "I have no preference." is listed as resolved, in neither their accepted nor their rejected list
NO_PREFERENCE = re.compile(r"(?i)no preference")


def _plan_text(plan: Dict) -> str:
    return json.dumps(plan, indent=2, ensure_ascii=False) if plan else "No plan yet."


@dataclasses.dataclass
class AMPQCAsker(Asker):
    """A-MPQC (Wang et al., 2026) as the questioning policy"""

    prompts: dict[str, str]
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
                template = self.prompts["first_round" if cycle == 0 else "after_replanning"]
                resolved = ""
                if cycle > 0 and resolved_plans:
                    resolved = "\n" + self.prompts["resolved_topics"].format(plans="\n".join(resolved_plans))
                user_text = template.format(
                    user_request=request,
                    plan=_plan_text(plan),
                    history=pl.format_qa_history_numbered(history),
                    accepted="\n".join(accepted_plans) or "None yet.",
                    rejected="\n".join(rejected_plans) or "None yet.",
                    resolved_topics=resolved,
                    adaptive_format=self.prompts["adaptive_format"],
                )
                completion, raw_plan, question = self._question(self.prompts["question_system"], user_text)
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
        # Only the request is a placeholder; the JSON example contains literal braces.
        prompt = self.prompts["initial_plan"].replace("{user_request}", request)
        plan = self._plan_call([{"role": "user", "content": prompt}])
        if plan is None:
            return {"image_plan": {"description": request}}, 1
        return plan.get("design_plan", plan), 0

    def _update_plan(self, plan: Dict, new_pairs: List[Tuple[str, str]], rejected: List[Dict]) -> Tuple[Dict, int]:
        """Their plan update from the round's accepted pairs. Keeps the previous plan if it cannot be parsed."""
        user_text = self.prompts["update_inputs"].format(
            plan=_plan_text(plan), accepted_pairs=pl.format_accepted_qa_pairs(new_pairs)
        )
        updated = self._plan_call([
            {"role": "system", "content": self.prompts["update_system"]}, {"role": "user", "content": user_text}
        ])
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
