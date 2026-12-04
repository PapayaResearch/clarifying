import csv
import dataclasses
import json
import logging
import os
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import List, Tuple

from tqdm import tqdm

from clarify.utils.judge import RubricJudge
from clarify.utils.misc import clairvoyant_u_rec, read_jsonl, write_jsonl
from clarify.utils.schema import Episode, JudgeResult, TaskInstance, Turn
from clarify.utils.agents import Asker
from clarify.utils.user import UserSimulator
from clarify.utils.wrappers import read_usage, start_usage
from clarify.evaluation.plots import write_plots


@dataclasses.dataclass
class EvaluationPipeline:
    """Runs one agent over synthesized instances, judges every episode, and aggregates."""

    instances_dir: str
    split: str
    agent: Asker
    user: UserSimulator
    judge: RubricJudge
    random_seed: int

    def _load_instances(self) -> List[TaskInstance]:
        path = os.path.join(self.instances_dir, f"instances.{self.split}.jsonl")
        instances = [TaskInstance.from_dict(row) for row in read_jsonl(path)]
        logging.info("Loaded %d %s instances from %s", len(instances), self.split, path)
        return instances

    def _run_episode(self, instance: TaskInstance) -> Tuple[Episode, JudgeResult]:
        # The agent's cap for this instance, cut to what the user is willing to answer
        cap = self.agent.cap(len(instance.redacted_ids))
        budget = self.user.budget(cap, seed=f"{self.random_seed}:{instance.instance_id}")
        start_usage()
        turns, final, n_questions = self.agent.run(
            request=instance.eroded_prompt,
            answer=lambda question, turns: self.user.answer(instance, question, turns),
            max_questions=budget,
        )
        episode = Episode(
            instance_id=instance.instance_id,
            agent_name=self.agent.name,
            turns=turns + [Turn(role="agent_final", text=final.text, reasoning=final.reasoning)],
            final_output=final.text,
            n_questions=n_questions,
            budget=budget,
            usage=read_usage(),
        )
        return episode, self.judge.judge(instance, episode)

    def run(self, results_dir: str, max_workers: int = 8):
        instances = self._load_instances()

        episodes: List[Episode] = []
        judgments: List[JudgeResult] = []
        lock = Lock()
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._run_episode, inst): inst for inst in instances}
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"evaluation[{self.agent.name}]"):
                instance = futures[future]
                try:
                    episode, judgment = future.result()
                except Exception:
                    logging.exception("Episode failed on %s", instance.instance_id)
                    continue
                with lock:
                    episodes.append(episode)
                    judgments.append(judgment)

        write_jsonl(os.path.join(results_dir, "episodes.jsonl"), episodes)
        write_jsonl(os.path.join(results_dir, "judgments.jsonl"), judgments)

        k_by_instance = {i.instance_id: len(i.redacted_ids) for i in instances}
        instance_by_id = {i.instance_id: i for i in instances}

        def clairvoyant(instance: TaskInstance, n_questions: int, weighting: str) -> float:
            return clairvoyant_u_rec([d.importance for d in instance.redacted], n_questions, weighting)

        summary = {
            "agent": self.agent.name,
            "mode": self.agent.mode,
            "user": self.user.name,
            "split": self.split,
            "n_episodes": len(episodes),
            **{
                f"u_rec_{weighting}_mean": round(statistics.mean(j.u_rec[weighting] for j in judgments), 3) if judgments else None
                for weighting in ("llm", "equal")
            },
            **{
                f"clairvoyant_{weighting}_mean": round(statistics.mean(
                    clairvoyant(instance_by_id[e.instance_id], e.n_questions, weighting) for e in episodes
                ), 3) if episodes else None
                for weighting in ("llm", "equal")
            },
            "n_questions_mean": round(statistics.mean(e.n_questions for e in episodes), 2) if episodes else None,
            "budget_mean": round(statistics.mean(e.budget for e in episodes), 2) if episodes else None,
            "planning_gap_mean": round(statistics.mean(e.n_questions - k_by_instance[e.instance_id] for e in episodes), 2) if episodes else None,
        }
        with open(os.path.join(results_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        logging.info("Evaluation summary: %s", json.dumps(summary))
        print(json.dumps(summary, indent=2))

        write_plots(results_dir, episodes, judgments, instances)
