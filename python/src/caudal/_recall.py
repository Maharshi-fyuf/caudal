"""Recall built only from next(), shared by embedded and server clients."""

from __future__ import annotations

from typing import Callable, Iterable

from caudal.errors import InvalidInput


def recall(next_items: Callable[[str, str, int], list[dict]], space_id: str, *,
           user: str, topics: Iterable[str] = (), k: int = 5,
           candidate_k: int = 50) -> list[dict]:
    if k < 1 or candidate_k < 1:
        raise InvalidInput("give positive k and candidate_k values for recall")
    limit = max(k, candidate_k)
    mine = {i["id"]: i["score"] for i in next_items(space_id, user, limit)}
    linked: dict[str, float] = {}
    for topic in dict.fromkeys(topics):
        for item in next_items(space_id, topic, limit):
            entity = item["id"]
            if not entity.startswith("topic:"):
                linked[entity] = linked.get(entity, 0.0) + item["score"]

    if linked:
        scores = {entity: score + mine.get(entity, 0.0) for entity, score in linked.items()}
    else:
        scores = {entity: score for entity, score in mine.items()
                  if not entity.startswith("topic:")}
    ordered = sorted(scores, key=lambda entity: (-scores[entity], entity))[:k]
    return [{"id": entity, "score": scores[entity]} for entity in ordered]
