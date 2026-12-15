"""Topic recall combines topic links with the user's own preference."""

from __future__ import annotations

import pytest

import caudal


@pytest.fixture(params=["embedded", "server"])
def memory(request, tmp_path, fake_caudal):
    links = {
        "user:me": [("topic:strollers", 8), ("product:car", 7),
                    ("product:koala", 3), ("product:brisa", 1)],
        "topic:strollers": [("topic:shopping", 10), ("product:brisa", 2),
                            ("product:koala", 2)],
        "topic:travel": [("product:brisa", 4), ("product:bag", 1)],
    }
    if request.param == "embedded":
        mem = caudal.Store(tmp_path / "recall.db", clock=lambda: 1_000_000_020.0)
        mem.events("chat", [{"src": src, "dst": dst, "intensity": score}
                            for src, items in links.items() for dst, score in items])
    else:
        fake_caudal.next_items = {
            src: [{"id": dst, "score": float(score)} for dst, score in items]
            for src, items in links.items()
        }
        mem = caudal.Server(fake_caudal.url, "secret")
    return mem


def test_user_choice_wins_a_topic_tie(memory):
    assert memory.recall("chat", user="user:me", topics=["topic:strollers"], k=1) == [
        {"id": "product:koala", "score": 5.0},
    ]


def test_topics_add_scores_and_duplicates_count_once(memory):
    assert memory.recall("chat", user="user:me",
                         topics=["topic:strollers", "topic:travel", "topic:strollers"]) == [
        {"id": "product:brisa", "score": 7.0},
        {"id": "product:koala", "score": 5.0},
        {"id": "product:bag", "score": 1.0},
    ]


def test_topic_items_do_not_require_a_user_link(memory):
    assert memory.recall("chat", user="user:unknown", topics=["topic:travel"]) == [
        {"id": "product:brisa", "score": 4.0},
        {"id": "product:bag", "score": 1.0},
    ]


@pytest.mark.parametrize("topics", [[], ["topic:unknown"]])
def test_no_topic_items_falls_back_to_the_users_items(memory, topics):
    assert memory.recall("chat", user="user:me", topics=topics, k=2) == [
        {"id": "product:car", "score": 7.0},
        {"id": "product:koala", "score": 3.0},
    ]


def test_unknown_user_and_topics_return_nothing(memory):
    assert memory.recall("chat", user="unknown", topics=["topic:unknown"]) == []


def test_score_ties_use_entity_id(memory):
    assert memory.recall("chat", user="unknown", topics=["topic:strollers"]) == [
        {"id": "product:brisa", "score": 2.0},
        {"id": "product:koala", "score": 2.0},
    ]


def test_server_uses_only_next_and_preserves_auth(fake_caudal):
    fake_caudal.next_items = {}
    caudal.Server(fake_caudal.url, "secret").recall(
        "chat", user="user:me", topics=["topic:strollers", "topic:strollers"], candidate_k=12)
    assert [r["params"] for r in fake_caudal.requests] == [
        {"space": "chat", "src": "user:me", "k": "12"},
        {"space": "chat", "src": "topic:strollers", "k": "12"},
    ]
    assert all(r["method"] == "GET" and r["path"] == "/api/v1/next"
               and r["headers"]["Authorization"] == "Bearer secret"
               for r in fake_caudal.requests)


def test_fetches_at_least_the_requested_result_count(fake_caudal):
    fake_caudal.next_items = {}
    caudal.Server(fake_caudal.url).recall("chat", user="u", k=15, candidate_k=10)
    assert fake_caudal.requests[0]["params"]["k"] == "15"


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -1}, {"candidate_k": 0}])
def test_invalid_limits_say_what_to_do(memory, kwargs):
    with pytest.raises(caudal.InvalidInput, match="positive"):
        memory.recall("chat", user="user:me", **kwargs)


def test_server_errors_are_not_hidden(fake_caudal):
    fake_caudal.status = 401
    with pytest.raises(caudal.Unauthorized):
        caudal.Server(fake_caudal.url).recall("chat", user="user:me")
