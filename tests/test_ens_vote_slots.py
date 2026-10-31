"""FN ensemble client (flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py, Lattice 10-29): --vote-slots and
--extra-on-disagree on the finish tail, run in-process against the fake vLLM of test_r64_client_fixes.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["R64_CLIENT"] = str(ROOT / "flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py")

import test_r64_client_fixes as H  # noqa: E402  (loads the client named by R64_CLIENT)

X, Y, Z, W = "[[1, 1], [1, 1]]", "[[2, 2], [2, 2]]", "[[3, 3], [3, 3]]", "[[4, 4], [4, 4]]"
F = ["[[5, 5], [5, 5]]", "[[6, 6], [6, 6]]", "[[7, 1], [1, 7]]", "[[8, 1], [1, 8]]", "[[9, 1], [1, 9]]"]  # distinct follow-ups


def grid(s):
    return [[int(c) for c in row.split(", ")] for row in s.strip("[]").split("], [")]


def run(tmp_path, monkeypatch, first, follow, *switches):
    """first[n-1] = attempt n's try-1 answer, follow[n-1] = its follow-up answer."""
    clock = H.Clock()

    def chat(t, kind, n, body):
        if kind == "first":
            return {"reasoning": 200, "content": "Answer:\n" + first[min(n, len(first)) - 1]}
        return {"reasoning": 100, "content": "Answer:\n" + follow[min(n, len(follow)) - 1]}

    srv = H.Server(clock, chat)
    extra = H.flags(*switches, hard_deadline_seconds=10 ** 6, tail_max_tries=len(first) + 1)
    start, out, recs, sub = H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7)}, [["A", 0]], extra, clock)
    attempts = sum(1 for r in srv.reqs if r.get("kind") == "first")
    return sub["A"][0], attempts


def test_default_slots_keep_attempt_order(tmp_path, monkeypatch):
    slot, _ = run(tmp_path, monkeypatch, [X, Y, Y], [Z, W, W])
    assert slot["attempt_1"] == grid(X) and slot["attempt_2"] == grid(Y)


def test_vote_slots_put_the_agreed_grid_first(tmp_path, monkeypatch):
    slot, attempts = run(tmp_path, monkeypatch, [X, Y, Y], F, "--vote-slots", "--extra-on-disagree")
    assert attempts == 3  # attempts 1 and 2 disagree, so a third runs; then Y is given twice and the tail stops
    assert slot["attempt_1"] == grid(Y) and slot["attempt_2"] == grid(X)


def test_follow_ups_vote_below_first_answers(tmp_path, monkeypatch):
    # try 1s: X, Y (1.0 each); follow-ups: Y, Z (0.5 each) -> Y 1.5 > X 1.0
    slot, _ = run(tmp_path, monkeypatch, [X, Y], [Y, Z], "--vote-slots")
    assert slot["attempt_1"] == grid(Y) and slot["attempt_2"] == grid(X)


def test_extra_attempts_only_where_passes_disagree(tmp_path, monkeypatch):
    # attempts 1 and 2 agree on X; follow-ups also say X, so slot 2 stays empty
    _, default_attempts = run(tmp_path / "d", monkeypatch, [X, X, Y, Y], [X, X, X, X])
    _, ens_attempts = run(tmp_path / "e", monkeypatch, [X, X, Y, Y], [X, X, X, X], "--vote-slots", "--extra-on-disagree")
    assert default_attempts > 2  # the default keeps rerunning to find a distinct slot-2 answer
    assert ens_attempts == default_attempts  # nothing disagrees, so the ensemble falls back to the default rule


def test_extra_attempts_continue_while_no_grid_repeats(tmp_path, monkeypatch):
    slot, attempts = run(tmp_path, monkeypatch, [X, Y, Z, W, Z], F, "--vote-slots", "--extra-on-disagree")
    assert attempts == 5  # X, Y, Z, W all distinct -> keep going; the 5th repeats Z and the tail stops
    assert slot["attempt_1"] == grid(Z)


def test_repeated_follow_ups_do_not_outvote_a_first_answer(tmp_path, monkeypatch):
    # try 1s X, Y; both follow-ups W (0.5 + 0.5 = 1.0) tie X and Y (1.0) and lose on order
    slot, _ = run(tmp_path, monkeypatch, [X, Y], [W, W], "--vote-slots")
    assert slot["attempt_1"] == grid(X) and slot["attempt_2"] == grid(Y)


def test_disagreements_get_extra_attempts_before_slot_2_fills(tmp_path, monkeypatch):
    """Two outputs: A's attempts agree (slot 2 empty), B's disagree. The ensemble gives B its third attempt before A."""
    clock = H.Clock()
    first = {"A": [X, X, X, X, X], "B": [X, Y, Y, Y, Y]}

    def chat(t, kind, n, body):
        if kind == "first":
            return {"reasoning": 200, "content": "Answer:\n" + first[t][min(n, 5) - 1]}
        return {"reasoning": 100, "content": "Answer:\n" + (X if t == "A" else F[min(n, 5) - 1])}

    srv = H.Server(clock, chat)
    extra = H.flags("--vote-slots", "--extra-on-disagree", hard_deadline_seconds=10 ** 6, tail_max_tries=4)
    H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7), "B": H.task(8)}, [["A", 0], ["B", 0]], extra, clock)
    firsts = [r["task"] for r in srv.reqs if r.get("kind") == "first"]
    assert firsts[:4].count("A") == 2 and firsts[:4].count("B") == 2  # every output gets its second attempt first
    assert firsts[4] == "B"  # then the disagreeing output, not the one with an empty slot 2


def test_followup_only_after_two_attempts_agree(tmp_path, monkeypatch):
    clock = H.Clock()
    first = {"A": [X, X, X, X], "B": [X, Y, Z, W]}

    def chat(t, kind, n, body):
        if kind == "first":
            return {"reasoning": 200, "content": "Answer:\n" + first[t][min(n, 4) - 1]}
        return {"reasoning": 100, "content": "Answer:\n" + F[0]}

    srv = H.Server(clock, chat)
    extra = H.flags("--vote-slots", "--extra-on-disagree", "--followup-on-agree", hard_deadline_seconds=10 ** 6,
                    tail_max_tries=3)
    start, out, recs, sub = H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7), "B": H.task(8)},
                                         [["A", 0], ["B", 0]], extra, clock)
    follow_ups = [r["task"] for r in srv.reqs if r.get("kind") == "second_guess"]
    assert follow_ups == ["A"]  # A's attempts 1 and 2 agree -> one follow-up; B never agrees -> none
    assert sub["A"][0]["attempt_1"] == grid(X) and sub["A"][0]["attempt_2"] == grid(F[0])
    assert any(r.get("followup_skipped") == "wait_for_agreement" for r in recs)


def test_top_p_rides_on_every_request_kind(tmp_path, monkeypatch):
    clock = H.Clock()
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + (X if kind == "first" else Y)})
    extra = H.flags("--vote-slots", "--extra-on-disagree", hard_deadline_seconds=10 ** 6, tail_max_tries=3,
                    temperature=0.6, top_p=1.0)
    H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7)}, [["A", 0]], extra, clock)
    chats = [r for r in srv.reqs if r["path"] == "/v1/chat/completions"]
    assert chats and all(r["body"].get("top_p") == 1.0 and r["body"].get("temperature") == 0.6 for r in chats)


def test_no_top_p_unless_asked(tmp_path, monkeypatch):
    clock = H.Clock()
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + X})
    H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7)}, [["A", 0]], H.flags(hard_deadline_seconds=10 ** 6), clock)
    assert all("top_p" not in r["body"] for r in srv.reqs if r["path"] == "/v1/chat/completions")


def test_single_answer_per_run_design(tmp_path, monkeypatch):
    """Head-to-head arm C: no follow-ups at all; agreed outputs get fresh attempts only to fill slot 2."""
    clock = H.Clock()
    first = {"A": [X, X, Y, Y], "B": [X, Y, Y, Z]}
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + first[t][min(n, 4) - 1]})
    extra = H.flags("--vote-slots", "--extra-on-disagree", drop=("--second-guess", "--second-guess-max-tokens"),
                    hard_deadline_seconds=10 ** 6, tail_max_tries=3)
    start, out, recs, sub = H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7), "B": H.task(8)},
                                         [["A", 0], ["B", 0]], extra, clock)
    assert not [r for r in srv.reqs if r.get("kind") == "second_guess"]
    assert sub["B"][0]["attempt_1"] == grid(Y) and sub["B"][0]["attempt_2"] == grid(X)  # X, Y, Y: Y voted first
    assert sub["A"][0]["attempt_1"] == grid(X) and sub["A"][0]["attempt_2"] == grid(Y)  # agreed X; a later attempt fills slot 2


def test_admission_gate_averages_dp_engines_and_holds_above_floor():
    G = H.M.AdmissionGate
    page = ('vllm:kv_cache_usage_perc{engine="0"} 0.80\nvllm:kv_cache_usage_perc{engine="1"} 0.90\n'
            'vllm:num_requests_waiting{engine="0"} 0.0\nvllm:num_requests_waiting{engine="1"} 1.0\n'
            'vllm:num_preemptions_total{engine="0"} 3.0\nvllm:num_preemptions_total{engine="1"} 4.0\n')
    kv, waiting, pre = G.parse(page)
    assert abs(kv - 0.85) < 1e-9 and waiting == 1.0 and pre == 7.0  # mean KV over engines, not 1.7
    g = object.__new__(G)  # no watcher thread
    g.kv_high, g.floor, g.cooldown, g.poll = 0.85, 32, 90.0, 2.0
    g.ok, g.kv, g.waiting, g.last_preempt, g.last_admit = True, 0.80, 0.0, 0.0, 0.0
    g.active = 10
    assert g.may_admit(1000.0)  # below the floor: always
    g.active = 40
    assert g.may_admit(1000.0)  # above the floor, KV 0.80 < 0.85, nothing waiting, no recent preemption
    g.kv = 0.86
    assert not g.may_admit(1000.0)  # KV at the high-water mark
    g.kv, g.waiting = 0.80, 1.0
    assert not g.may_admit(1000.0)  # a request is already waiting
    g.waiting, g.last_preempt = 0.0, 950.0
    assert not g.may_admit(1000.0)  # preemption 50 s ago (< 90 s cooldown)
    g.ok = False
    assert g.may_admit(1000.0)  # metrics unreadable: fail open


def test_admission_gate_releases_slots(tmp_path, monkeypatch):
    """Gate on with an unreadable /metrics (fail-open): every request still completes and every slot is released."""
    clock = H.Clock()
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + X})
    extra = H.flags("--vote-slots", "--extra-on-disagree", hard_deadline_seconds=10 ** 6, tail_max_tries=2,
                    admission_kv_high=0.85, admission_floor=4)
    start, out, recs, sub = H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7)}, [["A", 0]], extra, clock)
    assert sub["A"][0]["attempt_1"] == grid(X)


def test_full_passes_three_then_conditional(tmp_path, monkeypatch):
    """--full-passes 3: an output whose first two attempts agree still gets a third; a fourth only on disagreement."""
    clock = H.Clock()
    first = {"A": [X, X, X, X, X], "B": [X, Y, Z, W, W]}
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + first[t][min(n, 5) - 1]})
    extra = H.flags("--vote-slots", "--extra-on-disagree", "--full-passes", "3",
                    drop=("--second-guess", "--second-guess-max-tokens"), hard_deadline_seconds=10 ** 6, tail_max_tries=6)
    H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7), "B": H.task(8)}, [["A", 0], ["B", 0]], extra, clock)
    firsts = [r["task"] for r in srv.reqs if r.get("kind") == "first"]
    assert firsts[:6].count("A") == 3 and firsts[:6].count("B") == 3  # three full passes on both
    assert firsts[6] == "B"  # the 4th goes to the output whose attempts disagree (X, Y, Z)


def test_agree_then_passes(tmp_path, monkeypatch):
    """--agree-then-passes (Jack 31-Oct): after the second attempt for every output, the third goes to the output whose
    first two answers agree (A); then fresh full passes round-robin over both (fewest attempts first)."""
    clock = H.Clock()
    first = {"A": [X, X, Y, X, X, X, X], "B": [X, Y, Z, W, W, W, W]}
    srv = H.Server(clock, lambda t, kind, n, body: {"reasoning": 200, "content": "Answer:\n" + first[t][min(n, 7) - 1]})
    extra = H.flags("--vote-slots", "--agree-then-passes", drop=("--second-guess", "--second-guess-max-tokens"),
                    hard_deadline_seconds=10 ** 6, tail_max_tries=5)
    start, out, recs, sub = H.run_client(tmp_path, monkeypatch, srv, {"A": H.task(7), "B": H.task(8)}, [["A", 0], ["B", 0]],
                                         extra, clock)
    firsts = [r["task"] for r in srv.reqs if r.get("kind") == "first"]
    assert firsts[:4].count("A") == 2 and firsts[:4].count("B") == 2  # every output's second attempt first
    assert firsts[4] == "A"  # then a third attempt where the first two agree
    assert firsts[5] == "B"  # then full passes: B (2 attempts) before A (3)
    assert firsts[6:8] == ["A", "B"]  # round robin
    assert sub["A"][0]["attempt_1"] == grid(X) and sub["A"][0]["attempt_2"] == grid(Y)  # vote: X x5, Y x1
