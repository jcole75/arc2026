"""gce.Gce against canned Compute Engine responses: a create that is still running when insert() gives up, and its
operation read later."""
import gce

STOCKOUT = {"errors": [{"code": "ZONE_RESOURCE_POOL_EXHAUSTED", "message": "The zone does not have enough resources"}]}


class _R:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class _Session:
    def __init__(self, gets):
        self.gets, self.posts = list(gets), []

    def post(self, url, json=None, timeout=None):
        self.posts.append(url)
        return _R(200, {"name": "op-1", "status": "RUNNING"})

    def get(self, url, params=None, timeout=None):
        return self.gets.pop(0) if self.gets else _R(200, {"name": "op-1", "status": "RUNNING"})


def test_insert_gives_up_with_the_operation_and_operation_reads_the_late_no():
    g = gce.Gce(session=_Session([]), poll_s=0, wait_s=0.01)
    assert g.insert("us-east4-a", {"name": "box"}) == ("unknown", "create still running after 0.01 s", "op-1")
    g.s = _Session([_R(200, {"name": "op-1", "status": "RUNNING"})])
    assert g.operation("us-east4-a", "op-1") == ("running", None)
    g.s = _Session([_R(200, {"name": "op-1", "status": "DONE", "error": STOCKOUT})])
    res, why = g.operation("us-east4-a", "op-1")
    assert res == "refused" and why.startswith("ZONE_RESOURCE_POOL_EXHAUSTED")
    g.s = _Session([_R(200, {"name": "op-1", "status": "DONE"})])
    assert g.operation("us-east4-a", "op-1") == ("ok", None)
    g.s = _Session([_R(404, {})])
    assert g.operation("us-east4-a", "op-1") == ("running", None)     # unreadable: the old grace rules decide


def test_insert_sees_a_quick_no_and_a_quick_yes():
    g = gce.Gce(session=_Session([_R(200, {"name": "op-1", "status": "DONE", "error": STOCKOUT})]), poll_s=0, wait_s=5)
    res, why, op = g.insert("us-east4-a", {"name": "box"})
    assert res == "refused" and "ZONE_RESOURCE_POOL_EXHAUSTED" in why and op == "op-1"
    g.s = _Session([_R(200, {"name": "op-1", "status": "DONE"})])
    assert g.insert("us-east4-a", {"name": "box"}) == ("ok", None, "op-1")
