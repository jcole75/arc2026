"""The dispatcher's rules, one at a time."""
import datetime as dt

import dispatch
import jobs as J

T0 = dt.datetime(2026, 10, 20, 15, 0, tzinfo=dt.timezone.utc)
VM_CODE = ("#!/bin/bash\n", "# agent\n")
UP = {"id": "u20261020150000abcdef01", "state": "ready",
      "files": {"run.py": {"parts": 1, "bytes": 3, "sha256": "a" * 64}}}


def at(m):
    return T0 + dt.timedelta(minutes=m)


def submit(store, user="jack", key="exp1", hours=2.0, m=0, cfg=None, **extra):
    store.write_json(f"uploads/{user}/{UP['id']}/upload.json", UP | {"user": user})
    job = J.normalize(user, {"client_key": key, "upload_id": UP["id"], "entry": "run.py", "hours": hours, **extra},
                      UP, {}, cfg or store.read_json("config/config.json"))
    t = at(m)
    store.write_json(f"jobs/{user}/{job['id']}/job.json", job)
    store.write_json(f"jobs/{user}/{job['id']}/state.json", J.new_state(job, t))
    store.write_json(f"queue/{t.strftime('%Y%m%dT%H%M%S')}{len(store.list('queue/')):06d}_{user}_{job['id']}",
                     {"id": job["id"]})
    return job


def check(store, gce, m, budget_s=420):
    t = dispatch.Tick(store, gce, now=at(m), budget_s=budget_s, vm_code=VM_CODE)
    return t.run()


def shard(store, job):
    return store.read_json(f"jobs/{job['user']}/{job['id']}/state.json")["shards"][0]


def status(store, job):
    return store.read_json(f"jobs/{job['user']}/{job['id']}/state.json")["status"]


def test_stocked_out_zones_are_skipped_and_the_cursor_moves_on(store, gce):
    zones = store.read_json("config/config.json")["machines"]["l4x4"]["zones"]
    for z in zones[:6]:
        gce.plan[z] = "refused"
    a, b = submit(store, key="a"), submit(store, key="b")
    check(store, gce, 0)
    # 4 zones per job per check; a zone that said no is not asked again in the same check
    assert [z for z, _ in gce.inserts] == zones[:4] + zones[4:7]
    assert shard(store, a)["status"] == "pending" and shard(store, a)["next_zone"] == zones[4]
    assert shard(store, b)["status"] == "launching" and shard(store, b)["attempts"][0]["zone"] == zones[6]
    assert "no free Spot box" in shard(store, a)["waiting"]
    gce.inserts.clear()
    check(store, gce, 2)
    assert gce.inserts[0][0] == zones[4]             # resumes where it stopped, not at the first zone


def test_fallback_zones_only_after_every_primary_zone_refused(store, gce):
    prof = store.read_json("config/config.json")["machines"]["l4x4"]
    for z in prof["zones"]:
        gce.plan[z] = "refused"
    job = submit(store)
    for m in range(0, 12, 2):
        check(store, gce, m)
    asked = [z for z, _ in gce.inserts]
    first_fallback = next(i for i, z in enumerate(asked) if z in prof["fallback_zones"])
    assert set(asked[:first_fallback]) == set(prof["zones"])
    sh = shard(store, job)
    assert sh["status"] in ("launching", "running") and sh["attempts"][0]["zone"] in prof["fallback_zones"]


def test_unknown_create_waits_then_never_came_up_then_late_box_is_deleted(store, gce):
    job = submit(store)
    gce.plan["us-east4-a"] = "unknown"
    gce.hidden.add("us-east4-a")
    check(store, gce, 0)
    assert len(gce.inserts) == 1                      # never retried in a second zone in the same check
    check(store, gce, 4)
    assert shard(store, job)["status"] == "launching" and len(gce.inserts) == 1
    check(store, gce, 10)                             # past the grace: never came up, next attempt elsewhere
    sh = shard(store, job)
    assert sh["attempts"][0]["outcome"] == "never came up" and sh["never_up"] == 1 and sh["preemptions"] == 0
    assert len(sh["attempts"]) == 2
    # the first create shows up late: it is not the open attempt, so it goes
    gce.vms.append({"name": f"arc2-{job['id'][:10]}-a1", "zone": "us-east4-a", "status": "RUNNING",
                    "labels": {"purpose": "arc2-job", "arc2-job": job["id"], "arc2-attempt": "1"}})
    rep = check(store, gce, 12)
    assert any(d["why"].startswith("stray") for d in rep["deleted"])
    assert [v["labels"]["arc2-attempt"] for v in gce.vms] == ["2"]


def test_twins_and_unknown_boxes_are_deleted(store, gce):
    job = submit(store)
    check(store, gce, 0)
    gce.vms.append({"name": f"arc2-{job['id'][:10]}-a1", "zone": "us-west1-b", "status": "RUNNING",
                    "labels": {"purpose": "arc2-job", "arc2-job": job["id"], "arc2-attempt": "1"}})
    gce.vms.append({"name": "arc2-ffffffffff-a1", "zone": "us-west1-b", "status": "RUNNING",
                    "labels": {"purpose": "arc2-job", "arc2-job": "ffffffffffffffff", "arc2-attempt": "1"}})
    rep = check(store, gce, 2)
    assert sorted(d["why"] for d in rep["deleted"]) == ["stray: not an open attempt", "twin"]
    assert [v["zone"] for v in gce.vms] == ["us-east4-a"]


def test_caps_machine_user_daily(store, gce):
    cfg = store.read_json("config/config.json")
    cfg["machines"]["l4x4"]["max_vms"] = 3
    store.write_json("config/config.json", cfg)
    jobs_ = [submit(store, key=f"j{i}") for i in range(3)] + [submit(store, user="son", key=f"s{i}") for i in range(2)]
    check(store, gce, 0)
    st = [shard(store, j)["status"] for j in jobs_]
    assert st == ["launching", "launching", "pending", "launching", "pending"]   # jack's own cap is 2, all-box cap 3
    assert shard(store, jobs_[2])["waiting"] == "your 2 boxes are busy"
    assert shard(store, jobs_[4])["waiting"] == "all 3 boxes are busy"
    users = store.read_json("config/users.json")
    users["eve"]["daily_cap_usd"] = 1.0
    store.write_json("config/users.json", users)
    store.write_json(f"ledger/{J.ny_day(at(0))}.json", {"users": {"eve": 1.5}})
    cfg["machines"]["l4x4"]["max_vms"] = 10
    store.write_json("config/config.json", cfg)
    e = submit(store, user="eve", key="e1")
    check(store, gce, 2)
    assert shard(store, e)["waiting"].startswith("daily cap reached")


def test_no_box_account_or_paused_means_no_launch(store, gce):
    users = store.read_json("config/users.json")
    users["jack"].pop("sa")
    users["son"]["paused"] = True
    store.write_json("config/users.json", users)
    a, b = submit(store), submit(store, user="son", key="s")
    check(store, gce, 0)
    assert gce.inserts == []
    assert shard(store, a)["waiting"] == "no box account for this user yet" and shard(store, b)["waiting"] == "paused"


def test_done_failed_setup_retries_and_cancel(store, gce):
    ok, bad, gone = submit(store, key="ok"), submit(store, key="bad"), submit(store, user="son", key="gone")
    check(store, gce, 0)
    store.write_json(f"{J.attempt_root('jack', ok['id'], 1)}/DONE.json", {"ok": True, "why": "exited", "exit_code": 3})
    for i in range(3):     # a setup failure is retried twice, then the job fails
        n = len(shard(store, bad)["attempts"])
        store.write_json(f"{J.attempt_root('jack', bad['id'], n)}/DONE.json", {"ok": False, "why": "image_pull_failed"})
        check(store, gce, 2 + 2 * i)
    store.write_json(f"jobs/son/{gone['id']}/cancel.json", {"at": "x"})
    check(store, gce, 10)
    assert status(store, ok) == "done" and shard(store, ok)["attempts"][0]["outcome"] == "exited (exit 3)"
    assert status(store, bad) == "failed" and shard(store, bad)["failures"] == 3
    assert status(store, gone) == "cancelled" and shard(store, gone)["attempts"][0]["outcome"] == "cancelled"
    assert gce.vms == [] and store.list("queue/") == []


def test_box_past_its_time_limit_without_done_is_not_relaunched(store, gce):
    job = submit(store, hours=1)
    check(store, gce, 0)
    check(store, gce, 2)
    gce.vanish(f"arc2-{job['id'][:10]}-a1")           # maxRunDuration deleted it
    check(store, gce, 2 + 95)
    assert status(store, job) == "failed" and len(shard(store, job)["attempts"]) == 1


def test_time_budget_stops_launches(store, gce):
    for i in range(3):
        submit(store, key=f"k{i}", user=["jack", "son", "eve"][i])
    check(store, gce, 0, budget_s=-1)
    assert gce.inserts == []


def test_cost_and_ledger(store, gce):
    job = submit(store)
    check(store, gce, 0)
    check(store, gce, 2)
    check(store, gce, 62)
    st = store.read_json(f"jobs/jack/{job['id']}/state.json")
    assert abs(st["cost_usd"] - 2.13) < 1e-6           # one hour seen up in us-east4
    assert abs(store.read_json(f"ledger/{J.ny_day(at(62))}.json")["users"]["jack"] - 2.13) < 1e-6


def test_rtx6000_profile_boots_hyperdisk_and_gvnic_l4_unchanged(store, gce):
    g4 = submit(store, key="g4", machine="rtx6000x1")
    l4 = submit(store, user="son", key="l4")
    check(store, gce, 0)
    bodies = {b["labels"]["arc2-job"]: (z, b) for z, b in gce.inserts}
    z, b = bodies[g4["id"]]
    assert b["machineType"] == f"zones/{z}/machineTypes/g4-standard-48" and z == "us-central1-b"
    assert b["disks"][0]["initializeParams"]["diskType"].endswith("/hyperdisk-balanced")
    assert b["networkInterfaces"][0]["nicType"] == "GVNIC"
    z, b = bodies[l4["id"]]
    assert b["machineType"].endswith("/g2-standard-48")
    assert b["disks"][0]["initializeParams"]["diskType"].endswith("/pd-balanced")
    assert "nicType" not in b["networkInterfaces"][0]


def test_box_caps_and_stocked_out_zones_are_per_machine(store, gce):
    cfg = store.read_json("config/config.json")
    cfg["machines"]["l4x4"]["max_vms"] = 1
    store.write_json("config/config.json", cfg)
    users = store.read_json("config/users.json")
    users["jack"]["max_vms"] = 4
    store.write_json("config/users.json", users)
    busy = submit(store, key="l4busy")
    check(store, gce, 0)                                  # the one L4 box allowed
    for z in ("us-east4-a", "us-east4-c", "us-central1-a", "us-central1-b"):
        gce.plan[("g2-standard-48", z)] = "refused"       # out of L4s, not of G4s
    l4 = submit(store, key="l4", m=1)
    g4 = submit(store, key="g4", machine="rtx6000x1", m=1)
    check(store, gce, 2)
    assert shard(store, busy)["status"] in ("launching", "running")
    assert shard(store, l4)["waiting"] == "all 1 boxes are busy"   # the L4 cap doesn't count the G4 box
    assert shard(store, g4)["status"] == "launching"
    assert [z for z, b in gce.inserts if b["labels"]["arc2-job"] == g4["id"]] == ["us-central1-b"]


def test_l4_stockout_does_not_skip_the_zone_for_g4(store, gce):
    for z in ("us-east4-a", "us-east4-c", "us-central1-a", "us-central1-b"):
        gce.plan[("g2-standard-48", z)] = "refused"
    l4 = submit(store, key="l4")
    g4 = submit(store, key="g4", machine="rtx6000x1")
    check(store, gce, 0)
    assert shard(store, l4)["status"] == "pending"
    assert [z for z, b in gce.inserts if b["labels"]["arc2-job"] == g4["id"]] == ["us-central1-b"]


def test_unknown_machine_is_refused(store):
    import pytest
    with pytest.raises(J.BadRequest):
        submit(store, key="x", machine="h100x8")


# -------------------------------------------------------------- on-demand boxes and US-first placement
def test_on_demand_box_is_a_standard_vm_and_spot_is_unchanged(store, gce):
    od = submit(store, key="od", on_demand=True)
    spot = submit(store, user="son", key="spot")
    check(store, gce, 0)
    bodies = {b["labels"]["arc2-job"]: b["scheduling"] for _, b in gce.inserts}
    assert bodies[od["id"]]["provisioningModel"] == "STANDARD"
    assert bodies[od["id"]]["automaticRestart"] is False and bodies[od["id"]]["instanceTerminationAction"] == "DELETE"
    assert bodies[od["id"]]["maxRunDuration"] == {"seconds": str(int(3.5 * 3600))}   # hours + 1.5, like Spot
    assert bodies[spot["id"]]["provisioningModel"] == "SPOT"
    assert od["on_demand"] is True and spot["on_demand"] is False and od["est_usd"] == 9.0   # 2.25 h at $4.00


def test_one_on_demand_box_at_a_time_for_everyone_the_rest_queue(store, gce):
    first = submit(store, key="od1", on_demand=True)
    second = submit(store, user="son", key="od2", on_demand=True)
    spot = submit(store, user="son", key="spot")
    check(store, gce, 0)
    assert shard(store, first)["status"] == "launching"
    assert shard(store, second)["status"] == "pending" and status(store, second) == "queued"
    assert shard(store, second)["waiting"].startswith("on-demand boxes: 1 at a time for the whole team")
    assert shard(store, spot)["status"] == "launching"               # Spot jobs don't wait for it
    check(store, gce, 2)                                             # still running: still one
    assert shard(store, second)["status"] == "pending" and len(gce.inserts) == 2
    store.write_json(f"{J.attempt_root('jack', first['id'], 1)}/DONE.json", {"ok": True, "why": "exited", "exit_code": 0})
    check(store, gce, 4)                                             # the first one ends: the next starts
    assert status(store, first) == "done" and shard(store, second)["status"] == "launching"


def test_on_demand_cap_comes_from_config(store, gce):
    cfg = store.read_json("config/config.json")
    cfg["max_on_demand_vms"] = 0
    store.write_json("config/config.json", cfg)
    off = submit(store, key="od0", on_demand=True)
    check(store, gce, 0)
    assert gce.inserts == [] and shard(store, off)["waiting"] == "on-demand boxes are turned off for now"
    cfg["max_on_demand_vms"] = 2
    store.write_json("config/config.json", cfg)
    two = submit(store, user="son", key="od1", on_demand=True, m=1)
    check(store, gce, 2)
    assert shard(store, off)["status"] == "launching" and shard(store, two)["status"] == "launching"


def test_on_demand_is_billed_at_the_on_demand_price(store, gce):
    job = submit(store, on_demand=True)
    check(store, gce, 0)
    check(store, gce, 2)
    check(store, gce, 62)
    st = store.read_json(f"jobs/jack/{job['id']}/state.json")
    assert abs(st["cost_usd"] - 4.00) < 1e-6                          # one hour seen up, not Spot's $2.13
    assert abs(store.read_json(f"ledger/{J.ny_day(at(62))}.json")["users"]["jack"] - 4.00) < 1e-6


def test_on_demand_box_that_stops_is_relaunched_and_not_called_spot(store, gce):
    job = submit(store, on_demand=True)
    check(store, gce, 0)
    check(store, gce, 2)
    gce.vanish(f"arc2-{job['id'][:10]}-a1")                         # host maintenance terminated it
    check(store, gce, 30)
    sh = shard(store, job)
    assert sh["attempts"][0]["outcome"].startswith("on-demand box stopped without DONE")
    assert sh["status"] == "launching" and len(sh["attempts"]) == 2
    assert gce.inserts[-1][1]["scheduling"]["provisioningModel"] == "STANDARD"


def test_spot_and_on_demand_stockouts_are_separate(store, gce):
    zones = store.read_json("config/config.json")["machines"]["l4x4"]["zones"]
    for z in zones[:4]:
        gce.plan[("g2-standard-48", z, "SPOT")] = "refused"
    spot = submit(store, key="spot")
    od = submit(store, user="son", key="od", on_demand=True)
    check(store, gce, 0)
    assert shard(store, spot)["status"] == "pending" and "no free Spot box" in shard(store, spot)["waiting"]
    assert shard(store, od)["attempts"][0]["zone"] == zones[0]       # Spot's "no" there didn't skip it
    for z in zones:
        gce.plan[("g2-standard-48", z, "STANDARD")] = "refused"
    store.write_json(f"{J.attempt_root('son', od['id'], 1)}/DONE.json", {"ok": True, "why": "exited", "exit_code": 0})
    od2 = submit(store, user="eve", key="od2", on_demand=True, m=1)
    check(store, gce, 2)
    assert shard(store, od2)["waiting"] == "no free on-demand box yet (retried every 2 minutes)"


def _land_in_last_us_zone_then_preempt(store, gce, prefer_us):
    zones = store.read_json("config/config.json")["machines"]["l4x4"]["zones"]
    us = [z for z in zones if z.startswith("us-")]
    for z in us[:-1]:
        gce.plan[z] = "refused"
    job = submit(store, prefer_us=prefer_us)
    m = 0
    while shard(store, job)["status"] == "pending":
        check(store, gce, m)
        m += 2
    assert shard(store, job)["attempts"][0]["zone"] == us[-1]
    gce.plan.clear()
    check(store, gce, m)
    gce.vanish(f"arc2-{job['id'][:10]}-a1")
    check(store, gce, m + 30)
    return shard(store, job)["attempts"][1]["zone"]


def test_without_prefer_us_a_relaunch_can_try_canada_first(store, gce):
    assert _land_in_last_us_zone_then_preempt(store, gce, prefer_us=False) == "northamerica-northeast1-b"


def test_prefer_us_relaunch_goes_back_to_the_us(store, gce):
    assert _land_in_last_us_zone_then_preempt(store, gce, prefer_us=True) == "us-east4-a"


def test_prefer_us_tries_every_us_zone_then_canada_then_europe(store, gce):
    prof = store.read_json("config/config.json")["machines"]["l4x4"]
    us = [z for z in prof["zones"] if z.startswith("us-")]
    canada = [z for z in prof["zones"] if not z.startswith("us-")]
    for z in prof["zones"]:
        gce.plan[z] = "refused"
    job = submit(store, prefer_us=True)
    for m in range(0, 14, 2):
        check(store, gce, m)
    asked = [z for z, _ in gce.inserts]
    assert asked[:len(us)] == us and asked[len(us):len(us) + len(canada)] == canada
    assert shard(store, job)["attempts"][0]["zone"] == prof["fallback_zones"][0]    # no US capacity: falls back


def test_prefer_us_puts_a_us_fallback_zone_before_canada(store, gce):
    cfg = store.read_json("config/config.json")
    prof = cfg["machines"]["l4x4"]
    prof["zones"] = ["northamerica-northeast1-b", "us-east4-a"]
    prof["fallback_zones"] = ["europe-west4-a", "us-west1-b"]
    store.write_json("config/config.json", cfg)
    gce.plan["us-east4-a"] = "refused"
    job = submit(store, prefer_us=True)
    check(store, gce, 0)
    assert [z for z, _ in gce.inserts] == ["us-east4-a", "us-west1-b"]
    assert shard(store, job)["attempts"][0]["zone"] == "us-west1-b"


def test_flags_must_be_true_or_false(store):
    import pytest
    for name in ("on_demand", "prefer_us"):
        with pytest.raises(J.BadRequest, match=name):
            submit(store, key="x", **{name: "yes"})


def test_an_older_live_config_gets_the_new_settings(store, gce):
    cfg = store.read_json("config/config.json")
    cfg.pop("max_on_demand_vms")
    for prof in cfg["machines"].values():
        prof.pop("on_demand_price_per_vm_hour")
    cfg["machines"]["l4x4"]["max_vms"] = 5
    del cfg["machines"]["rtx6000x4"]
    store.write_json("config/config.json", cfg)
    full = J.with_defaults(cfg)
    assert full["max_on_demand_vms"] == 1 and full["machines"]["l4x4"]["max_vms"] == 5     # live values win
    assert full["machines"]["l4x4"]["on_demand_price_per_vm_hour"] == {"default": 4.00}
    assert sorted(full["machines"]) == ["l4x4", "rtx6000x1"]                                 # no profiles added
    a = submit(store, key="a", on_demand=True, cfg=full)
    b = submit(store, user="son", key="b", on_demand=True, cfg=full)
    check(store, gce, 0)
    assert shard(store, a)["status"] == "launching" and shard(store, b)["status"] == "pending"
    check(store, gce, 2)
    check(store, gce, 62)
    assert abs(store.read_json(f"jobs/jack/{a['id']}/state.json")["cost_usd"] - 4.00) < 1e-6


# -------------------------------------------------------------- creates whose outcome comes after the check gave up
def test_a_late_refusal_counts_as_the_zone_saying_no_and_costs_nothing(store, gce):
    zones = store.read_json("config/config.json")["machines"]["l4x4"]["zones"]
    gce.plan[zones[0]] = "slow-refused"
    job = submit(store, on_demand=True)
    check(store, gce, 0)
    sh = shard(store, job)
    assert sh["status"] == "launching" and sh["attempts"][0]["create"] == "unknown" and sh["attempts"][0]["create_op"]
    check(store, gce, 2)                         # still PROVISIONING: waiting, not running, not billed
    sh = shard(store, job)
    assert sh["status"] == "launching" and sh["attempts"][0]["seen_at"] is None
    gce.finish()                                 # Compute: ZONE_RESOURCE_POOL_EXHAUSTED, minutes after the create
    check(store, gce, 4)
    sh = shard(store, job)
    assert sh["attempts"][0]["outcome"].startswith("create refused: ZONE_RESOURCE_POOL_EXHAUSTED")
    assert sh["never_up"] == 0 and sh["preemptions"] == 0 and sh["launch_errors"][-1]["zone"] == zones[0]
    assert sh["attempts"][1]["zone"] == zones[1] and sh["status"] == "launching"   # the next zone, in the same check
    assert store.read_json(f"jobs/jack/{job['id']}/state.json")["cost_usd"] == 0.0


def test_late_refusals_everywhere_in_the_us_reach_canada_then_europe(store, gce):
    # Jack's fnxacc-036 (23-Oct): every on-demand 4x L4 create in the US failed 2-7 minutes after it was sent
    prof = store.read_json("config/config.json")["machines"]["l4x4"]
    for z in prof["zones"]:
        gce.plan[(prof["machine_type"], z, "STANDARD")] = "slow-refused"
    job = submit(store, on_demand=True, prefer_us=True)
    m = 0
    while not any(z in prof["fallback_zones"] for z, _ in gce.inserts) and m < 200:
        check(store, gce, m)
        gce.finish()
        m += 2
    asked = [z for z, _ in gce.inserts]
    us = [z for z in prof["zones"] if z.startswith("us-")]
    assert asked[:len(us)] == us and asked[len(us):len(prof["zones"])] == prof["zones"][len(us):]
    assert asked[len(prof["zones"])] == prof["fallback_zones"][0] and m <= 2 * (len(prof["zones"]) + 1)
    check(store, gce, m)
    sh = shard(store, job)
    assert sh["status"] == "running" and sh["attempts"][-1]["zone"] == prof["fallback_zones"][0]
    assert sh["never_up"] == 0 and sh["preemptions"] == 0
    assert store.read_json(f"jobs/jack/{job['id']}/state.json")["cost_usd"] == 0.0     # nothing ran until now


def test_a_slow_create_that_works_is_adopted_and_billed_from_running(store, gce):
    zones = store.read_json("config/config.json")["machines"]["l4x4"]["zones"]
    gce.plan[zones[0]] = "slow-ok"
    job = submit(store)
    check(store, gce, 0)
    check(store, gce, 2)
    assert shard(store, job)["status"] == "launching"
    gce.finish()
    check(store, gce, 4)
    sh = shard(store, job)
    assert sh["status"] == "running" and sh["attempts"][0]["seen_at"] == J.iso(at(4)) and len(sh["attempts"]) == 1
    check(store, gce, 64)
    assert abs(store.read_json(f"jobs/jack/{job['id']}/state.json")["cost_usd"] - 2.13) < 1e-6   # 1 h in us-east4
