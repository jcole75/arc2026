"""The 2-minute check: settle every unfinished job's box, bill it, clean up stray boxes, then launch waiting jobs.

One check runs at a time (the dispatch service has max-instances 1, concurrency 1). Rules learned on arc3-jobs:
  - a create whose outcome was not seen is recorded in that zone and never retried in a second zone in the same
    check (that made twin boxes); the next checks read its operation (a late "no" counts as the zone refusing, unbilled:
    on-demand GPU stockouts take 2-7 minutes), adopt the box, or after GRACE_UP_S call it "never came up"
  - a box is billed from the first check that sees it past PROVISIONING/STAGING
  - boxes are found by their labels (job id + attempt), not by name; extra boxes for one attempt are deleted
  - a box that stops without DONE.json was preempted (Spot), not a failure; the job relaunches with its outputs
  - each job keeps its own zone cursor so stocked-out zones do not block the rest; the zone that just lost a box
    goes last; Europe/Asia only after every US and Canada zone said no
  - prefer_us: every US zone comes first on each launch and relaunch, Canada and Europe/Asia only after all of them
    said no
  - on_demand: a standard VM instead of Spot, at most config max_on_demand_vms (1) at once for everyone; the rest
    wait in the queue
  - a time budget per check, so slow creates cannot starve the rest
"""
from __future__ import annotations

import time
from pathlib import Path

import jobs as J

LIVE = ("PROVISIONING", "STAGING", "RUNNING", "REPAIRING", "STOPPING", "SUSPENDING")
STOPPED = ("TERMINATED", "STOPPED", "SUSPENDED")
GRACE_UP_S = 8 * 60
MAX_ATTEMPTS = 30
MAX_SETUP_FAILURES = 3
LABEL = "purpose=arc2-job"


def vm_files():
    here = Path(__file__).resolve().parent
    d = here / "_vm" if (here / "_vm").is_dir() else here.parent / "vm"
    return (d / "box-startup.sh").read_text(), (d / "box_agent.py").read_text()


def vm_name(jid, n):
    return f"arc2-{jid[:10]}-a{n}"


def instance_body(name, zone, prof, labels, metadata, sa, hours, on_demand=False):
    return {
        "name": name,
        "machineType": f"zones/{zone}/machineTypes/{prof['machine_type']}",
        "labels": labels,
        "metadata": {"items": [{"key": k, "value": v} for k, v in metadata.items()]},
        "disks": [{"boot": True, "autoDelete": True,
                   "initializeParams": {"sourceImage": prof["image"], "diskSizeGb": str(prof["boot_disk_gb"]),
                                        "diskType": f"zones/{zone}/diskTypes/{prof.get('disk_type', 'pd-balanced')}"}}],
        # G4 (RTX PRO 6000) takes only Hyperdisk boot disks and a gVNIC; the L4 profile keeps the defaults
        "networkInterfaces": [{"network": "global/networks/default",
                               "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}],
                               **({"nicType": prof["nic_type"]} if prof.get("nic_type") else {})}],
        # storage only: even if the account had more roles, this box can reach nothing but the bucket
        "serviceAccounts": [{"email": sa, "scopes": ["https://www.googleapis.com/auth/devstorage.read_write"]}],
        # On-demand (STANDARD) keeps automaticRestart off too: a box stopped by host maintenance is relaunched as a
        # new attempt with its outputs put back, never rebooted into the same one.
        "scheduling": {"provisioningModel": "STANDARD" if on_demand else "SPOT", "instanceTerminationAction": "DELETE",
                       "onHostMaintenance": "TERMINATE", "automaticRestart": False,
                       "maxRunDuration": {"seconds": str(int((hours + 1.5) * 3600))}},
    }


class Tick:
    def __init__(self, store, gce, now=None, budget_s=420, vm_code=None):
        self.s, self.g = store, gce
        self.t = now or J.now()
        self.deadline = time.monotonic() + budget_s
        self.vm_code = vm_code
        self.report = {"at": J.iso(self.t), "launched": [], "ended": [], "deleted": [], "refused": [], "errors": []}
        # (machine type, zone, on-demand) that said no this check: Spot and on-demand have their own capacity and quota
        self.refused_zones: set[tuple[str, str, bool]] = set()

    # -------------------------------------------------------------- helpers
    def delete_vm(self, v, why):
        try:
            self.g.delete(v["zone"], v["name"])
            self.report["deleted"].append({"name": v["name"], "zone": v["zone"], "why": why})
        except Exception as exc:  # noqa: BLE001
            self.report["errors"].append(f"delete {v['name']}: {exc!r}"[:300])
        v["status"] = "DELETED"

    def end(self, job, a, outcome):
        a["ended_at"] = J.iso(self.t)
        a["outcome"] = outcome
        self.report["ended"].append({"job": job["id"], "user": job["user"], "attempt": a["n"], "outcome": outcome})

    # -------------------------------------------------------------- the check
    def run(self):
        s = self.s
        self.cfg = J.with_defaults(s.read_json("config/config.json"))
        self.users = s.read_json("config/users.json") or {}
        self.vms = self.g.instances(LABEL)
        self.ledger_name = f"ledger/{J.ny_day(self.t)}.json"
        self.ledger = s.read_json(self.ledger_name) or {"users": {}}
        entries = []
        for q in sorted(s.list("queue/")):
            try:
                _, user, jid = q.rsplit("/", 1)[1].rsplit("_", 2)
            except ValueError:
                s.delete(q)
                continue
            root = J.job_root(user, jid)
            job, state = s.read_json(f"{root}/job.json"), s.read_json(f"{root}/state.json")
            if not job or not state:
                s.delete(q)
                continue
            entries.append({"q": q, "job": job, "state": state, "root": root})
        for e in entries:
            try:
                self.settle(e)
            except Exception as exc:  # noqa: BLE001
                self.report["errors"].append(f"settle {e['job']['id']}: {exc!r}"[:300])
        self.bill(entries)
        self.clean_strays(entries)
        self.launch(entries)
        self.bill(entries)
        for e in entries:
            st = e["state"]
            st["status"] = J.job_status(st)
            st["updated_at"] = J.iso(self.t)
            if st["status"] in J.FINAL and not st.get("finished_at"):
                st["finished_at"] = J.iso(self.t)
            s.write_json(f"{e['root']}/state.json", st)
            if st["status"] in J.FINAL:
                s.delete(e["q"])
        s.write_json(self.ledger_name, self.ledger)
        s.write_json("status/last-check.json", self.report)
        return self.report

    def settle(self, e):
        job, st = e["job"], e["state"]
        sh = st["shards"][0]
        if sh["status"] in J.FINAL:
            return
        a = sh["attempts"][-1] if sh["attempts"] and not sh["attempts"][-1].get("ended_at") else None
        mine = [v for v in self.vms if v["labels"].get("arc2-job") == job["id"] and v["status"] != "DELETED"]
        if self.s.read_json(f"{e['root']}/cancel.json"):
            for v in mine:
                self.delete_vm(v, "cancelled")
            if a:
                self.end(job, a, "cancelled")
            sh["status"], sh["waiting"] = "cancelled", None
            return
        if not a:
            return
        cur = [v for v in mine if v["labels"].get("arc2-attempt") == str(a["n"])]
        done = self.s.read_json(f"{J.attempt_root(job['user'], job['id'], a['n'])}/DONE.json")
        if done:
            a["seen_at"] = a.get("seen_at") or a["launched_at"]
            for v in cur:
                self.delete_vm(v, "finished")
            rc = done.get("exit_code")
            self.end(job, a, f"{done.get('why')}" + ("" if rc is None else f" (exit {rc})"))
            if done.get("ok"):
                sh["status"] = "done"
            else:
                sh["failures"] += 1
                sh["status"] = "failed" if sh["failures"] >= MAX_SETUP_FAILURES else "pending"
            return
        if a.get("create_op") and not a.get("seen_at"):   # a create still going when it was sent: did it fail since?
            res, why = self.g.operation(a["zone"], a["create_op"])
            if res == "refused":
                for v in cur:
                    self.delete_vm(v, "create refused")
                self.end(job, a, f"create refused: {str(why)[:200]}")
                self.said_no(job, sh, a["zone"], why)
                sh["status"] = "pending"
                return
        live = [v for v in cur if v["status"] in LIVE]
        if live:
            if not a.get("seen_at") and any(v["status"] not in ("PROVISIONING", "STAGING") for v in live):
                a["seen_at"] = J.iso(self.t)   # billed from here: a box that never got to RUNNING costs nothing
                sh["tried"] = []               # this sweep found a box
            prog = self.s.read_json(f"{J.attempt_root(job['user'], job['id'], a['n'])}/progress.json")
            if prog:
                a["progress"] = prog
            sh["status"] = "running" if a.get("seen_at") else "launching"
            return
        stopped = [v for v in cur if v["status"] in STOPPED]
        for v in stopped:
            self.delete_vm(v, "stopped without DONE")
        if not a.get("seen_at") and not stopped:
            if (self.t - J.parse(a["launched_at"])).total_seconds() < GRACE_UP_S:
                sh["status"] = "launching"
                return
            self.end(job, a, "never came up")
            sh["never_up"] += 1
            sh["lost_zone"] = a["zone"]
            sh["tried"] = sorted(set(sh.get("tried") or []) | {a["zone"]})
            sh["status"] = "pending"
            return
        a["seen_at"] = a.get("seen_at") or a["launched_at"]
        ran = (self.t - J.parse(a["seen_at"])).total_seconds()
        if ran >= job["hours"] * 3600 + 1800:
            self.end(job, a, "box gone after its time limit without DONE")
            sh["status"] = "failed"
            return
        self.end(job, a, "on-demand box stopped without DONE (host maintenance or error)" if job.get("on_demand")
                 else "preempted (Spot)")
        sh["preemptions"] += 1
        sh["lost_zone"] = a["zone"]
        sh["status"] = "pending"

    def bill(self, entries):
        users = self.ledger.setdefault("users", {})
        for e in entries:
            prof = self.cfg["machines"][e["job"]["machine"]]
            st = e["state"]
            new = sum(J.attempt_cost(a, prof, self.t, e["job"].get("on_demand", False))
                      for a in st["shards"][0]["attempts"])
            delta = new - st.get("cost_usd", 0.0)
            if delta > 0:
                users[e["job"]["user"]] = round(users.get(e["job"]["user"], 0.0) + delta, 4)
            st["cost_usd"] = round(new, 4)

    def clean_strays(self, entries):
        """Every labelled box must be the open attempt of an unfinished job, and only one box per attempt."""
        want = {}
        for e in entries:
            sh = e["state"]["shards"][0]
            if sh["attempts"] and not sh["attempts"][-1].get("ended_at"):
                a = sh["attempts"][-1]
                want[(e["job"]["id"], str(a["n"]))] = a["zone"]
        kept = set()
        for v in self.vms:
            if v["status"] == "DELETED":
                continue
            key = (v["labels"].get("arc2-job"), v["labels"].get("arc2-attempt"))
            if key not in want:
                self.delete_vm(v, "stray: not an open attempt")
            elif key in kept or v["zone"] != want[key]:
                self.delete_vm(v, "twin")
            else:
                kept.add(key)

    def zone_order(self, prof, sh, prefer_us=False):
        primary, fallback = list(prof["zones"]), list(prof.get("fallback_zones") or [])
        tiers = [primary, fallback]
        if prefer_us:   # every US zone (from either list) first, then Canada, then Europe/Asia
            tiers = [[z for z in primary + fallback if J.is_us(z)], [z for z in primary if not J.is_us(z)],
                     [z for z in fallback if not J.is_us(z)]]
        tried = set(sh.get("tried") or [])
        order = []
        for tier in tiers:   # a tier joins only once every zone before it said no
            order += tier
            if not set(order) <= tried:
                break
        nxt = sh.get("next_zone")
        if nxt in order:   # resume after the last zone tried
            i = order.index(nxt)
            order = order[i:] + order[:i]
        lost = sh.get("lost_zone")
        if lost in order and len(order) > 1:   # the zone that just lost a box goes last
            order.remove(lost)
            order.append(lost)
        return order

    def launch(self, entries):
        cfg = self.cfg
        in_use, by_user = {}, {}   # in_use per box profile: each profile's max_vms caps only its own boxes
        on_demand = 0              # on-demand boxes of every user and profile
        max_on_demand = int(cfg.get("max_on_demand_vms", 1))
        for e in entries:
            if e["state"]["shards"][0]["status"] in ("launching", "running"):
                in_use[e["job"]["machine"]] = in_use.get(e["job"]["machine"], 0) + 1
                by_user[e["job"]["user"]] = by_user.get(e["job"]["user"], 0) + 1
                on_demand += bool(e["job"].get("on_demand"))
        spend = self.ledger.get("users", {})
        for e in entries:
            job, sh = e["job"], e["state"]["shards"][0]
            if sh["status"] != "pending":
                continue
            u = job["user"]
            rec = self.users.get(u) or {}
            prof = cfg["machines"][job["machine"]]
            if cfg.get("paused") or rec.get("paused") or rec.get("disabled") or not rec:
                sh["waiting"] = "paused"
                continue
            if not rec.get("sa"):
                sh["waiting"] = "no box account for this user yet"
                continue
            if len(sh["attempts"]) >= MAX_ATTEMPTS:
                sh["status"], sh["waiting"] = "failed", f"gave up after {MAX_ATTEMPTS} attempts"
                continue
            if in_use.get(job["machine"], 0) >= prof["max_vms"]:
                sh["waiting"] = f"all {prof['max_vms']} boxes are busy"
                continue
            if by_user.get(u, 0) >= int(rec.get("max_vms", 1)):
                sh["waiting"] = f"your {rec.get('max_vms', 1)} boxes are busy"
                continue
            if job.get("on_demand") and on_demand >= max_on_demand:
                sh["waiting"] = ("on-demand boxes are turned off for now" if max_on_demand <= 0 else
                                 f"on-demand boxes: {max_on_demand} at a time for the whole team, and that is in use; "
                                 "this job starts when one is free")
                continue
            if spend.get(u, 0.0) >= float(rec.get("daily_cap_usd", 0)):
                sh["waiting"] = "daily cap reached (resets at midnight New York time)"
                continue
            if self.launch_one(e, prof, rec):
                in_use[job["machine"]] = in_use.get(job["machine"], 0) + 1
                by_user[u] = by_user.get(u, 0) + 1
                on_demand += bool(job.get("on_demand"))

    def spec(self, job, n, prof):
        s = self.s
        inputs = []
        for mount, uid in [("job", job["upload_id"])] + sorted(job.get("mounts", {}).items()):
            up = s.read_json(f"{J.upload_root(job['user'], uid)}/upload.json") or {}
            for rel, m in sorted((up.get("files") or {}).items()):
                inputs.append({"dst": f"{mount}/{rel}", "bytes": m["bytes"], "sha256": m["sha256"],
                               "parts": [J.part_name(job["user"], uid, rel, i) for i in range(m["parts"])]})
        restore = []
        if job.get("resume", True) and n > 1:
            root = J.job_root(job["user"], job["id"])
            by_attempt = {}
            for name, size in s.list_meta(f"{root}/s0/"):
                rel = name[len(root) + len("/s0/"):]
                head, _, rest = rel.partition("/")
                if rest.startswith("working/") and head[1:].isdigit() and int(head[1:]) < n:
                    by_attempt.setdefault(int(head[1:]), []).append({"src": name, "rel": rest[len("working/"):],
                                                                      "bytes": size})
            if by_attempt:
                restore = by_attempt[max(by_attempt)]
        return {"job": job["id"], "user": job["user"], "attempt": n, "entry": job["entry"], "hours": job["hours"],
                "network": job["network"], "env": job["env"], "container_image": prof["container_image"],
                "inputs": inputs, "restore": restore, "out": J.attempt_root(job["user"], job["id"], n)}

    def launch_one(self, e, prof, rec):
        job, sh = e["job"], e["state"]["shards"][0]
        n = len(sh["attempts"]) + 1
        root = J.attempt_root(job["user"], job["id"], n)
        script, agent = self.vm_code or vm_files()
        # One sweep over the zones not tried since this job last got a box (US and Canada, then Europe/Asia); when
        # every zone has said no, start over.
        od, us = bool(job.get("on_demand")), bool(job.get("prefer_us"))
        tried = set(sh.get("tried") or [])
        cands = [z for z in self.zone_order(prof, sh, us) if z not in tried]
        if not cands:
            sh["tried"] = []
            cands = self.zone_order(prof, sh, us)
        tries = 0
        for zone in cands:
            if (prof["machine_type"], zone, od) in self.refused_zones:
                continue
            if tries >= int(prof.get("zones_per_check", 4)) or time.monotonic() > self.deadline:
                break
            tries += 1
            if tries == 1:
                self.s.write_json(f"{root}/spec.json", self.spec(job, n, prof))
            name = vm_name(job["id"], n)
            labels = {"purpose": "arc2-job", "arc2-user": job["user"], "arc2-job": job["id"], "arc2-attempt": str(n)}
            md = {"startup-script": script, "arc2-agent": agent, "arc2-bucket": self.s.bucket_name,
                  "arc2-attempt-root": root, "arc2-run-id": name, "install-nvidia-driver": "True"}
            body = instance_body(name, zone, prof, labels, md, rec["sa"], job["hours"], od)
            try:
                res, why, op = self.g.insert(zone, body)
            except Exception as exc:  # noqa: BLE001
                res, why, op = "unknown", repr(exc), None
            if res in ("ok", "unknown"):
                # an unknown create keeps its operation, so the next check can tell a late "no" from a box
                sh["attempts"].append({"n": n, "zone": zone, "vm": name, "launched_at": J.iso(self.t), "create": res,
                                       "create_op": op if res == "unknown" else None,
                                       "seen_at": None, "ended_at": None, "outcome": None, "progress": None})
                sh["status"], sh["waiting"] = "launching", None
                if res == "ok":   # an unknown one keeps the sweep until its box shows up or its zone says no
                    sh["tried"] = []
                sh["next_zone"] = zone   # a relaunch starts where the last box came from (unless it was lost there)
                self.report["launched"].append({"job": job["id"], "user": job["user"], "attempt": n, "zone": zone,
                                                "create": res})
                return True
            self.said_no(job, sh, zone, why)
        sh["waiting"] = f"no free {'on-demand' if od else 'Spot'} box yet (retried every 2 minutes)"
        return False

    def said_no(self, job, sh, zone, why):
        """The zone refused this job's box (at once, or later through the create's operation): skip it for the rest
        of this check and this sweep, and move the job's cursor past it."""
        prof = self.cfg["machines"][job["machine"]]
        self.refused_zones.add((prof["machine_type"], zone, bool(job.get("on_demand"))))
        sh["tried"] = sorted(set(sh.get("tried") or []) | {zone})
        order = self.zone_order(prof, sh, bool(job.get("prefer_us")))   # with the next tier once this one said no
        sh["next_zone"] = order[(order.index(zone) + 1) % len(order)] if zone in order else None
        sh["launch_errors"] = (sh.get("launch_errors") or [])[-9:] + [{"zone": zone, "why": str(why)[:300],
                                                                      "at": J.iso(self.t)}]
        self.report["refused"].append({"job": job["id"], "zone": zone, "why": str(why)[:120]})
