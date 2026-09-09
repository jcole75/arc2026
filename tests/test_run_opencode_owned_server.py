import copy
import json
import threading

import pytest
from scripts.run_opencode_owned_server import SCHEMA, cleanup, create_command, fingerprint, run


def fixture():
    argv = [
        "--model",
        "/models/qwen",
        "--port",
        "8000",
        "--max-model-len",
        "262144",
        "--max-num-seqs",
        "15",
        "--max-num-batched-tokens",
        "32768",
        "--kv-cache-memory-bytes",
        str(40 * 1024**3),
        "--language-model-only",
        "--served-model-name",
        "qwen38-nvfp4",
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":2}',
    ]
    source = {
        "Image": "sha256:" + "a" * 64,
        "Config": {
            "Entrypoint": ["vllm", "serve"],
            "Cmd": argv,
            "Env": ["VLLM_TEST=1", "HF_HUB_OFFLINE=1", "SECRET=omitted"],
        },
        "Mounts": [{"Type": "bind", "Source": "/model", "Destination": "/models", "RW": False}],
    }
    spec = {
        "source_container": "source27",
        "container_name": "owned27",
        "model_port": 8124,
        "expected_image": source["Image"],
        "expected_source_command": list(argv),
        "expected_mounts": [{"source": "/model", "destination": "/models", "read_only": True}],
        "server_context_limit": 262144,
        "max_num_seqs": 15,
        "max_num_batched_tokens": 32768,
        "kv_cache_bytes": 40 * 1024**3,
        "model_id": "qwen38-nvfp4",
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "max_images": 12,
    }
    return spec, source


class FakeDocker:
    def __init__(self, spec, source):
        self.spec, self.source = spec, source
        self.created = False
        self.running = False
        self.calls = []
        self.fail_observations = 0
        self.identity = "b" * 64

    def inspect(self, name):
        if name == self.spec["source_container"]:
            return self.source
        if not self.created:
            return None
        if self.fail_observations:
            self.fail_observations -= 1
            raise OSError("temporary Docker read error")
        return {
            "Id": self.identity,
            "Config": {
                "Labels": {
                    "arc.shared.schema": SCHEMA,
                    "arc.shared.run_id": "trial",
                    "arc.shared.fingerprint": fingerprint(self.spec),
                }
            },
            "State": {"Running": self.running},
        }

    def command(self, argv):
        self.calls.append(argv)
        action = argv[2]
        if action == "create":
            self.created = True
            return self.identity
        if action == "start":
            self.running = True
        if action == "stop":
            self.running = False
        return self.identity


def test_frozen_source_settings_and_readonly_mounts():
    spec, source = fixture()
    argv = create_command(spec, source, "trial")
    assert "--language-model-only" not in argv
    assert argv[argv.index("--port") + 1] == "8124"
    assert json.loads(argv[argv.index("--limit-mm-per-prompt") + 1])["image"]["count"] == 12
    assert "/model:/models:ro" in argv
    assert "SECRET=omitted" not in argv
    changed = copy.deepcopy(source)
    changed["Config"]["Cmd"] += ["--different-setting"]
    with pytest.raises(ValueError, match="source command"):
        create_command(spec, changed, "trial")


def test_slow_live_startup_and_explicit_stop_preserve_receipts(tmp_path):
    spec, source = fixture()
    docker = FakeDocker(spec, source)
    event = threading.Event()
    ticks = []
    output = tmp_path / "owned"
    output.mkdir()  # Shared supervisor precreates the readiness parent.

    def probe(*_):
        return len(ticks) >= 40

    def pause():
        ticks.append(1)
        if len(ticks) == 43:
            event.set()

    run(spec, "trial", output, event, inspect=docker.inspect, command=docker.command, probe=probe, pause=pause)
    assert len(ticks) == 43
    assert (output / "READY.json").is_file()
    assert json.loads((output / "STOPPED.json").read_text())["id"] == docker.identity
    assert not docker.running
    assert [v[2] for v in docker.calls] == ["create", "start", "stop"]
    assert docker.calls[-1][-1] == docker.identity


def test_transient_observation_does_not_restart_server(tmp_path):
    spec, source = fixture()
    docker = FakeDocker(spec, source)
    event = threading.Event()
    ticks = []

    def command(argv):
        result = docker.command(argv)
        if argv[2] == "start":
            docker.fail_observations = 2
        return result

    def pause():
        ticks.append(1)
        if len(ticks) == 4:
            event.set()

    run(
        spec,
        "trial",
        tmp_path / "owned",
        event,
        inspect=docker.inspect,
        command=command,
        probe=lambda *_: True,
        pause=pause,
    )
    assert [v[2] for v in docker.calls] == ["create", "start", "stop"]


def test_existing_container_is_not_reused_or_stopped(tmp_path):
    spec, source = fixture()
    docker = FakeDocker(spec, source)
    docker.created = docker.running = True
    with pytest.raises(RuntimeError, match="existing container"):
        run(spec, "trial", tmp_path / "owned", threading.Event(), inspect=docker.inspect, command=docker.command)
    assert docker.running and docker.calls == []


def test_container_exit_is_failure_not_slow_startup(tmp_path):
    spec, source = fixture()
    docker = FakeDocker(spec, source)

    def command(argv):
        result = docker.command(argv)
        if argv[2] == "start":
            docker.running = False
        return result

    with pytest.raises(RuntimeError, match="container exited"):
        run(
            spec,
            "trial",
            tmp_path / "owned",
            threading.Event(),
            inspect=docker.inspect,
            command=command,
            probe=lambda *_: False,
        )
    assert [v[2] for v in docker.calls] == ["create", "start"]
    assert (tmp_path / "owned/FAILED.json").is_file()
    assert (tmp_path / "owned/STOPPED.json").is_file()


def test_cancel_before_mutation_and_transient_cleanup_retry(tmp_path):
    spec, source = fixture()
    docker = FakeDocker(spec, source)
    event = threading.Event()
    event.set()
    run(spec, "trial", tmp_path / "cancelled", event, inspect=docker.inspect, command=docker.command)
    assert not docker.calls
    docker.created = docker.running = True
    docker.fail_observations = 1
    result = cleanup(spec, "trial", docker.identity, docker.inspect, docker.command, pause=lambda _: None)
    assert result["shutdown_confirmed"] and len(result["errors"]) == 1
    assert not docker.running


def test_cleanup_failure_is_explicit_and_foreign_container_never_stopped():
    spec, source = fixture()
    docker = FakeDocker(spec, source)
    docker.created = docker.running = True

    def failing(_):
        raise OSError("Docker unavailable")

    result = cleanup(spec, "trial", docker.identity, failing, docker.command, pause=lambda _: None)
    assert not result["shutdown_confirmed"] and len(result["errors"]) == 3
    foreign = docker.inspect(docker.identity)
    foreign["Config"]["Labels"]["arc.shared.run_id"] = "another-run"
    result = cleanup(spec, "trial", docker.identity, lambda _: foreign, docker.command)
    assert result["status"] == "ownership_mismatch" and not docker.calls
