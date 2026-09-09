"""Parse frozen helper-arm commands in isolation, without starting inference."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    bundle, output = map(lambda p: Path(p).resolve(), sys.argv[1:])
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(bundle / 'scripts'), str(bundle)]
    import run_nvarc_opencode_fallback as fallback
    commands = json.loads((bundle / 'COMMANDS.json').read_text())
    parsed = {}
    for name, item in commands.items():
        sys.argv = [item['argv'][2]] + item['argv'][3:]
        args = fallback.parse_args()
        assert fallback.protocol.rlm_helper_max_tokens(args) == 32768
        assert fallback.protocol.rlm_helper_wall_seconds(args) is None
        assert fallback.protocol.native_bash_timeout_identity(args) == {'opencode_bash_default_timeout_ms': 300000}
        assert fallback.protocol.rlm_helper_identity(args)
        assert args.prompt_only_test_inputs and args.opencode_sandbox and args.no_task_timeout
        assert args.stop_on_training_pass and args.concurrency == 15
        parsed[name] = vars(args)
    control, treatment = parsed['helper27'], parsed['helper9']
    differences = {key: {'helper27': control[key], 'helper9': treatment[key]}
                   for key in control if control[key] != treatment[key]}
    assert set(differences) == {'output', 'records_output', 'scratch_root', 'rlm_helper_base_url', 'rlm_helper_model_id'}
    assert commands['helper27']['env'] == commands['helper9']['env'] == {'ARC_OPENCODE_SAMPLING_SEED': '20260910'}
    for module in (fallback, fallback.protocol, fallback.protocol.harness):
        assert Path(module.__file__).is_relative_to(bundle), module.__file__
    for path in bundle.rglob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
    for line in (bundle / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == digest
    receipt = {'status': 'prepared_not_dispatched', 'frozen_imports_verified': True,
               'commands_parsed': 2, 'syntax_and_manifest_valid': True,
               'differences': differences, 'same_seed': True, 'gpu_action': False,
               'lifecycle_verified': False, 'bundle': str(bundle),
               'manifest_sha256': hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, default=str) + '\n')
    print(json.dumps(receipt, indent=2, default=str))


if __name__ == '__main__':
    main()
