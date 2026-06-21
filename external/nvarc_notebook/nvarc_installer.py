import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata as importlib_metadata
from pathlib import Path

try:
    from packaging import tags as packaging_tags
    from packaging.utils import parse_wheel_filename
except Exception:  # pragma: no cover - Kaggle images normally include packaging.
    packaging_tags = None
    parse_wheel_filename = None

RUNTIME_PACKAGES = [
    'unsloth==2026.4.2',
    'unsloth_zoo==2026.4.2',
    'trl==0.24.0',
    'peft==0.18.1',
    'transformers==5.3.0',
    'accelerate==1.13.0',
    'datasets==4.3.0',
    'huggingface_hub==1.8.0',
    'hf_transfer==0.1.9',
    'hf_xet==1.4.2',
    'sentencepiece==0.2.1',
    'safetensors==0.7.0',
    'tokenizers==0.22.2',
    'bitsandbytes==0.49.2',
    'torchao==0.16.0',
    'cut_cross_entropy==25.1.1',
    'tyro==1.0.11',
    'docstring_parser==0.17.0',
    'typer==0.24.1',
    'msgspec==0.20.0',
    'wheel==0.46.3',
    'pydantic==2.12.5',
    'pydantic_core==2.41.5',
    'annotated_types==0.7.0',
    'typing_inspection==0.4.2',
    'nest_asyncio==1.6.0',
    'diffusers==0.37.1',
    'anyio==4.13.0',
    'httpcore==1.0.9',
    'h11==0.16.0',
    'importlib_metadata==8.7.0',
    'zipp==3.23.0',
    'dill==0.4.0',
    'multiprocess==0.70.16',
    'fsspec==2025.9.0',
    'xxhash==3.6.0',
    'requests==2.33.0',
    'pandas==3.0.1',
]
OPTIONAL_T4_PACKAGES = ['xformers==0.0.28.post3']
MODERN_T4_TORCH_PACKAGES = [
    'torch==2.8.0+cu128',
    'torchvision==0.23.0+cu128',
    'torchaudio==2.8.0+cu128',
]
VLLM_RUNTIME_PACKAGE = 'vllm==0.10.2'
VLLM_DEP_PACKAGES = [
    'cachetools==7.0.5',
    'blake3==1.0.8',
    'diskcache==5.6.3',
    'cloudpickle==3.1.2',
    'depyf==0.19.0',
    'astor==0.8.1',
    'einops==0.8.2',
    'fastapi==0.135.3',
    'frozendict==2.4.6',
    'gguf==0.18.0',
    'lark==1.2.2',
    'llguidance==0.7.30',
    'lm_format_enforcer==0.11.3',
    'mistral_common==1.11.0',
    'nvidia_ml_py==13.595.45',
    'openai==2.30.0',
    'openai_harmony==0.0.8',
    'opencv_python_headless==4.13.0.92',
    'outlines_core==0.2.11',
    'partial_json_parser==0.2.1.1.post7',
    'prometheus_client==0.24.1',
    'prometheus_fastapi_instrumentator==7.1.0',
    'py_cpuinfo==9.0.0',
    'pyzmq==27.1.0',
    'ray==2.54.1',
    'tiktoken==0.12.0',
    'uvicorn==0.43.0',
    'watchfiles==1.1.1',
    'python_json_logger==4.1.0',
    'ninja==1.13.0',
    'pybase64==1.4.3',
    'cbor2==5.9.0',
    'setproctitle==1.3.7',
    'numba==0.61.2',
    'scipy==1.16.2',
    'xgrammar==0.1.23',
]
VLLM_NODEPS_PACKAGES = [
    'compressed-tensors==0.11.0',
    'xformers==0.0.32.post1',
]
FLASH_ATTN_WHEEL = "flash_attn-2.8.3+cu128torch2.8-cp312-cp312-linux_x86_64.whl"
PTXAS_WHEEL_PATTERNS = [
    'nvidia_cuda_nvcc_cu12-*.whl',
    'nvidia_cuda_nvcc_cu11-*.whl',
]
DEFAULT_UNSLOTH_UTILITY_SLUG = 'pip-install-unsloth-flash-patch'


def run(cmd, check=True):
    print('+', ' '.join(shlex.quote(str(part)) for part in cmd))
    return subprocess.run(cmd, check=check)


def runtime_uninstalls_enabled() -> bool:
    return os.environ.get('NVARC_ALLOW_RUNTIME_UNINSTALLS', '0').strip().lower() in {'1', 'true', 'yes', 'y'}


def env_truthy(name: str, default: str = '0') -> bool:
    return os.environ.get(name, default).strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


def maybe_uninstall(packages: list[str]):
    if not packages:
        return
    if not runtime_uninstalls_enabled():
        print(
            'Skipping runtime package uninstall on read-only Kaggle image. '
            f'Set NVARC_ALLOW_RUNTIME_UNINSTALLS=1 to force uninstall: {packages}'
        )
        return
    run([sys.executable, '-m', 'pip', 'uninstall', '-y', *packages], check=False)


def _supported_wheel_tags():
    if packaging_tags is None:
        return None
    return set(packaging_tags.sys_tags())


_SUPPORTED_WHEEL_TAGS = _supported_wheel_tags()


def wheel_is_supported(path: Path) -> bool:
    if parse_wheel_filename is not None and _SUPPORTED_WHEEL_TAGS is not None:
        try:
            _, _, _, wheel_tags = parse_wheel_filename(path.name)
        except Exception:
            return True
        return bool(wheel_tags & _SUPPORTED_WHEEL_TAGS)

    # Minimal fallback when packaging is unavailable. Pure Python wheels are OK;
    # CPython ABI wheels must match the active interpreter.
    wheel_name = path.name[:-4] if path.name.endswith('.whl') else path.name
    parts = wheel_name.rsplit('-', 3)
    if len(parts) < 4:
        return True
    py_tags = parts[1].split('.')
    interpreter_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    if any(tag.startswith('py') for tag in py_tags):
        return True
    cp_tags = [tag for tag in py_tags if tag.startswith('cp')]
    return not cp_tags or interpreter_tag in cp_tags


def installed_distribution_version(package_name: str) -> str | None:
    candidates = {
        package_name,
        package_name.replace('_', '-'),
        package_name.replace('-', '_'),
    }
    for candidate in candidates:
        try:
            return importlib_metadata.version(candidate)
        except importlib_metadata.PackageNotFoundError:
            continue
    return None


def pip_install_command(no_deps: bool) -> list[str]:
    cmd = [sys.executable, '-m', 'pip', 'install', '--ignore-installed', '--no-cache-dir']
    if no_deps:
        cmd.append('--no-deps')
    return cmd


def _existing_executable(path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    except OSError:
        return None
    return None


def _python_install_roots() -> list[Path]:
    roots: list[Path] = []
    for raw in [*sys.path, *sysconfig.get_paths().values()]:
        if not raw:
            continue
        path = Path(raw)
        if path not in roots:
            roots.append(path)
    return roots


def find_triton_ptxas() -> Path | None:
    env_path = _existing_executable(Path(os.environ['TRITON_PTXAS_PATH'])) if os.environ.get('TRITON_PTXAS_PATH') else None
    if env_path is not None:
        return env_path

    candidates: list[Path] = [
        Path('/usr/local/cuda-12.8/bin/ptxas'),
        Path('/usr/local/cuda-12.6/bin/ptxas'),
        Path('/usr/local/cuda/bin/ptxas'),
    ]
    which_ptxas = shutil.which('ptxas')
    if which_ptxas:
        candidates.append(Path(which_ptxas))
    for root in _python_install_roots():
        candidates.extend(
            [
                root / 'nvidia' / 'cuda_nvcc' / 'bin' / 'ptxas',
                root / 'triton' / 'backends' / 'nvidia' / 'bin' / 'ptxas',
            ]
        )
    for candidate in candidates:
        found = _existing_executable(candidate)
        if found is not None:
            return found
    return None


def configure_triton_ptxas_path() -> Path | None:
    ptxas = find_triton_ptxas()
    if ptxas is None:
        print('WARNING: no ptxas binary found for Triton JIT yet.')
        return None
    os.environ['TRITON_PTXAS_PATH'] = str(ptxas)
    ptxas_dir = str(ptxas.parent)
    path_parts = os.environ.get('PATH', '').split(os.pathsep) if os.environ.get('PATH') else []
    if ptxas_dir not in path_parts:
        os.environ['PATH'] = os.pathsep.join([ptxas_dir, *path_parts]) if path_parts else ptxas_dir
    print(f'Configured TRITON_PTXAS_PATH={ptxas}')
    return ptxas


def detect_gpu():
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
            text=True,
        ).strip().splitlines()
    except Exception as exc:
        print(f'Could not query nvidia-smi: {exc}')
        return '', ''
    if not output:
        return '', ''
    parts = [part.strip() for part in output[0].split(',', 1)]
    if len(parts) == 1:
        return parts[0], ''
    return parts[0], parts[1]


def find_dataset_root(slug: str) -> Path | None:
    for candidate in [Path('/kaggle/input') / slug, Path('/kaggle/input/datasets/jcole75') / slug]:
        if candidate.exists():
            return candidate
    return None


def prepend_pythonpath(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
    existing = [part for part in os.environ.get('PYTHONPATH', '').split(os.pathsep) if part]
    existing = [part for part in existing if part != text]
    os.environ['PYTHONPATH'] = os.pathsep.join([text, *existing])


def looks_like_unsloth_utility_runtime(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / 'unsloth').is_dir()
        and (path / 'unsloth_zoo').is_dir()
    )


def find_unsloth_utility_runtime_root() -> Path | None:
    explicit = os.environ.get('NVARC_UNSLOTH_UTILITY_ROOT', '').strip()
    if explicit:
        root = Path(explicit)
        return root if looks_like_unsloth_utility_runtime(root) else None

    slug = os.environ.get('NVARC_UNSLOTH_UTILITY_SOURCE_SLUG', DEFAULT_UNSLOTH_UTILITY_SLUG).strip()
    owner = os.environ.get('NVARC_UNSLOTH_UTILITY_SOURCE_OWNER', 'sorokin').strip() or 'sorokin'
    underscored_slug = slug.replace('-', '_')
    candidates = [
        Path('/kaggle/input') / slug,
        Path('/kaggle/input') / underscored_slug,
        Path('/kaggle/input') / f'{owner}-{slug}',
        Path('/kaggle/input/kernels') / owner / slug,
        Path('/kaggle/input/code') / owner / slug,
        Path('/kaggle/input/datasets/jcole75') / slug,
        Path('/kaggle/input/datasets') / owner / slug,
        Path('/kaggle/usr/lib') / slug,
        Path('/kaggle/usr/lib') / underscored_slug,
    ]
    seen: set[Path] = set()
    existing: list[str] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            existing.append(str(candidate))
        if looks_like_unsloth_utility_runtime(candidate):
            return candidate

    for search_root in [Path('/kaggle/input'), Path('/kaggle/usr/lib')]:
        if not search_root.exists():
            continue
        frontier = [(search_root, 0)]
        while frontier:
            current, depth = frontier.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if current.exists():
                existing.append(str(current))
            if looks_like_unsloth_utility_runtime(current):
                return current
            if depth >= 4:
                continue
            try:
                children = sorted(child for child in current.iterdir() if child.is_dir())
            except OSError:
                continue
            frontier.extend((child, depth + 1) for child in children)

    if existing:
        preview = ', '.join(existing[:20])
        suffix = ' ...' if len(existing) > 20 else ''
        print(f'Unsloth utility runtime not found under existing candidate roots: {preview}{suffix}')
    return None


def missing_unsloth_utility_runtime_message() -> str:
    slug = os.environ.get('NVARC_UNSLOTH_UTILITY_SOURCE_SLUG', DEFAULT_UNSLOTH_UTILITY_SLUG).strip()
    owner = os.environ.get('NVARC_UNSLOTH_UTILITY_SOURCE_OWNER', 'sorokin').strip() or 'sorokin'
    explicit = os.environ.get('NVARC_UNSLOTH_UTILITY_ROOT', '').strip()
    if explicit:
        return (
            f'NVARC_UNSLOTH_UTILITY_ROOT={explicit!r} does not contain an Unsloth utility runtime. '
            'It must contain both unsloth/ and unsloth_zoo/.'
        )
    return (
        'Requested the original NVARC Unsloth utility runtime, but it was not mounted. '
        f'Attach Kaggle code source {owner}/{slug}, or set NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE=0 '
        'to allow falling back to the wheelhouse runtime.'
    )


def require_unsloth_utility_runtime() -> bool:
    return env_truthy('NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE', '0')


def activate_unsloth_utility_runtime(root: Path) -> None:
    prepend_pythonpath(root)
    print(f'Using Unsloth utility-script runtime from {root}')
    try:
        version_files = sorted(root.glob('unsloth-*.dist-info/METADATA')) + sorted(root.glob('unsloth_zoo-*.dist-info/METADATA'))
        for metadata_file in version_files[:4]:
            name = ''
            version = ''
            for line in metadata_file.read_text(errors='ignore').splitlines():
                if line.startswith('Name: '):
                    name = line.split(':', 1)[1].strip()
                elif line.startswith('Version: '):
                    version = line.split(':', 1)[1].strip()
                if name and version:
                    break
            if name or version:
                print(f'  {metadata_file.parent.name}: {name}=={version}')
    except Exception as exc:
        print(f'WARNING: could not summarize utility runtime versions: {exc}')


def find_dataset_roots(*slugs: str) -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()
    for slug in slugs:
        if not slug:
            continue
        root = find_dataset_root(slug)
        if root is None or root in seen:
            continue
        roots.append(root)
        seen.add(root)
    return roots


def restore_plus_wheel(src: Path) -> Path:
    fixed_name = (
        src.name
        .replace('2.5.1cu118', '2.5.1+cu118')
        .replace('0.20.1cu118', '0.20.1+cu118')
        .replace('2.8.0cu128', '2.8.0+cu128')
        .replace('0.23.0cu128', '0.23.0+cu128')
        .replace('2.8.3cu128torch2.8', '2.8.3+cu128torch2.8')
    )
    if fixed_name == src.name:
        return src
    dst_dir = Path(tempfile.mkdtemp(prefix='nvarc-wheel-fix-'))
    dst = dst_dir / fixed_name
    shutil.copy2(src, dst)
    return dst


def _normalize_wheel_roots(root_or_roots: Path | list[Path]) -> list[Path]:
    if isinstance(root_or_roots, list):
        return root_or_roots
    return [root_or_roots]


def get_wheelhouse_roots(root: Path) -> list[Path]:
    overlay_slug = os.environ.get('NVARC_WHEELHOUSE_OVERLAY_DATASET', 'arc2026-nvarc-wheelhouse-overlay')
    roots: list[Path] = []
    overlay_root = find_dataset_root(overlay_slug)
    if overlay_root is not None and overlay_root != root:
        roots.append(overlay_root)
    roots.append(root)
    return roots


def require_wheel(root_or_roots: Path | list[Path], pattern: str) -> Path:
    roots = _normalize_wheel_roots(root_or_roots)
    for root in roots:
        matches = [wheel for wheel in sorted(root.glob(pattern)) if wheel_is_supported(wheel)]
        if matches:
            return matches[-1]
    searched = ', '.join(str(root) for root in roots)
    raise FileNotFoundError(f'No wheel matching {pattern} under [{searched}]')


def split_requirement(requirement: str) -> tuple[str, str]:
    package, version = requirement.split('==', 1)
    return package.replace('-', '_'), version


def wheel_patterns_for_requirement(requirement: str) -> list[str]:
    pkg, version = split_requirement(requirement)
    patterns = [f'{pkg}-{version}-*.whl']
    if '+' in version:
        patterns.append(f"{pkg}-{version.replace('+', '')}-*.whl")
    return patterns


def find_compatible_wheel(
    roots: list[Path],
    requirement: str,
) -> tuple[Path | None, list[Path]]:
    incompatible_matches: list[Path] = []
    for root in roots:
        for pattern in wheel_patterns_for_requirement(requirement):
            matches = sorted(root.glob(pattern))
            compatible_matches = [match for match in matches if wheel_is_supported(match)]
            incompatible_matches.extend(match for match in matches if not wheel_is_supported(match))
            if compatible_matches:
                return compatible_matches[-1], incompatible_matches
    return None, incompatible_matches


def requested_requirement(package_names: list[str], package_name: str) -> str | None:
    normalized = package_name.replace('-', '_')
    for requirement in package_names:
        pkg, _ = split_requirement(requirement)
        if pkg == normalized:
            return requirement
    return None


def requirement_available_or_installed(roots: list[Path], requirement: str) -> bool:
    wheel, _ = find_compatible_wheel(roots, requirement)
    if wheel is not None:
        return True
    pkg, version = split_requirement(requirement)
    return installed_distribution_version(pkg) == version


def should_skip_requirement(requirement: str, package_names: list[str], roots: list[Path]) -> bool:
    pkg, _ = split_requirement(requirement)
    if pkg == 'pydantic':
        core_requirement = requested_requirement(package_names, 'pydantic_core')
        if core_requirement and not requirement_available_or_installed(roots, core_requirement):
            installed_core = installed_distribution_version('pydantic_core') or '<not installed>'
            print(
                f'WARNING: skipping {requirement} because matching {core_requirement} is not '
                f'available for Python {sys.version_info.major}.{sys.version_info.minor} '
                f'(installed pydantic_core: {installed_core}).'
            )
            return True
    return False


def install_explicit_wheels(root_or_roots: Path | list[Path], package_names: list[str]):
    roots = _normalize_wheel_roots(root_or_roots)
    wheel_paths = []
    for requirement in package_names:
        pkg, _ = split_requirement(requirement)
        if should_skip_requirement(requirement, package_names, roots):
            continue
        wheel, incompatible_matches = find_compatible_wheel(roots, requirement)
        if wheel is None:
            searched = ', '.join(str(root) for root in roots)
            if incompatible_matches:
                installed = installed_distribution_version(pkg)
                if installed is not None:
                    names = ', '.join(path.name for path in incompatible_matches[:4])
                    print(
                        f'WARNING: no compatible wheel found for {requirement} on Python '
                        f'{sys.version_info.major}.{sys.version_info.minor}; using installed '
                        f'{pkg}=={installed}. Incompatible wheel(s): {names}'
                    )
                    continue
                names = ', '.join(path.name for path in incompatible_matches[:4])
                message = (
                    f'No compatible wheel for {requirement} under [{searched}] on Python '
                    f'{sys.version_info.major}.{sys.version_info.minor}; incompatible wheel(s): {names}'
                )
                if os.environ.get('NVARC_STRICT_WHEEL_COMPAT', '0').strip().lower() in {'1', 'true', 'yes', 'y'}:
                    raise FileNotFoundError(message)
                print(f'WARNING: {message}; continuing without installing this package.')
                continue
            raise FileNotFoundError(f'No wheel matching {wheel_patterns_for_requirement(requirement)} under [{searched}]')
        wheel_paths.append(str(restore_plus_wheel(wheel)))
    if not wheel_paths:
        print('No explicit wheel installs required after compatibility filtering.')
        return
    cmd = [*pip_install_command(no_deps=True), '--no-index']
    for root in roots:
        cmd.extend(['--find-links', str(root)])
    cmd.extend(wheel_paths)
    run(cmd)


def install_resolved_packages(root_or_roots: Path | list[Path], package_names: list[str]):
    roots = _normalize_wheel_roots(root_or_roots)
    cmd = [*pip_install_command(no_deps=False), '--no-index']
    for root in roots:
        cmd.extend(['--find-links', str(root)])
    cmd.extend(package_names)
    run(cmd)


def maybe_install_ptxas_from_wheelhouse(root_or_roots: Path | list[Path]) -> Path | None:
    configured = configure_triton_ptxas_path()
    if configured is not None:
        return configured

    roots = _normalize_wheel_roots(root_or_roots)
    ptxas_wheel: Path | None = None
    for root in roots:
        for pattern in PTXAS_WHEEL_PATTERNS:
            matches = [wheel for wheel in sorted(root.glob(pattern)) if wheel_is_supported(wheel)]
            if matches:
                ptxas_wheel = matches[-1]
                break
        if ptxas_wheel is not None:
            break

    if ptxas_wheel is None:
        searched = ', '.join(str(root) for root in roots)
        print(f'WARNING: no compatible nvidia-cuda-nvcc wheel found under [{searched}]; Triton may fail without ptxas.')
        return None

    print(f'Installing ptxas provider wheel: {ptxas_wheel.name}')
    cmd = [*pip_install_command(no_deps=True), '--no-index']
    for root in roots:
        cmd.extend(['--find-links', str(root)])
    cmd.append(str(restore_plus_wheel(ptxas_wheel)))
    run(cmd)
    return configure_triton_ptxas_path()


def maybe_install_vllm(root: Path | list[Path] | None, needs_pascal_stack: bool, allow_internet: bool):
    requested_backend = os.environ.get('NVARC_GLOBAL_INFERENCE_BACKEND', 'unsloth').strip().lower()
    if requested_backend != 'vllm':
        return
    gpu_name, compute_cap = detect_gpu()
    if compute_cap and compute_cap.startswith('6.'):
        print(f'vLLM backend requested on unsupported Pascal GPU ({gpu_name} / cc {compute_cap}); skipping vLLM install.')
        os.environ['NVARC_GLOBAL_INFERENCE_BACKEND'] = 'unsloth'
        return
    print(f'Installing optional vLLM runtime ({VLLM_RUNTIME_PACKAGE})...')
    try:
        if root is not None:
            roots = get_wheelhouse_roots(root) if isinstance(root, Path) else _normalize_wheel_roots(root)
            install_resolved_packages(roots, VLLM_DEP_PACKAGES)
            install_explicit_wheels(roots, VLLM_NODEPS_PACKAGES)
            install_explicit_wheels(roots, [VLLM_RUNTIME_PACKAGE])
            return
        if allow_internet:
            run([*pip_install_command(no_deps=False), VLLM_RUNTIME_PACKAGE])
            return
        raise FileNotFoundError('vLLM backend requested, but the NVARC wheelhouse is unavailable and internet installs are disabled.')
    except Exception as exc:
        print(f'WARNING: optional vLLM install failed ({type(exc).__name__}: {exc}). Falling back to Unsloth inference backend.')
        os.environ['NVARC_GLOBAL_INFERENCE_BACKEND'] = 'unsloth'


def install_from_wheelhouse(root: Path, needs_pascal_stack: bool, allow_internet: bool):
    print(f'Using NVARC wheelhouse: {root}')
    roots = get_wheelhouse_roots(root)
    if len(roots) > 1:
        print(f'Using NVARC wheelhouse overlay: {roots[0]}')
    if needs_pascal_stack:
        p100_slug = os.environ.get('NVARC_P100_WHEELHOUSE_DATASET', 'arc2026-p100-wheelhouse')
        p100_root = find_dataset_root(p100_slug)
        if p100_root is None:
            if not allow_internet:
                raise FileNotFoundError(f'P100 wheelhouse dataset not mounted: {p100_slug}')
            print('P100 wheelhouse missing; falling back to internet for Pascal torch stack...')
            run([
                sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--force-reinstall',
                'torch==2.5.1+cu118', 'torchvision==0.20.1+cu118', 'torchaudio==2.5.1+cu118',
                '--index-url', 'https://download.pytorch.org/whl/cu118',
            ])
        else:
            # Gather all torch, nvidia, and triton wheels from the P100 wheelhouse
            patterns = ['torch-*.whl', 'torchvision-*.whl', 'torchaudio-*.whl', 'nvidia_*.whl', 'triton-*.whl']
            wheels_to_install = []
            for pattern in patterns:
                for w in p100_root.glob(pattern):
                    wheels_to_install.append(str(restore_plus_wheel(w)))
            
            if not wheels_to_install:
                raise FileNotFoundError(f'No torch or nvidia wheels found in P100 wheelhouse: {p100_root}')
                
            print(f'Installing P100 stack wheels: {[Path(w).name for w in wheels_to_install]}')
            run([*pip_install_command(no_deps=True), '--no-index', '--find-links', str(p100_root), *wheels_to_install])
        install_explicit_wheels(roots, RUNTIME_PACKAGES)
    else:
        requested_backend = os.environ.get('NVARC_GLOBAL_INFERENCE_BACKEND', 'unsloth').strip().lower()
        use_modern_torch_stack = requested_backend == 'vllm' or os.environ.get('NVARC_FORCE_MODERN_TORCH_STACK', '0') == '1'
        if use_modern_torch_stack:
            print('Installing modern non-Pascal torch runtime from NVARC wheelhouse...')
            install_explicit_wheels(roots, MODERN_T4_TORCH_PACKAGES)

        if use_modern_torch_stack:
            # vLLM on T4 should only pull the exact cu12 runtime wheels paired with torch 2.8.0+cu128.
            patterns = ['nvidia_*_cu12-*.whl', 'triton-*.whl']
            extra_wheels = []
            for wheel_root in roots:
                for pattern in patterns:
                    for w in wheel_root.glob(pattern):
                        extra_wheels.append(str(restore_plus_wheel(w)))
            if extra_wheels:
                print(f'Installing extra runtime wheels: {[Path(w).name for w in extra_wheels]}')
                cmd = [*pip_install_command(no_deps=True), '--no-index']
                for wheel_root in roots:
                    cmd.extend(['--find-links', str(wheel_root)])
                cmd.extend(extra_wheels)
                run(cmd)
            install_explicit_wheels(roots, RUNTIME_PACKAGES)
        else:
            try:
                install_explicit_wheels(roots, [*RUNTIME_PACKAGES, *OPTIONAL_T4_PACKAGES])
            except FileNotFoundError:
                install_explicit_wheels(roots, RUNTIME_PACKAGES)
                print('Optional xformers wheel not found in wheelhouse; continuing without it.')
        
        if use_modern_torch_stack:
            flash_attn = restore_plus_wheel(require_wheel(roots, 'flash_attn-2.8.3*cp312*linux_x86_64.whl'))
            cmd = [*pip_install_command(no_deps=True), '--no-index']
            for wheel_root in roots:
                cmd.extend(['--find-links', str(wheel_root)])
            cmd.append(str(flash_attn))
            run(cmd)
        else:
            print('Skipping flash-attn install for non-vLLM path; keeping system torch stack intact.')
    maybe_install_ptxas_from_wheelhouse(roots)


def install_nvarc_runtime():
    import importlib
    gpu_name, compute_cap = detect_gpu()
    print(f"Detected GPU: {gpu_name or 'unknown'} | compute capability: {compute_cap or 'unknown'}")

    # Set PYTHONPATH to include our local modules and the polyfill
    nvarc_dir = str(Path(__file__).parent.resolve())
    current_pp = os.environ.get('PYTHONPATH', '')
    if nvarc_dir not in current_pp:
        os.environ['PYTHONPATH'] = f"{nvarc_dir}{os.pathsep}{current_pp}" if current_pp else nvarc_dir
    
    # We use a trick: we want the polyfill to run whenever any process starts.
    # While we can't easily use site-packages, we can try to make it an automatic import.
    # For now, we'll rely on it being imported in starter.py and solver.py.

    maybe_uninstall(['tensorflow'])

    needs_pascal_stack = compute_cap.startswith('6.')
    allow_internet = os.environ.get('NVARC_ALLOW_INTERNET_INSTALL', '0') == '1'
    wheelhouse_slug = os.environ.get('NVARC_WHEELHOUSE_DATASET', 'arc2026-nvarc-wheelhouse')
    wheelhouse_root = find_dataset_root(wheelhouse_slug)

    requested_backend = os.environ.get('NVARC_GLOBAL_INFERENCE_BACKEND', 'unsloth').strip().lower()
    use_modern_torch_stack = (not needs_pascal_stack) and (
        requested_backend == 'vllm' or os.environ.get('NVARC_FORCE_MODERN_TORCH_STACK', '0') == '1'
    )
    prefer_utility_runtime = env_truthy('NVARC_PREFER_UNSLOTH_UTILITY_SOURCE', '1')
    utility_runtime_root = None
    utility_runtime_applicable = prefer_utility_runtime and not needs_pascal_stack and not use_modern_torch_stack
    if utility_runtime_applicable:
        utility_runtime_root = find_unsloth_utility_runtime_root()
        if utility_runtime_root is None and require_unsloth_utility_runtime():
            raise FileNotFoundError(missing_unsloth_utility_runtime_message())

    if needs_pascal_stack:
        maybe_uninstall(['flash-attn', 'xformers', 'bitsandbytes', 'torch', 'torchvision', 'torchaudio', 'triton'])
    else:
        uninstall_targets = []
        if use_modern_torch_stack:
            uninstall_targets.extend(['xformers', 'bitsandbytes', 'torch', 'torchvision', 'torchaudio', 'triton'])
        maybe_uninstall(uninstall_targets)

    if utility_runtime_root is not None:
        activate_unsloth_utility_runtime(utility_runtime_root)
        configure_triton_ptxas_path()
    elif wheelhouse_root is not None:
        install_from_wheelhouse(wheelhouse_root, needs_pascal_stack=needs_pascal_stack, allow_internet=allow_internet)
        maybe_install_vllm(wheelhouse_root, needs_pascal_stack=needs_pascal_stack, allow_internet=allow_internet)
    elif allow_internet:
        if needs_pascal_stack:
            print('Installing Pascal-compatible PyTorch runtime for P100 from the internet...')
            run([
                sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--force-reinstall',
                'torch==2.5.1+cu118', 'torchvision==0.20.1+cu118', 'torchaudio==2.5.1+cu118',
                '--index-url', 'https://download.pytorch.org/whl/cu118',
            ])
            run([*pip_install_command(no_deps=False), 'unsloth[cu118-torch251]'])
        else:
            print('Installing standard Unsloth + flash-attn runtime from the internet...')
            run([*pip_install_command(no_deps=False), 'unsloth'])
            run([
                *pip_install_command(no_deps=True),
                'https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/' + FLASH_ATTN_WHEEL,
            ])
            maybe_install_vllm(None, needs_pascal_stack=needs_pascal_stack, allow_internet=allow_internet)
    else:
        raise FileNotFoundError(
            f'NVARC wheelhouse dataset not mounted: {wheelhouse_slug}. Attach the dataset or set NVARC_ALLOW_INTERNET_INSTALL=1.'
        )

    importlib.invalidate_caches()
    import torch
    for i in range(1, 8):
        attr = f'int{i}'
        if not hasattr(torch, attr):
            setattr(torch, attr, torch.int8)
    print('torch:', torch.__version__)
    print('cuda:', torch.version.cuda)
    print('arch list:', torch.cuda.get_arch_list() if torch.cuda.is_available() else [])
    print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')
    print('capability:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
