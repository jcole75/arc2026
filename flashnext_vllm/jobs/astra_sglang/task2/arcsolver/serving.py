"""Pinned, offline-only model installation and serving for Kaggle."""
from __future__ import annotations

import glob
import concurrent.futures
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

from .offline_guard import SOURCE
from .serving_patches import (patch_expert_prune, patch_forced_tool_prompt, patch_l4_attention,
                              patch_marlin_ep, patch_mtp_shared_weights)
from .prefetch import Prefetcher, default_window, loader_files, retain, server_rank_pids
from .grids import atomic_json


def one(pattern):
    matches=sorted(glob.glob(str(pattern),recursive=True))
    if not matches:raise FileNotFoundError(f"Required Kaggle input missing: {pattern}")
    return Path(matches[0])


def offline_env(work,extra_path=None):
    guard=work/'offline-guard';guard.mkdir(exist_ok=True)
    (guard/'sitecustomize.py').write_text(SOURCE)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
             UV_OFFLINE='1',UV_PYTHON_DOWNLOADS='never',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
             WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false',USE_TF='0',TRANSFORMERS_NO_TF='1',
             OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONNOUSERSITE='1',
             PYTHONPATH=str(guard)+(os.pathsep+str(extra_path) if extra_path else ''))
    return env


def prefetch_files(paths, work, seconds=600, destination=None):
    """Warm attached-file pages in parallel before random wheel reads.

    Kaggle's input mount can be much slower for cold random accesses than for
    sequential reads. Optional staging gives uv normal local files even when
    the mounted input filesystem does not retain warmed pages.
    """
    paths=list(paths);block=32*1024**2
    chunks=[(path,offset,min(block,path.stat().st_size-offset))
            for path in paths for offset in range(0,path.stat().st_size,block)]
    total=sum(length for _,_,length in chunks)
    if destination is not None:
        destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(destination).free<total+1024**3:
            raise RuntimeError('Insufficient temporary disk space to stage the offline wheels')
        for path in paths:
            with (destination/(path.name+'.part')).open('wb') as handle:
                handle.truncate(path.stat().st_size)
    began=time.monotonic();deadline=began+seconds;local=threading.local()
    print(f'Prefetching {len(paths)} offline wheel files ({total/1e9:.2f} GB)',flush=True)
    def read(chunk):
        if time.monotonic()>=deadline:return 0
        path,offset,left=chunk
        if not hasattr(local,'buffer'):local.buffer=bytearray(4*1024**2)
        buffer=memoryview(local.buffer);done=0
        output=(destination/(path.name+'.part')).open('r+b') if destination is not None else None
        try:
            if output is not None:output.seek(offset)
            with path.open('rb') as handle:
                handle.seek(offset)
                while left and time.monotonic()<deadline:
                    amount=handle.readinto(buffer[:min(len(buffer),left)])
                    if not amount:break
                    if output is not None:output.write(buffer[:amount])
                    done+=amount;left-=amount
        finally:
            if output is not None:output.close()
        return done
    count=0;last=began
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for future in concurrent.futures.as_completed([pool.submit(read,chunk) for chunk in chunks]):
            count+=future.result()
            if time.monotonic()-last>=15:
                print(f'Wheel prefetch {count/1e9:.2f}/{total/1e9:.2f} GB',flush=True);last=time.monotonic()
    result={'files':len(paths),'bytes':count,'total_bytes':total,
            'seconds':time.monotonic()-began,'completed':count==total,
            'staged':destination is not None}
    if destination is not None and result['completed']:
        for path in paths:(destination/(path.name+'.part')).replace(destination/path.name)
    (work/'wheel-prefetch.json').write_text(json.dumps(result,indent=2))
    print(f'Wheel prefetch finished: {count/1e9:.2f} GB in {result["seconds"]:.1f}s',flush=True)
    return result


def install_vllm(cfg,work):
    runtime=Path(cfg.get('runtime_root',f'/tmp/arc-runtime-{os.getpid()}'));runtime.mkdir(parents=True,exist_ok=True)
    site=runtime/'runtime-vllm'
    wh=one(cfg['wheelhouse_glob']).parent
    env=offline_env(work)
    with open(work/'install.log','w') as log:
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--find-links',str(wh),
                        '--requirement',str(wh/'requirements.lock'),'--target',str(site),'--upgrade',
                        '--ignore-installed','--only-binary',':all:','--no-compile','--disable-pip-version-check',
                        '--no-warn-conflicts','-q'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
        wheels=sorted(glob.glob(cfg['overlay_glob'],recursive=True))
        if not wheels:raise FileNotFoundError('Qwen3.8 serving overlay wheels are missing')
        for pat in ('transformers','transformers-*.dist-info','huggingface_hub','huggingface_hub-*.dist-info'):
            for p in site.glob(pat):shutil.rmtree(p) if p.is_dir() else p.unlink()
        subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(site),
                        '--upgrade','--force-reinstall','--no-compile','-q',*wheels],env=env,stdout=log,
                       stderr=subprocess.STDOUT,check=True,timeout=300)
    env=offline_env(work,site)
    env['LIBRARY_PATH']='/usr/local/nvidia/lib64:'+os.environ.get('LIBRARY_PATH','')
    return sys.executable,env


def install_flash(cfg,work):
    wh=one(cfg['flash_wheelhouse_glob']);root=wh.parent
    lock=one(root/'requirements.lock')
    runtime=Path(cfg.get('runtime_root',f'/tmp/arc-runtime-{os.getpid()}'));runtime.mkdir(parents=True,exist_ok=True)
    if cfg.get('stage_wheels',True):
        staged=runtime/'wheel-cache'
        result=prefetch_files(sorted(wh.glob('*.whl')),work,destination=staged)
        if not result['completed']:raise TimeoutError('Offline wheel staging exceeded its time budget')
        wh=staged
    venv=runtime/'runtime-flash';uv=runtime/'uv'
    with zipfile.ZipFile(one(wh/'uv-*.whl')) as z:
        member=next(n for n in z.namelist() if Path(n).name=='uv' and not n.endswith('/'))
        uv.write_bytes(z.read(member))
    uv.chmod(0o755)
    env=offline_env(work);py=venv/'bin/python'
    interpreter=sys.executable if sys.version_info[:2]==(3,12) else shutil.which('python3.12')
    if interpreter is None:
        raise RuntimeError('The attached wheel bundle requires Python 3.12. Use the pinned Kaggle '
                           'Docker image in kernel-metadata.json; the current default image uses Python 3.13.')
    with open(work/'install.log','w') as log:
        subprocess.run([str(uv),'venv','--python',interpreter,str(venv)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
        cmd=[str(uv),'pip','install','--python',str(py),'--no-index','--find-links',str(wh)]
        subprocess.run(cmd+['-r',str(lock)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
        subprocess.run(cmd+['--reinstall','--no-deps',str(one(wh/'sglang-*.whl'))],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    site=one(venv/'lib/python*/site-packages')
    patch_marlin_ep(site, work)
    patch_l4_attention(site, work)
    if cfg.get('speculative_tokens'):
        patch_mtp_shared_weights(site, work)
    if cfg.get('expert_keep'):
        patch_expert_prune(site, work)
    if cfg.get('forced_tool_full_list'):
        patch_forced_tool_prompt(site, work)
    cu=one(venv/'lib/python*/site-packages/nvidia/cu13');lib=cu/'lib'
    if not (cu/'lib64').exists():(cu/'lib64').symlink_to('lib')
    for so in sorted(lib.glob('*.so.*')):
        link=lib/re.sub(r'\.so\..*$','.so',so.name)
        if not link.exists():link.symlink_to(so.name)
    if not (lib/'libcuda.so').exists():
        drivers=[p for d in ('/usr/local/nvidia/lib64','/usr/lib/x86_64-linux-gnu','/usr/local/nvidia/lib')
                 for p in Path(d).glob('libcuda.so*') if p.is_file()]
        if not drivers:raise RuntimeError('CUDA driver library not found')
        (lib/'libcuda.so').symlink_to(drivers[0].resolve())
    env.update(CUDA_HOME=str(cu),CUDACXX=str(cu/'bin/nvcc'),PATH=str(cu/'bin')+':'+str(venv/'bin')+':'+env['PATH'],
               LD_LIBRARY_PATH=str(lib)+':'+env.get('LD_LIBRARY_PATH',''),TORCH_CUDA_ARCH_LIST='8.9',
               SGLANG_NUMA_BIND_V2='false',SGLANG_MM_PREPROCESS_DEVICE='cpu',SGLANG_MAMBA_CONV_DTYPE='bfloat16',
               MAX_JOBS='8',FLASHINFER_NINJA_JOBS='8',FLASHINFER_NVCC_THREADS='2',
               SGLANG_ENABLE_SM120_LOWM_BF16_GEMM='0',SGLANG_SM120_ONLINE_MXFP8='0',
               SGLANG_SM120_LOWM_FP8_WEIGHT='0',SGLANG_SM120_LM_HEAD_FP8='0')
    if cfg.get('thinking_budget'):
        env['SGLANG_MAX_THINK_TOKENS']=str(cfg['thinking_budget'])
    if cfg.get('cuda_launch_blocking'):
        env['CUDA_LAUNCH_BLOCKING']='1'
    env.update({str(k):str(v) for k,v in (cfg.get('server_env') or {}).items()})
    with (work/'attention-check.log').open('w') as log:
        subprocess.run([str(py), '-c',
                        'from sglang.srt.layers.attention.qsa.arc_l4_decode import self_test; '
                        'import sys; self_test(sys.argv[1])', str(work/'attention-check.json')],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    print('L4 FP8 sparse attention passed eager and CUDA graph numerical checks.', flush=True)
    check_script=work/'marlin-check.py'
    shutil.copyfile(Path(__file__).with_name('marlin_check.py'),check_script)
    with (work/'marlin-check.log').open('w') as log:
        subprocess.run([str(py),str(check_script)],cwd=work,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    print('GPTQ expert-parallel masking passed the dense numerical comparison.', flush=True)
    if cfg.get('speculative_tokens'):
        with (work/'marlin-draft-check.log').open('w') as log:
            subprocess.run([str(py),str(check_script),'--compressed-draft'],cwd=work,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        print('INT4 group32 draft experts passed the dense numerical comparison.', flush=True)
    return str(py),env


def expert_keep_map(cfg):
    keep=cfg.get('expert_keep')
    if not keep:return None
    if isinstance(keep,str):keep=json.loads(Path(keep).read_text())
    layers={int(k):sorted(int(e) for e in v) for k,v in keep['layers'].items()}
    counts={len(v) for v in layers.values()}
    if len(counts)!=1:raise ValueError('Every MoE layer must keep the same number of experts')
    count=counts.pop()
    if count%4:raise ValueError('Kept experts must divide evenly across four expert-parallel ranks')
    return {'layers':{str(k):v for k,v in sorted(layers.items())},'num_experts':count,
            'original_experts':keep.get('original_experts',512)}


def pruned_model_view(model,keep,runtime,work):
    """Symlink the checkpoint with a config that declares the kept expert count.

    Weights are not copied or modified on disk; the hash-checked loader hook
    drops unlisted experts, renumbers kept ones and keeps their router rows.
    """
    model,runtime,work=Path(model),Path(runtime),Path(work)
    digest=hashlib.sha256(json.dumps(keep,sort_keys=True).encode()).hexdigest()[:16]
    view=runtime/f'model-view-{digest}';view.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((model/'config.json').read_text())
    text=cfg.get('text_config',cfg)
    if text.get('num_experts')!=keep['original_experts']:
        raise ValueError('Checkpoint expert count differs from the keep map')
    text['num_experts']=keep['num_experts']
    if text.get('num_experts_per_tok',0)>keep['num_experts']:
        raise ValueError('Too few experts kept for the router top-k')
    for item in model.iterdir():
        if item.name=='config.json':continue
        link=view/item.name
        if not link.exists() and not link.is_symlink():link.symlink_to(item.resolve())
    (view/'config.json').write_text(json.dumps(cfg,indent=2))
    keep_path=view.parent/f'expert-keep-{digest}.json'
    keep_path.write_text(json.dumps(keep))
    (work/'expert-keep.json').write_text(json.dumps(keep))
    return view,keep_path


def commands(cfg,work,python,env):
    model=one(cfg['model_glob']).parent
    env=dict(env,**{str(k):str(v) for k,v in (cfg.get('server_env') or {}).items()})
    keep=expert_keep_map(cfg) if cfg['profile']=='flash' else None
    if keep:
        runtime=Path(cfg.get('runtime_root',f'/tmp/arc-runtime-{os.getpid()}'))
        model,keep_path=pruned_model_view(model,keep,runtime,work)
        env=dict(env,ARC_EXPERT_KEEP=str(keep_path))
    if cfg['profile']=='27b':
        replicas=cfg.get('replicas',2);tp=4//replicas
        for i in range(replicas):
            port=8000+i
            e=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,range(i*tp,(i+1)*tp))))
            cmd=[python,'-m','vllm.entrypoints.openai.api_server','--model',str(model),
                 '--served-model-name','arc-model','--host','127.0.0.1','--port',str(port),
                 '--tensor-parallel-size',str(tp),'--enable-auto-tool-choice','--tool-call-parser','qwen3_coder',
                 '--reasoning-parser','qwen3','--reasoning-config','{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}',
                 '--generation-config','vllm','--enable-prefix-caching','--kv-cache-dtype','fp8',
                 '--max-model-len',str(cfg.get('max_model_len',32768)),
                 '--gpu-memory-utilization',str(cfg.get('memory_fraction',0.92)),
                 '--max-num-seqs',str(cfg.get('max_num_seqs',12)),'--language-model-only']
            if cfg.get('speculative_tokens'):
                cmd+=['--speculative-config',json.dumps({'method':'qwen3_5_mtp','num_speculative_tokens':cfg['speculative_tokens']})]
            yield cmd,e,port
    else:
        n=cfg.get('max_num_seqs',16)
        cmd=[python,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','arc-model',
             '--host','127.0.0.1','--port','8000','--tensor-parallel-size','4','--ep-size','4','--dtype','bfloat16',
             '--quantization','auto-round','--ple-offload-embedding','--kv-cache-dtype','fp8_e4m3',
             '--mem-fraction-static',str(cfg.get('memory_fraction',0.92)),
             '--context-length',str(cfg.get('max_model_len',65536)),'--page-size','64',
             '--max-running-requests',str(n),
             '--chunked-prefill-size',str(cfg.get('chunked_prefill_size',1024)),
             '--max-prefill-tokens',str(cfg.get('max_prefill_tokens',2048)),
             '--cuda-graph-max-bs-decode',str(n),'--cuda-graph-bs-decode',*map(str,sorted(b for b in {1,2,4,8,12,n} if b<=n)),
             '--mamba-ssm-dtype','bfloat16','--max-mamba-cache-size',str(cfg.get('mamba_cache',64)),
             '--mamba-radix-cache-strategy','extra_buffer','--mamba-track-interval','64',
             '--mamba-backend','triton','--linear-attn-decode-backend','triton','--linear-attn-prefill-backend','triton',
             '--reasoning-parser','qwen3','--tool-call-parser','qwen3_coder','--watchdog-timeout','1200',
             '--model-loader-extra-config','{"enable_multithread_load":false}',
             '--enable-metrics']
        if cfg.get('drop_cache_after_load',True):cmd+=['--weight-loader-drop-cache-after-load']
        if cfg.get('expert_distribution_record'):
            cmd+=['--expert-distribution-recorder-mode','stat',
                  '--expert-distribution-recorder-buffer-size',str(cfg.get('expert_distribution_buffer',2000))]
        if cfg.get('language_model_only'):
            if cfg.get('vision'):
                raise ValueError('A language-model-only server cannot accept puzzle images')
            # Qwen4Exp implements this checkpoint setting directly. The pinned
            # CLI's similarly named flag has an unrelated architecture allowlist.
            # Applying the documented config override also sets is_lm_only before
            # the model's multimodal and rotary-position metadata are computed.
            # Multimodal mode disables prefill graphs automatically. Keep the
            # same eager-prefill path in text mode: the many captured shapes
            # otherwise consume the limited L4 activation reserve at startup.
            cmd+=['--json-model-override-args','{"language_model_only":true}',
                  '--disable-prefill-cuda-graph']
        if cfg.get('thinking_budget'):cmd+=['--enable-strict-thinking']
        if cfg.get('prefetch_checkpoints'):cmd+=['--weight-loader-prefetch-checkpoints']
        if cfg.get('speculative_tokens'):
            from .draft import prepare_draft
            source=one(cfg['draft_model_glob']).parent
            runtime=Path(cfg.get('runtime_root',f'/tmp/arc-runtime-{os.getpid()}'))
            draft=prepare_draft(one(cfg['model_glob']).parent,source,runtime,work)
            steps=int(cfg['speculative_tokens'])
            cmd+=['--speculative-algorithm','NEXTN','--speculative-num-steps',str(steps),
                  '--speculative-eagle-topk','1','--speculative-num-draft-tokens',str(steps+1),
                  '--speculative-draft-model-path',str(draft),
                  '--speculative-draft-model-quantization','compressed-tensors',
                  '--speculative-moe-runner-backend','auto',
                  '--speculative-draft-kv-cache-dtype','fp8_e4m3',
                  '--speculative-accept-threshold-single','1.0',
                  '--speculative-accept-threshold-acc','1.0',
                  '--gdn-mtp-cache-mode','none']
        cmd+=[str(x) for x in cfg.get('extra_server_args',[])]
        yield cmd,env,8000


class ServerGroup(list):
    """Own only this notebook's servers and serialize crash recovery.

    Restarts are bounded by the notebook deadline, not by the failed request's
    own time limit: a reload can take longer than one model turn. Each
    completed restart increments `generation`, which clients use to retry the
    interrupted turn with a fresh time limit.
    """
    def __init__(self, specs, work, deadline, max_restarts=2, startup_seconds=1500,
                 min_restart_seconds=600, prefetch=None, gpu_release_seconds=180):
        super().__init__()
        self.specs = specs
        self.work = Path(work)
        self.deadline = deadline
        self.max_restarts = max_restarts
        self.startup_seconds = startup_seconds
        self.min_restart_seconds = min_restart_seconds
        self.prefetch = prefetch
        self.gpu_release_seconds = gpu_release_seconds
        self.prefetcher = None
        self.restarts = []
        self.generation = 0
        self.lock = threading.Lock()
        self.known = {}
        self.watch = None

    def track(self):
        """Remember every descendant so an orphaned worker can still be stopped."""
        try:
            import psutil
        except ImportError:
            return
        for proc, _, _ in list(self):
            try:
                root = psutil.Process(proc.pid)
                for child in [root] + root.children(recursive=True):
                    self.known.setdefault(child.pid, child.create_time())
            except Exception:
                pass

    def watcher(self):
        while True:
            self.track()
            time.sleep(10)

    @contextmanager
    def request_lock(self, request_deadline):
        remaining = self.deadline - time.time()
        if remaining <= 0 or not self.lock.acquire(timeout=remaining):
            raise TimeoutError('Notebook deadline reached while another client reloads the server')
        try:
            yield
        finally:
            self.lock.release()

    def launch(self, deadline):
        ready = set()
        t0 = time.time()
        if self.prefetch is not None:
            if self.prefetcher is not None:
                self.prefetcher.stop()
            self.prefetcher = self.prefetch(self, f'prefetch-{len(self.restarts)}.json')
        try:
            for i, (cmd, env, port) in enumerate(self.specs):
                log = self.work / f'server-{i}.log'
                with log.open('a' if self.restarts else 'w') as handle:
                    if self.restarts:
                        handle.write(f'\nARC server restart {len(self.restarts)} at {time.time()}\n')
                        handle.flush()
                    proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
                self.append((proc, port, log))
            if self.watch is None:
                self.watch = threading.Thread(target=self.watcher, daemon=True)
                self.watch.start()
            timeout = min(deadline, time.time() + self.startup_seconds)
            while len(ready) < len(self) and time.time() < timeout:
                self.track()
                for proc, port, log in self:
                    if port in ready:
                        continue
                    if proc.poll() is not None:
                        raise RuntimeError(f'Server {port} exited with {proc.returncode}. See {log}')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2):
                            pass
                        ready.add(port)
                    except Exception:
                        pass
                if len(ready) < len(self):
                    time.sleep(min(2, max(0, timeout - time.time())))
            if len(ready) < len(self):
                raise TimeoutError('Server startup deadline reached')
            self.track()
            if self.prefetcher is not None:
                try:
                    self.retainer = retain(self.prefetcher.files, self.work)
                except Exception:
                    self.retainer = None
            atomic_json(self.work / f'server-launch-{len(self.restarts)}.json',
                        {'seconds': time.time() - t0, 'generation': self.generation})
        except BaseException:
            stop(self)
            self.clear()
            raise

    def alive(self):
        return bool(self) and all(proc.poll() is None for proc, _, _ in self)

    def recover(self, base_url, request_deadline, failed=False):
        """Keep a failed HTTP turn's context while replacing a dead GPU server.

        Returns the server generation. A healthy server is never restarted for
        an ordinary request failure. Installation and numerical checks are
        reused; weights and caches are loaded into fresh processes.
        """
        seen = self.generation
        with self.request_lock(request_deadline):
            if self.generation != seen:
                return self.generation
            alive = self.alive()
            if alive and not failed:
                return self.generation
            if alive:
                # /v1/models does not wait behind GPU inference. Allow a brief
                # control-plane interruption before declaring the server lost.
                for _ in range(3):
                    if self.deadline - time.time() <= 0:
                        raise TimeoutError('Notebook deadline reached during server health check')
                    try:
                        with urllib.request.urlopen(base_url + '/models', timeout=5):
                            return self.generation
                    except Exception:
                        if not self.alive():
                            break
                        time.sleep(2)
            if len(self.restarts) >= self.max_restarts:
                raise RuntimeError('Native server restart limit reached')
            if self.deadline - time.time() < self.min_restart_seconds:
                raise TimeoutError('Too little notebook time remains to reload the model')
            entry = {'number': len(self.restarts) + 1, 'start_epoch': time.time(), 'status': 'restarting'}
            self.restarts.append(entry)
            atomic_json(self.work / 'server-restarts.json', self.restarts)
            print(f'Native server recovery {entry["number"]}: reloading saved serving commands.', flush=True)
            stop(self)
            self.clear()
            if self.gpu_release_seconds:
                wait_for_gpu_release(self.work, self.gpu_release_seconds)
            try:
                self.launch(self.deadline - 60)
                entry['status'] = 'ready'
                self.generation += 1
            except BaseException as error:
                entry.update(status='failed', error_type=type(error).__name__, error=str(error)[:500])
                raise
            finally:
                entry['seconds'] = time.time() - entry['start_epoch']
                atomic_json(self.work / 'server-restarts.json', self.restarts)
            return self.generation


def wait_for_gpu_release(work, seconds=180, limit_mib=2048):
    """A crashed engine can release device memory a little after it exits."""
    end = time.time() + seconds
    used = None
    while time.time() < end:
        try:
            out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                          text=True, timeout=20)
            used = [int(x) for x in out.split()]
            if used and max(used) < limit_mib:
                return used
        except Exception:
            pass
        time.sleep(3)
    print(f'GPU memory still in use before restart: {used}', flush=True)
    return used


def make_prefetch(cfg, work):
    """Factory for one coordinated page-cache warm-up per server launch."""
    if not cfg.get('prefetch_pages') or cfg['profile'] != 'flash':
        return None
    model = one(cfg['model_glob']).parent
    groups = [loader_files(model)]
    if cfg.get('speculative_tokens'):
        groups.append(loader_files(one(cfg['draft_model_glob']).parent))
    pinned = int(cfg.get('prefetch_pinned_gb', 104) * 1e9)
    def factory(group, log_name):
        window = cfg.get('prefetch_window_gb')
        window = int(window * 1e9) if window else default_window(pinned, int(cfg.get('prefetch_reserve_gb', 24) * 1e9))
        if log_name not in ('prefetch-0.json', 'prefetch-setup.json'):
            # Crash reload: the retained device-weight shards (~76 GB, read
            # twice, so on the kernel's active list) stay cached. A large
            # read-ahead would then be evicted before the ranks reach it, and
            # the PLE shards would be read from the input mount twice.
            window = min(window, int(cfg.get('prefetch_restart_window_gb', 12) * 1e9))
        prefetcher = Prefetcher(groups, work, streams=cfg.get('prefetch_streams', 64), window_bytes=window,
                                reserve_bytes=int(cfg.get('prefetch_reserve_gb', 24) * 1e9),
                                rank_pids=(lambda: server_rank_pids(group)) if group is not None else None,
                                log_name=log_name)
        prefetcher.start()
        return prefetcher
    return factory


def start(cfg,work,deadline,installed=None):
    if cfg['profile']=='flash':
        # The pinned extra_buffer + overlap scheduler reserves five recurrent
        # states per request. A smaller pool silently lowers max_running_requests.
        required_states=5*cfg.get('max_num_seqs',16)
        if cfg.get('mamba_cache',64)<required_states:
            raise ValueError(f'Requested concurrency needs at least {required_states} Mamba states')
    t=time.monotonic()
    prefetch=make_prefetch(cfg,work)
    # Warm the first part of the checkpoint while wheels install and the
    # numerical checks run; the launch-time warmer then follows the ranks.
    if installed is not None:
        # Reuse an environment and numerical checks from this same process.
        python,env=installed
        site=one(Path(python).parents[1]/'lib/python*/site-packages')
        if cfg.get('expert_keep'):patch_expert_prune(site,work)
        if cfg.get('forced_tool_full_list'):patch_forced_tool_prompt(site,work)
    else:
        early=prefetch(None,'prefetch-setup.json') if prefetch else None
        python,env=install_vllm(cfg,work) if cfg['profile']=='27b' else install_flash(cfg,work)
        if early is not None:
            early.stop()
    procs=ServerGroup(list(commands(cfg,work,python,env)),work,deadline,
                      max_restarts=cfg.get('max_server_restarts',2),
                      startup_seconds=cfg.get('startup_seconds',1500),
                      min_restart_seconds=cfg.get('min_restart_seconds',600),
                      prefetch=prefetch,gpu_release_seconds=cfg.get('gpu_release_seconds',180))
    # Keep the supervisor's process group so its hard timeout kills all workers.
    procs.launch(deadline)
    print(f'Serving ready in {time.monotonic()-t:.1f}s, {len(procs)} replica(s)',flush=True)
    return procs,[f'http://127.0.0.1:{p}/v1' for _,p,_ in procs]


def stop(procs):
    # psutil is part of the pinned Kaggle base environment. Snapshot children
    # before terminating the parent to avoid orphaned engine processes.
    try:import psutil
    except ImportError:psutil=None
    for proc,_,_ in procs:
        children=[]
        if psutil and proc.poll() is None:
            try:children=psutil.Process(proc.pid).children(recursive=True)
            except psutil.Error:pass
        if proc.poll() is None:proc.terminate()
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
        for child in children:
            try:child.kill()
            except (ProcessLookupError,psutil.Error):pass
    # Workers whose parent already died are no longer its children.
    known=getattr(procs,'known',None)
    if psutil and known:
        for pid,created in list(known.items()):
            try:
                child=psutil.Process(pid)
                if abs(child.create_time()-created)<1e-3 and pid!=os.getpid():child.kill()
            except (psutil.Error,ProcessLookupError):pass
        known.clear()
