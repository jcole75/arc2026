"""Guard (10-26): register() must install the REAP capture when ARC2_FNX_REAP_CAPTURE is set.  The c54a3c56 bundle sync silently
dropped this branch and a dots3 capture run recorded nothing.  Needs no vLLM: reap_capture.install is replaced by a stub."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))
calls = []
stub = types.ModuleType("arc2_fnx_plugins.reap_capture")
stub.install = lambda path: calls.append(path)
sys.modules["arc2_fnx_plugins.reap_capture"] = stub
os.environ["ARC2_FNX_REAP_CAPTURE"] = "/tmp/reap_guard"
import arc2_fnx_plugins  # noqa: E402

arc2_fnx_plugins.register()
assert calls == ["/tmp/reap_guard"], calls
print("register installs reap_capture: OK")
