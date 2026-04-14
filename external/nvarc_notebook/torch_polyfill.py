import sys
import torch

# Polyfill for torchao compatibility on torch < 2.6
# torchao expects sub-byte types that don't exist in older torch versions
for i in range(1, 8):
    attr = f'int{i}'
    if not hasattr(torch, attr):
        setattr(torch, attr, torch.int8)

# Optional: print for debugging in worker logs
# import os
# print(f"[torch-polyfill] Applied torch.int1-7 = torch.int8 patch in process {os.getpid()}", flush=True)
