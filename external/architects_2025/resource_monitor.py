import psutil
import GPUtil
import json
import numpy as np
import matplotlib.pyplot as plt
from time import time, sleep
from threading import Thread


class ResourceMonitor:
    """
    A simple class to monitor RAM, CPU, and GPU usage over time.

    Usage:
    ```python
    monitor = ResourceMonitor(interval=1)
    monitor.start()
    # Do some work
    monitor.stop()
    monitor.plot()
    ```
    """
    def __init__(self, interval=1):
        self.interval = interval
        self.cpu_usage = []
        self.ram_usage = []
        self.gpu_usage = {}
        self.gpu_memory_usage = {}  # New dictionary for GPU memory usage
        self.timestamps = []
        self.running = False

    def start(self):
        self.running = True
        self.thread = Thread(target=self._monitor)
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()

    def _monitor(self):
        start_time = time()
        while self.running:
            self.timestamps.append(time() - start_time)
            self.cpu_usage.append(psutil.cpu_percent())
            self.ram_usage.append(psutil.virtual_memory().percent)
            gpus = GPUtil.getGPUs()
            for gpu in gpus:
                if gpu.id not in self.gpu_usage:
                    self.gpu_usage[gpu.id] = []
                if gpu.id not in self.gpu_memory_usage:  # Initialize GPU memory usage
                    self.gpu_memory_usage[gpu.id] = []
                self.gpu_usage[gpu.id].append(gpu.load * 100)
                self.gpu_memory_usage[gpu.id].append(gpu.memoryUtil * 100)  # Record GPU memory usage
            sleep(self.interval)

    def plot(self):
        plt.figure(figsize=(14, 10))

        # Plot CPU usage
        plt.subplot(4, 1, 1)
        plt.plot(self.timestamps, self.cpu_usage, label="CPU Usage (%)")
        plt.xlabel("Time (s)")
        plt.ylabel("CPU Usage (%)")
        plt.title("CPU Usage Over Time")
        plt.grid(True)

        # Plot RAM usage
        plt.subplot(4, 1, 2)
        plt.plot(self.timestamps, self.ram_usage, label="RAM Usage (%)", color='orange')
        plt.xlabel("Time (s)")
        plt.ylabel("RAM Usage (%)")
        plt.title("RAM Usage Over Time")
        plt.grid(True)

        # Plot GPU usage for each GPU
        plt.subplot(4, 1, 3)
        for gpu_id, usage in self.gpu_usage.items():
            plt.plot(self.timestamps, usage, label=f"GPU {gpu_id} Usage (%) (Mean: {np.mean(usage):.1f}%)")
        plt.xlabel("Time (s)")
        plt.ylabel("GPU Usage (%)")
        plt.title("GPU Usage Over Time")
        plt.legend(loc="upper right")
        plt.grid(True)

        # Plot GPU memory usage for each GPU
        plt.subplot(4, 1, 4)
        for gpu_id, memory_usage in self.gpu_memory_usage.items():
            plt.plot(self.timestamps, memory_usage, label=f"GPU {gpu_id} Memory Usage (%)")
            print(f"Max memory usage for GPU {gpu_id}: {max(memory_usage):.2f}%")
        plt.xlabel("Time (s)")
        plt.ylabel("GPU Memory Usage (%)")
        plt.title("GPU Memory Usage Over Time")
        plt.legend(loc="upper right")
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    def save(self, filepath="resource_usage.json"):
        """
        Save all the recorded data to a json file
        """
        data = {
            "timestamps": self.timestamps,
            "cpu_usage": self.cpu_usage,
            "ram_usage": self.ram_usage,
            "gpu_usage": self.gpu_usage,
            "gpu_memory_usage": self.gpu_memory_usage
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
