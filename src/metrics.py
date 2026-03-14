import time
import psutil

try:
    import GPUtil
except ImportError:
    GPUtil = None

class FPSCounter:
    def __init__(self, window=30):
        self.times = []
        self.window = window

    def update(self):
        now = time.time()
        self.times.append(now)
        if len(self.times) > self.window:
            self.times.pop(0)

    def get(self):
        if len(self.times) < 2:
            return 0.0
        return (len(self.times)-1)/(self.times[-1]-self.times[0])

def get_system_usage():
    cpu = psutil.cpu_percent()
    gpu = 0
    if GPUtil:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0].load * 100
    return cpu, gpu
