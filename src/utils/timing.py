import time
from contextlib import contextmanager

@contextmanager
def timer(msg: str):
    t0 = time.time()
    yield
    print(f"[TIMER] {msg}: {time.time()-t0:.2f}s")
