from datetime import datetime
import os, re

def slugify(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r'[^a-z0-9_\-]+', '_', name)
    return name

def make_run_dir(run_name: str, base: str = 'results') -> str:
    slug = slugify(run_name) if run_name else 'run'
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base, f"{slug}_{ts}")
    for sub in ['inputs','candidates','solver','results','figures']:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir
