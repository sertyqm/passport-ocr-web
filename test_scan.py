import httpx
import json
import glob
import os
import sys

try:
    tmp_files = glob.glob(os.getenv('TEMP') + '/passport_scan_*.png')
    img = max(tmp_files, key=os.path.getctime)
    print(f"Testing with: {img}")
    with open(img, 'rb') as f:
        res = httpx.post('http://localhost:8000/api/scan', files={'file': f}, timeout=120.0)
    print(json.dumps(res.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")
