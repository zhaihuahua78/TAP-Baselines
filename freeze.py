"""Rebuild the experiment manifest only when preparing a new run version."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == '__main__':
    files = [ROOT / f for f in ('run.py','protocol.py','requirements.txt','splits.json')]
    for f in (ROOT/'src').rglob('*'):
        if not f.is_file() or set(f.parts) & {'caches','cache','outputs','shots','__pycache__'}:
            continue
        if f.suffix in ('.py','.yaml','.json','.gz') or f.name == 'LICENSE':
            files.append(f)
    manifest = {}
    for f in sorted(files):
        if f.suffix == '.py':
            ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
        manifest[f.relative_to(ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8',newline='\n')
    print(len(files),'files')
