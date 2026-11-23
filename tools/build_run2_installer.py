"""Build _install_run2.py: one file carrying the run-2 files, for the Das Mich folder.

    python tools/build_run2_installer.py <commit>      writes ./_install_run2.py

BASE is the commit holding the Drive copy run 2 was built on; the installer refuses
to replace any file that differs from it.
"""
import base64, hashlib, json, subprocess, zlib, sys
from pathlib import Path
REPO=Path(__file__).resolve().parent.parent; BASE='3a6b548'; HEAD=sys.argv[1]
names=subprocess.run(['git','diff','--name-status',BASE,HEAD],cwd=REPO,capture_output=True,text=True).stdout.split('\n')
files=[]
for line in names:
    if not line.strip(): continue
    parts=line.split('\t'); st=parts[0]; path=parts[-1]
    if path.startswith('run1/'): continue           # the runner moves journal/ there itself
    new=subprocess.run(['git','show',f'{HEAD}:{path}'],cwd=REPO,capture_output=True).stdout
    old=None
    if st=='M':
        old=hashlib.sha256(subprocess.run(['git','show',f'{BASE}:{path}'],cwd=REPO,capture_output=True).stdout).hexdigest()
    files.append({'path':path,'sha256':hashlib.sha256(new).hexdigest(),'old_sha256':old,'data':base64.b64encode(new).decode()})
payload=base64.b64encode(zlib.compress(json.dumps({'files':files}).encode(),9)).decode()
t=(Path(__file__).parent/'run2_installer_template.py').read_text()
commit=subprocess.run(['git','rev-parse','--short',HEAD],cwd=REPO,capture_output=True,text=True).stdout.strip()
out=Path.cwd()/'_install_run2.py'
out.write_text(t.replace('@@PAYLOAD@@',payload).replace('@@COMMIT@@',commit),encoding='utf-8',newline='\n')
print(out, out.stat().st_size, 'bytes,', len(files), 'files:', [f['path'] for f in files])
