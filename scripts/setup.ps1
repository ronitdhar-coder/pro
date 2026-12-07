$ErrorActionPreference = "Stop"

py -3.10 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    python -m pip install --target C:\agrivision-tf 'tensorflow>=2.16,<3'
    if ($LASTEXITCODE -eq 0) {
        $env:PYTHONPATH = "C:\agrivision-tf;$env:PYTHONPATH"
        python -c "import site, pathlib; p=pathlib.Path(site.getsitepackages()[0])/'agrivision-tf.pth'; p.write_text(r'C:\agrivision-tf')"
    }
}
pip install -e .

Write-Host "AgriVision AI environment initialized."
