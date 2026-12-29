# Start FastAPI backend using the project virtual environment
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\uvicorn.exe" src.api.main:app --host 127.0.0.1 --port 8000 --reload
