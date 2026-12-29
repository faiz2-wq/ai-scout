# Start Streamlit dashboard using the project virtual environment
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\streamlit.exe" run src\ui\app.py --server.port 8501
