$ErrorActionPreference = "Stop"

python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\prerequisites\python-requirements.txt

ollama pull qwen2-math:7b

Write-Host "Prerequisites installed. Start Ollama with: ollama serve"
