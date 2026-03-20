param(
  [int]$OpenCodePort = 4096
)

$ErrorActionPreference = "Stop"

Write-Host "Starting OpenCode headless server on port $OpenCodePort ..."
Start-Process -FilePath "opencode" -ArgumentList @("serve", "--port", "$OpenCodePort") -NoNewWindow

Write-Host "Initializing Ray and running one ingest pass ..."
python -m research_lab.cli ingest --limit 25

Write-Host "Ready. Run: python -m research_lab.cli iterate"
