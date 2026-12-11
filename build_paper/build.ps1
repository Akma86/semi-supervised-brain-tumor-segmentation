<#
.SYNOPSIS
    Build or watch the Typst paper locally into PDF.
.EXAMPLE
    .\build.ps1
    .\build.ps1 -Watch
    .\build.ps1 -Open
#>
param(
    [switch]$Watch,
    [switch]$Open,
    [string]$InputFile = "main.typ",
    [string]$OutputFile = "main.pdf"
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir

try {
    # Ensure winget-installed typst is discoverable even in shells with a stale PATH.
    $typstCmd = Get-Command typst -ErrorAction SilentlyContinue
    if (-not $typstCmd) {
        $wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
        if (Test-Path (Join-Path $wingetLinks "typst.exe")) {
            $env:Path = "$wingetLinks;$env:Path"
        } else {
            throw "Typst CLI tidak ditemukan. Install dengan: winget install --id Typst.Typst"
        }
    }

    $argsList = @()
    $miktexFontDir = Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\fonts\opentype\public\tex-gyre"
    if (Test-Path $miktexFontDir) {
        $argsList += @("--font-path", $miktexFontDir)
    }

    if ($Watch) {
        Write-Host "Watching $InputFile -> $OutputFile (Ctrl+C to stop)..." -ForegroundColor Cyan
        & typst watch @argsList $InputFile $OutputFile
    } else {
        Write-Host "Compiling $InputFile -> $OutputFile..." -ForegroundColor Cyan
        & typst compile @argsList $InputFile $OutputFile
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        $pdf = Get-Item $OutputFile
        Write-Host ("Done: {0} ({1:N0} bytes)" -f $pdf.FullName, $pdf.Length) -ForegroundColor Green
        if ($Open) {
            Start-Process $pdf.FullName
        }
    }
} finally {
    Pop-Location
}
