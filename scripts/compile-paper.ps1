# Rebuild the main manuscript and supplement using an existing TeX installation.
# The revised manuscript embeds its bibliography; archived sources remain separate.

$ErrorActionPreference = "Stop"
$paper = Join-Path (Split-Path $PSScriptRoot -Parent) "paper"
Set-Location $paper

function Invoke-PdfLaTeX {
    param([string]$Pass)
    Write-Host "pdflatex ($Pass)"
    & pdflatex -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex failed ($Pass). See paper/main.log."
    }
}

function Invoke-PdfLaTeXBibTeX {
    Invoke-PdfLaTeX "1/3"
    $source = Get-Content -LiteralPath (Join-Path $paper "main.tex") -Raw
    if ($source -match '\\bibliography\{' -and (Get-Command bibtex -ErrorAction SilentlyContinue)) {
        Write-Host "bibtex"
        & bibtex main
        if ($LASTEXITCODE -ne 0) { throw "bibtex failed. See paper/main.blg." }
    }
    Invoke-PdfLaTeX "2/3"
    Invoke-PdfLaTeX "3/3"
}

$perlOk = [bool](Get-Command perl -ErrorAction SilentlyContinue)
$latexmkOk = [bool](Get-Command latexmk -ErrorAction SilentlyContinue)
$pdflatexOk = [bool](Get-Command pdflatex -ErrorAction SilentlyContinue)

if ($latexmkOk -and $perlOk) {
    # -g rebuilds even when no input changed, so the PDF is never older than its inputs.
    Write-Host "latexmk -g -pdf"
    & latexmk -g -pdf -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "latexmk failed. See paper/main.log."
    }
} elseif ($pdflatexOk) {
    if ($latexmkOk -and -not $perlOk) {
        Write-Host "latexmk needs perl; using pdflatex + bibtex"
    }
    Invoke-PdfLaTeXBibTeX
} else {
    throw "Neither latexmk nor pdflatex is on PATH. Install a TeX distribution (MiKTeX or TeX Live), then rerun scripts/compile-paper.ps1."
}

$pdf = Join-Path $paper "main.pdf"
if (-not (Test-Path $pdf)) {
    throw "Compile finished but paper/main.pdf is missing."
}
Write-Host "Wrote $pdf"

if (Test-Path (Join-Path $paper "supplement.tex")) {
    Write-Host "pdflatex supplement"
    & pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
    if ($LASTEXITCODE -ne 0) { throw "supplement pdflatex failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
    if ($LASTEXITCODE -ne 0) { throw "supplement pdflatex failed" }
    Write-Host "Wrote $(Join-Path $paper 'supplement.pdf')"
}

# Four-page workshop version: same bibliography, so pdflatex + bibtex + two passes.
if (Test-Path (Join-Path $paper "workshop4.tex")) {
    Write-Host "pdflatex workshop4"
    & pdflatex -interaction=nonstopmode -halt-on-error workshop4.tex
    if ($LASTEXITCODE -ne 0) { throw "workshop4 pdflatex failed" }
    & bibtex workshop4
    if ($LASTEXITCODE -ne 0) { throw "workshop4 bibtex failed. See paper/workshop4.blg." }
    & pdflatex -interaction=nonstopmode -halt-on-error workshop4.tex
    if ($LASTEXITCODE -ne 0) { throw "workshop4 pdflatex failed" }
    & pdflatex -interaction=nonstopmode -halt-on-error workshop4.tex
    if ($LASTEXITCODE -ne 0) { throw "workshop4 pdflatex failed" }
    Write-Host "Wrote $(Join-Path $paper 'workshop4.pdf')"
}

# Record source, figure and PDF hashes. This step fails on layout or reference warnings.
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv/Scripts/python.exe"
if (-not (Test-Path $python)) { $python = "python" }
& $python (Join-Path $PSScriptRoot "write_build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Paper compiled, but paper/build_manifest.json was not refreshed." }
