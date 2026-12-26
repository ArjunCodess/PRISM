# Rebuild every manuscript version with an existing TeX installation: the extended paper and
# supplement, the workshop and conference versions, and the anonymised TMLR-format build.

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
    # Float placement can change reference page numbers on the second pass of a fresh build.
    foreach ($pass in 1, 2, 3) {
        Write-Host "pdflatex supplement (pass $pass)"
        & pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
        if ($LASTEXITCODE -ne 0) { throw "supplement pdflatex failed (pass $pass)" }
    }
    Write-Host "Wrote $(Join-Path $paper 'supplement.pdf')"
}

# Workshop, conference and TMLR versions: pdflatex + bibtex + two passes each.
foreach ($name in "workshop4", "conference", "tmlr") {
    if (-not (Test-Path (Join-Path $paper "$name.tex"))) { throw "paper/$name.tex is missing" }
    if ($name -eq "conference" -and -not (Test-Path (Join-Path $paper "IAAConference.sty"))) {
        Write-Host ("Skipping conference.tex: paper/IAAConference.sty is not in the repository " +
            "(no stated licence). The README says where to get it. Keeping the tracked conference.pdf.")
        continue
    }
    if ($name -eq "workshop4" -and -not (Test-Path (Join-Path $paper "iclr2027_conference.sty"))) {
        Write-Host "Skipping workshop4.tex: install the official ICLR 2027 template kit (see README). Keeping the tracked workshop4.pdf."
        continue
    }
    Write-Host "pdflatex $name"
    & pdflatex -interaction=nonstopmode -halt-on-error "$name.tex"
    if ($LASTEXITCODE -ne 0) { throw "$name pdflatex failed. See paper/$name.log." }
    & bibtex $name
    if ($LASTEXITCODE -ne 0) { throw "$name bibtex failed. See paper/$name.blg." }
    foreach ($pass in 1, 2, 3) {
        & pdflatex -interaction=nonstopmode -halt-on-error "$name.tex"
        if ($LASTEXITCODE -ne 0) { throw "$name pdflatex failed. See paper/$name.log." }
    }
    Write-Host "Wrote $(Join-Path $paper "$name.pdf")"
}

# Record source, figure and PDF hashes. This step fails on layout or reference warnings.
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv/Scripts/python.exe"
if (-not (Test-Path $python)) { $python = "python" }
& $python (Join-Path $PSScriptRoot "write_build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Paper compiled, but paper/build_manifest.json was not refreshed." }
