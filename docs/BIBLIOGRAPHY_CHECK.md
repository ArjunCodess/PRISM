# Bibliography check

Checked 22 December 2026 against HEAD `4910f23`. No `.bib` or `.tex` file was edited; the corrections below are proposals for the paper owner.

**Method.** Each entry was looked up by title, authors, venue and year. DOIs were resolved through the Crossref API (`api.crossref.org/works/<doi>`), the DataCite API for the Zenodo DOI, and `doi.org`. Where a primary page was readable (the ESA report PDF, the AMOS PDF, the NTRS record, the CCSDS page, the PMLR page) it was used. A web search result is named as such wherever it is the only source. Springer's article page could not be fetched (login redirect), so the Springer-hosted entry is checked through Crossref.

**Status key.** VERIFIED: the entry exists and every field written in the file matches. MISMATCH: the work exists but at least one written field is wrong. UNVERIFIABLE: no source found. There are no UNVERIFIABLE entries.

## Files and what cites what

| File | Bibliography | Entries |
|---|---|---|
| `paper/main.tex` | embedded `thebibliography` (lines 253–266) | 12 (`uriot`, `data`, `currie`, `tobin`, `cragg`, `lambert`, `torgo`, `spo`, `lei`, `mondrian`, `barber`, `alfano`); all 12 are cited in the text |
| `paper/references.bib` | BibTeX, 10 entries | `paper/main.tex` does not use it; `paper/supplement.tex` loads `\bibliography{references}` but has no `\cite` or `\nocite`, so none of the 10 are cited there |
| `submissions/fmts_2026/references.bib` | BibTeX, 10 entries | byte-identical to `paper/references.bib`. `submissions/fmts_2026/main.tex` cites only `ccsdsCdm`, `esaKelvins`, `uriot2021`, `lei2018` |
| other `paper/*.tex` | none | no bibliography |

`stauch2026`, `hejduk2016`, `boley2021`, `duncan2014`, `alfano2003` and `esaSerr2024` are never cited. They are harmless to BibTeX but are in the file, and one of them (`hejduk2016`) is wrong.

## Summary

| Result | Count | Entries |
|---|---|---|
| VERIFIED | 15 | `uriot2021`, `alfano2003` (secondary sources only), `duncan2014`, `lei2018`, `boley2021`, `esaSerr2024`, `ccsdsCdm`; in `main.tex`: `currie`, `tobin`, `cragg`, `torgo`, `spo`, `mondrian`, `barber`, `alfano` |
| MISMATCH | 4 | `hejduk2016` (authors, year), `stauch2026` (authors), `esaKelvins` (author field), `lambert` in `main.tex` (DOI) |
| UNVERIFIABLE | 0 | none |

That is 19 distinct works. The two lists share three (Uriot et al., the Zenodo dataset, Lei et al.), so the 22 entries (10 in the `.bib`, 12 in `main.tex`) reduce to 19. Alfano appears as two different works: the 2003 conference paper in the `.bib` and the 2005 journal article in `main.tex`.

## Entries in `paper/references.bib` (also `submissions/fmts_2026/references.bib`)

### `uriot2021` — VERIFIED (cited)
Uriot et al., "Spacecraft collision avoidance challenge: Design and results of a machine learning competition", *Astrodynamics* 6(2):121–140, 2022, DOI 10.1007/s42064-021-0101-5. Crossref returns the same title, journal, volume, pages and the same 10 authors in the same order (Uriot, Izzo, Simões, Abay, Einecke, Rebhan, Martinez-Heras, Letizia, Siminski, Merz). The article was first published online 7 April 2021, which explains the key's `2021`. The arXiv number 2008.03069 is confirmed by the arXiv listing. Optional: add `number = {2}`.

### `esaKelvins` — MISMATCH (author field; cited)
"Collision Avoidance Challenge dataset", Zenodo, 2021, DOI 10.5281/zenodo.4463683. The record exists (version 1, 25 January 2021, title as written). DataCite lists six individual creators, not a corporate author: Thomas Uriot, Dario Izzo, Jose Martinez-Heras, Francesca Letizia, Jan Siminski, Klaus Merz (Uriot and Izzo are affiliated with "ESA – Advanced Concepts Team"). The bib file gives `{ESA Advanced Concepts Team} and {Space Debris Office}`. A web search snippet describes the Zenodo page as listing the two ESA teams as creators; I could not open the Zenodo page itself (the API refused the request), so the DataCite record is the evidence used. `paper/main.tex` already writes "T. Uriot et al." for this record, so the two files disagree with each other.

Proposed correction:
```bibtex
author = {Uriot, Thomas and Izzo, Dario and Martinez-Heras, Jose and Letizia, Francesca and Siminski, Jan and Merz, Klaus},
```
(or keep the corporate author deliberately and say so; the point is that the two bibliographies should agree).

### `alfano2003` — VERIFIED, secondary sources only (not cited)
S. Alfano, "Relating Position Uncertainty to Maximum Conjunction Probability", AAS 03-548, AAS/AIAA Astrodynamics Specialist Conference, Big Sky, Montana, August 2003. This conference-paper record appears only in a patent's reference list (US 7,383,153) found by web search, which gives the same title, number, conference and date. I did not open a primary copy. The journal version (below, `alfano` in `main.tex`) is verified by Crossref. Not cited anywhere; `main.tex` cites the journal version.

### `duncan2014` — VERIFIED (not cited)
The AMOS 2014 PDF (`amostech.com/TechnicalPapers/2014/Conjunction_Assessment/DUNCAN.pdf`) is titled "Collision Probability Forecasting using a Monte Carlo Simulation" with authors Matthew Duncan, Joshua Wysack, Joseph Frisbee (as printed). Title, authors, venue (AMOS conference) and year agree with the entry. The conference was held in Maui, September 2014.

### `stauch2026` — MISMATCH (authors; not cited)
Title, journal, volume 73, article number 19, 2026 and DOI 10.1007/s40295-025-00549-9 all match Crossref, which gives issue 2 and publication 24 February 2026. The author list is wrong. Crossref lists nine authors in this order: Timothy Olson, Clarice Reid, Jason Stauch, Conner Grey, Jordan Murphy, Adam Barton, Pablo Minguijon-Pallas, Dylan Kesler, Belinda Marchand. The bib file has six, starts with Stauch, and omits Murphy, Barton and Minguijon-Pallas. The middle initials in the bib (`Dylan C.`, `Belinda G.`) are not in the Crossref record and were not confirmed.

Proposed correction:
```bibtex
author = {Olson, Timothy and Reid, Clarice and Stauch, Jason and Grey, Conner and Murphy, Jordan and Barton, Adam and Minguijon-Pallas, Pablo and Kesler, Dylan and Marchand, Belinda},
number = {2},
```
(restore middle initials only if the publisher's page shows them). The key `stauch2026` could become `olson2026`; nothing cites it.

### `hejduk2016` — MISMATCH (authors, year; not cited)
The title "Satellite Conjunction Assessment Risk Analysis for 'Dilution Region' Events: Issues and Operational Approaches" is real, but the entry's authors, year and venue name are wrong. NASA NTRS (record 20220004118) lists the authors as M. D. Hejduk, D. E. Snow and L. K. Newman, and the venue as the Space Traffic Management Conference 2019, Austin, Texas, 26 February 2019. The Embry-Riddle proceedings page for the talk (Hejduk, Astrorum Consulting) is dated the same day, under the slightly different title "CA Risk Assessment for 'Dilution Region' Events: Issues and Operational Approaches". No source found lists Lauren C. Johnson on this paper. A search result also pointed to a separate 2016 AMOS paper by Hejduk and Johnson on a different topic ("Operational Implementation of a Pc Uncertainty Construct…"); that was a search-result claim and was not opened, so do not cite it without checking.

Proposed correction (re-keyed to the real year; nothing cites the old key):
```bibtex
@inproceedings{hejduk2019,
  author    = {Hejduk, M. D. and Snow, D. E. and Newman, L. K.},
  title     = {Satellite Conjunction Assessment Risk Analysis for ``Dilution Region'' Events: Issues and Operational Approaches},
  booktitle = {Space Traffic Management Conference},
  address   = {Austin, TX},
  year      = {2019}
}
```
NTRS prints the authors as "M D Hejduk", "D Snow" and "L K Newman", and a search result gives "D.E. Snow". Only initials are proposed because no page I read gave the co-authors' full first names, and Snow's middle initial comes from a search result alone. The Embry-Riddle page gives "Matthew D. Hejduk" for the first author.

### `lei2018` — VERIFIED (cited)
Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, "Distribution-Free Predictive Inference for Regression", *JASA* 113(523):1094–1111, 2018, DOI 10.1080/01621459.2017.1307116. Crossref matches in every field.

### `boley2021` — VERIFIED (not cited)
Boley and Byers, *Scientific Reports* 11, article 10642, 2021, DOI 10.1038/s41598-021-89909-7. Crossref matches title, authors, journal, volume and article number.

### `esaSerr2024` — VERIFIED (not cited)
The July 2024 report PDF (`sdo.esoc.esa.int/publications/Space_Environment_Report_I8R0_20240719.pdf`) is titled "ESA's Annual Space Environment Report", prepared by the ESA Space Debris Office, reference GEN-DB-LOG-00288-OPS-SD, issue 8.0, 19 July 2024, status Final. Every field in the entry matches. The reference number is shared by later editions, so the issue and date would pin the 2024 one: optional `note = {Issue 8.0, 19 July 2024}`.

### `ccsdsCdm` — VERIFIED (cited)
CCSDS 508.0-B-1, *Conjunction Data Message*, Blue Book Issue 1, June 2013 (`ccsds.org/publications/bluebooks/entry/3064/`). The published page says the current file includes technical corrigenda through no. 2 (October 2021); the entry's 2013 year is the issue date and is correct. Optional: add `month = jun` and `organization`.

## Entries in `paper/main.tex` (`thebibliography`)

| Key | Status | Notes |
|---|---|---|
| `uriot` | VERIFIED | Same as `uriot2021`. |
| `data` | VERIFIED | Same record as `esaKelvins`; "T. Uriot et al." agrees with DataCite. |
| `currie` | VERIFIED | Crossref: *Analytical Chemistry* 40(3):586–593, March 1968, title "Limits for qualitative detection and quantitative determination. Application to radiochemistry"; the DOI resolves at doi.org. |
| `tobin` | VERIFIED | Crossref: *Econometrica* 26(1):24–36, January 1958, DOI 10.2307/1907382. |
| `cragg` | VERIFIED | Crossref: *Econometrica* 39(5):829–844, September 1971, DOI 10.2307/1909582. |
| `lambert` | **MISMATCH (DOI)** | Technometrics 34(1):1–14, 1992 and the title are right (Crossref, JSTOR). The DOI written in `main.tex`, 10.1080/00401706.1992.10485228, returns HTTP 404 at Crossref and at doi.org. The DOI Crossref holds for this article is **10.2307/1269547**, which resolves (to JSTOR). Replace the DOI. |
| `torgo` | VERIFIED | Crossref: LNCS 5808, *Discovery Science* (DS 2009), pp. 332–346, DOI 10.1007/978-3-642-04747-3_26. The entry omits the page range, which is fine. |
| `spo` | VERIFIED | Crossref: Elmachtoub and Grigas, *Management Science* 68(1):9–26, 2022, DOI 10.1287/mnsc.2020.3922 (first published online March 2021). |
| `lei` | VERIFIED | Same as `lei2018`. |
| `mondrian` | VERIFIED | Boström, Johansson, Löfström, "Mondrian conformal predictive distributions", PMLR 152:24–38, 2021 (Proceedings of COPA 2021); the PMLR URL in the entry resolves to that paper. Checked through the PMLR search result and listing, not the PDF. |
| `barber` | VERIFIED | Crossref: Foygel Barber, Candès, Ramdas, Tibshirani, *Information and Inference* 10(2):455–482, DOI 10.1093/imaiai/iaaa017. The online date is August 2020 and the issue is dated 2021, so "2021" is right. "R. F. Barber" is the usual form of Rina Foygel Barber. |
| `alfano` | VERIFIED | Crossref: *Journal of the Astronautical Sciences* 53(2):193–205, June 2005, DOI 10.1007/BF03546350. The README's "Alfano 2005" refers to this. |

Proposed edit for `paper/main.tex`, `lambert` item: change `DOI: 10.1080/00401706.1992.10485228` to `DOI: 10.2307/1269547`.

## Limits of this check

- Only metadata (title, authors, venue, year, volume, pages, DOI) was checked. Whether a cited work supports the sentence that cites it was not checked.
- The Springer page for `stauch2026`, the Zenodo page for `esaKelvins`, and the primary Alfano 2003 conference paper could not be opened. Their statuses rest on Crossref, DataCite and a web search result, respectively, as stated above.
- Given names of co-authors in `uriot2021`, `lei2018`, `boley2021` and `barber` were checked by surname only.
