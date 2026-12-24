# REFERENCE AUDIT — Evidence Trail

This file records the checks behind `PRIOR_WORK_AUDIT.md` so the team can verify
them and so the paper does not repeat the same mistakes.

**Date of checks:** 2026-11-14.
**Method:** Crossref REST API (`api.crossref.org/works/<doi>`), exact-title
queries, publisher pages, and IEEE Xplore document records. A DOI that returns
HTTP 404 from Crossref is treated as unverifiable until the publisher record is
produced.

---

## 1. Invalid / unverifiable entries in the old `references.bib`

### 1.1 `saha2025`

Claimed record:

```bibtex
@article{saha2025,
  author  = {Saha, S. and Roy, P. and Banerjee, A. and Mukherjee, S.},
  title   = {Automated gunshot detection in forest environments using spectrogram CNNs},
  journal = {Applied Acoustics},
  volume  = {215},
  pages   = {110452},
  year    = {2025},
  doi     = {10.1016/j.apacoust.2024.110452}
}
```

Checks:

- `https://api.crossref.org/works/10.1016/j.apacoust.2024.110452` → **404**.
- Exact-title search in Crossref → no matching Applied Acoustics article.
- General web search → no matching article in Applied Acoustics.
- Closest real record: SSRN preprint 5510683, *Comparative Analysis of Deep
  Learning Architectures and Data Augmentation Strategies for Automated Gunshot
  Detection in Forest Environments* (Saha, Abrar, Islam, 2025). Different title,
  different venue, not peer-reviewed.

**Verdict:** do not cite as a peer-reviewed Applied Acoustics paper. Remove, or
cite the SSRN preprint honestly as a preprint. Use Katsis et al. 2022 and
García-de-la-Puente et al. 2023 instead.

### 1.2 `valero2020`

Claimed record:

```bibtex
@article{valero2020,
  author  = {Valero-Gómez, Alberto and Gómez-de-Gabriel, Jesús Manuel and López-Valles, José María and Fernández-Lozano, Jesús},
  title   = {Embedded acoustic sensor for gunshot detection using deep convolutional neural networks},
  journal = {IEEE Sensors Journal},
  volume  = {20},
  number  = {18},
  pages   = {10780--10788},
  year    = {2020},
  doi     = {10.1109/JSEN.2020.2994321}
}
```

Checks:

- `https://api.crossref.org/works/10.1109/JSEN.2020.2994321` → **404**.
- Exact-title search → no matching IEEE Sensors Journal article.
- Author/title search → no matching record.
- The DOI prefix is plausible, which is exactly why this kind of entry is
  dangerous: it looks real but does not resolve.

**Verdict:** remove. Replace with:

- Morehead et al., *Low Cost Gunshot Detection using Deep Learning on the
  Raspberry Pi*, IEEE BigData 2019, DOI `10.1109/BigData47090.2019.9006456`.
- Svatos, Holub & Belak, *System for an acoustic detection, localisation and
  classification*, Acta IMEKO 10(2), 2021, DOI `10.21014/acta_imeko.v10i2.1041`.
- Salazar-García, González-Gómez & Arias-Esquivel, *Neural Network-Based Gunshot,
  Chainsaw, and Forest Sound Detection on Embedded Monitoring Platforms*, IEEE
  BIP 2025, DOI `10.1109/BIP68491.2025.11489145`.

### 1.3 `maher2007`

The paper is real; the DOI in the old bib is wrong.

- Old DOI `10.1109/SAFE.2007.4297423` → **404**.
- Correct record: *Acoustical Characterization of Gunshots*, IEEE SAFE 2007,
  pages 109–113, DOI **`10.1109/IEEECONF12259.2007.4218954`** (IEEE Xplore
  document 4218954).
- Verify: `https://api.crossref.org/works/10.1109/IEEECONF12259.2007.4218954`.

**Verdict:** keep, fix the DOI.

---

## 2. Spot checks that passed

| Record | Check | Result |
|---|---|---|
| `dib2023` | Crossref `10.1016/j.dib.2023.109091` | Real; 14 authors; Data in Brief 48, 109091. The old bib author list is incomplete. |
| `lostanlen2019` | Crossref `10.1109/LSP.2018.2878620` | Real; IEEE SPL 26(1):39–43. |
| `beck2011` | Crossref `10.1121/1.3557045` | Real; JASA 129(4):1748–1759. |
| `stoughton1997` | Crossref `10.1121/1.419904` | Real; JASA 102(2):781–787. |
| `chacon2011` | Crossref/DOI `10.1109/TCSI.2010.2072052` | Real; IEEE TCAS-I 58(2):363–373. |
| `katsis2022` | DOI `10.1016/j.ecolind.2022.109128` | Real; Ecological Indicators 141:109128. |
| `singh2021` | Crossref `10.3390/s21217320` | Real; Sensors 21(21):7320. |
| `sant2022` | Crossref/DOI `10.1109/JSEN.2022.3154446` | Real; IEEE Sensors J. 22(8):7825–7833. |
| `hromadova2022` | Crossref `10.1109/ELEKTRO53996.2022.9803475` | Real; ELEKTRO 2022. |
| `calhoun2021` | arXiv 2108.07377 | Real preprint/tech note; not peer-reviewed. |

---

## 3. How to repeat the audit

```bash
# Crossref metadata for a DOI
curl -s https://api.crossref.org/works/10.1109/LSP.2018.2878620 | head

# A missing DOI returns 404
curl -s -o /dev/null -w "%{http_code}\n" \
  https://api.crossref.org/works/10.1016/j.apacoust.2024.110452

# Title search
curl -s "https://api.crossref.org/works?query.bibliographic=Acoustical%20characterization%20of%20gunshots%20Maher&rows=3"
```

Rules for the team:

1. Every citation must have a resolvable DOI or a publisher page.
2. A DOI that 404s is not a citation.
3. A title that "sounds right" is not a citation.
4. Keep the PDF or the exact publisher record in the shared drive.
5. Add a `verified` note in the BibTeX entry with the date and checker.

---

## 4. Why this matters more than it looks

A paper with two unverifiable references can be rejected without reviewing the
science. Worse, if the citations were generated by an LLM and not checked, the
entire empirical section becomes suspect. The fix is cheap:

- remove the two invalid entries,
- fix Maher's DOI,
- add the real gunshot acoustics/microphone literature,
- keep a verification log.

Do this before the next draft. It is the highest-return edit in the paper.
