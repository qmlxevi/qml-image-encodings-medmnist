# Release checklist (GitHub + Zenodo)

For the authors. The goal: a public GitHub repository and a Zenodo archive with a DOI **before** the manuscript is submitted, so the Data and Code availability statements can point to them, and a clean path for updates during peer review.

## A. Before the first push

- [ ] Decide whether to include the fitted `*.joblib` files (classical models about 87 MB, plus the PCA/scaler objects of the PCA-based quantum runs). Recommended: leave them out (as now); they are deterministic and their predictions are released. If you include them, delete the `*.joblib` line in `.gitignore`, run `python tools/verify_checksums.py --write`, and update the "Not released" item in the SI (Sect. S12), `docs/reproduce.md` and `artifacts/README.md`.
- [ ] If you still have the `pip freeze` output of the original workstation, save it as `environment/original-workstation-pip-freeze.txt` and mention it in `environment/README.md`.
- [ ] Add both ORCID iDs: uncomment the `orcid:` lines in `CITATION.cff`, and add `"orcid": "0000-…"` to each creator in `.zenodo.json`.
- [ ] Run `python tools/verify_checksums.py` and `pytest -q`; both must pass.

## B. Create the GitHub repository

1. Create a **public**, **empty** repository named `qml-image-encodings-medmnist` (no README, licence or .gitignore from GitHub). Zenodo can only archive public repositories.
2. Fill in your GitHub account name everywhere:
   ```bash
   python tools/set_release_identifiers.py --owner <github-user-or-org>
   ```
3. Commit and push. **Keep `.gitattributes`**: it stops Git for Windows from converting the CRLF line endings of the frozen files, which would break every SHA-256 check.
   ```bash
   git init -b main
   git add -A
   git check-attr text artifacts/manifests/pathmnist_manifest.csv   # must print: text: unset
   git commit -m "Code, frozen outputs and supplementary material (submitted version)"
   git remote add origin https://github.com/<owner>/qml-image-encodings-medmnist.git
   git push -u origin main
   ```
4. Open the **Actions** tab and wait for the `verify` workflow to pass. Its first job verifies every checksum and rebuilds all tables byte-identically on GitHub's machines, which is the strongest evidence you can give a reviewer.

## C. Archive on Zenodo (first release)

1. Sign in at <https://zenodo.org> with your GitHub account. Under *Settings → GitHub*, switch the repository **on**. This must happen *before* the release is created. (Optional: rehearse everything on <https://sandbox.zenodo.org> first.)
2. On GitHub: *Releases → Draft a new release*, tag `v1.0.0`, title `v1.0.0 – submitted version (IJCARS, CARS 2027)`, and paste the `v1.0.0` section of `CHANGELOG.md` as release notes. Publish.
3. Within a few minutes Zenodo creates the record. Check title, creators, licence (MIT) and related identifiers (taken from `.zenodo.json`; `CITATION.cff` is ignored by Zenodo when `.zenodo.json` exists).
4. Note **two** DOIs on the record page: the **concept DOI** (*Cite all versions*; always resolves to the newest version) and the **version DOI** of v1.0.0.

## D. After the DOI exists

1. Insert the concept DOI everywhere and recompile the SI:
   ```bash
   python tools/set_release_identifiers.py --owner <owner> --concept-doi 10.5281/zenodo.<concept>
   make si          # or run pdflatex twice in supplementary/
   git commit -am "Add Zenodo DOI" && git push
   ```
   No new release is needed for the paper, because the concept DOI already resolves to v1.0.0. If you want the archived copy itself to show the DOI in its README and SI, publish `v1.0.1` (a metadata-only release).
2. In the manuscript, replace `OWNER` and `XXXXXXX` in the Data availability and Code availability statements, and name the release whose Supplementary Information you submit (here `release v1.0.1`) consistently.
3. Upload `supplementary/Supplementary_Information.pdf` with the submission as electronic supplementary material and cite it in the text as *Online Resource 1*.

## E. During peer review

- Never edit anything in `artifacts/`. New experiments requested by reviewers go to new folders (for example `artifacts_revision/`) with their own configuration, manifests and, if they include new test evaluations, a new freeze record committed **before** that test is opened. A signed tag or a Zenodo release of the new freeze record before unblinding gives an independent timestamp.
- After the new analyses: add a `CHANGELOG.md` entry, run `python tools/verify_checksums.py --write` only for genuinely new files, update `tests/test_paper_values.py` with the revised manuscript numbers, and publish `v1.1.0`. Zenodo adds it as a new version; the concept DOI in the manuscript stays valid.

## F. On acceptance

- Update `CITATION.cff` (`preferred-citation`: year, volume, pages, DOI; remove `status: submitted`) and add the article to `.zenodo.json`:
  ```json
  {"identifier": "10.1007/s11548-…", "relation": "isSupplementTo", "scheme": "doi", "resource_type": "publication-article"}
  ```
- Publish a final release. In the published article, cite the concept DOI and name the release that matches the published results (for example "release v1.1.0, doi:10.5281/zenodo.<version>").

## Good to know

- A published Zenodo version cannot be deleted and its files cannot be changed; its metadata can be edited.
- Zenodo archives GitHub *releases*, not plain tags or pushes.
- A public repository under your names is compatible with single-blind review (reviewers already see the author list on the title page); it would not be with double-blind review.
