# Local demo patients

`local-demo.zip` is included in normal Git (about 32 MB). It contains a
`manifest.json`, checksums and the actual storage files for four demo cases.
`UCSF-003` and `UCSF-001` were exported from `neuroproject-tunnel`; the two `DEMO-*` cases were
created on the local stack to show the MRI safety behaviour and exported from it:

| Patient | Bundled inputs |
|---|---|
| `UCSF-003` | 3 MRI images, 3 WSI series with 100 tiles each, RNA expression CSV, clinical record |
| `UCSF-001` | 3 MRI images; no current WSI, RNA or clinical record in the source database |
| `DEMO-MRI-LOI` | One 4-slice MRI series whose files are all corrupt: the result is the red "cannot read MRI, no conclusion" card and PDF export is refused (HTTP 409) |
| `DEMO-KHONG-U` | One MRI image without a tumour: the result is the yellow "no tumour found, needs doctor confirmation" card and the PDF says "no conclusion yet" |

Both cases also include their available diagnosis/prognosis results, XAI
images, explanations and patient history records. Prognosis for every MRI was re-run on 2026-11-20 with the deployed v2 model
(5-seed ensemble, relative risk only); older prognosis tasks remain as history and the newest one is shown.
The patient history reports were written before that re-run and are flagged as stale until regenerated
(regeneration needs a Gemini key). Historical results can
reflect inputs available at the time of that run. Failed/pending jobs are not
seeded, except the failed MRI task of `DEMO-MRI-LOI` (`mri_unreadable`), which is the case's result. WSI/RNA attached to UCSF-003 were uploaded for testing from the
TCGA-12-1093 sample; these are demonstration inputs, not a claim of a matched
biological cohort. The WSI files are processed tiles, and the RNA CSV is an
expression matrix, not raw SVS/FASTQ/BAM data.

The local backend verifies every archived file, copies storage objects into
local MinIO and inserts the records with newly assigned database IDs. The two
patients belong to the local `admin` account. Existing patients with the same
external code and existing data are kept as they are. An empty profile owned by
local admin can receive the bundled data without changing its ID or name. An older archive with only the
two UCSF cases still loads; the `DEMO-*` cases are optional.
Restarting does not duplicate or overwrite populated cases. No source accounts,
passwords, API keys, chat sessions or board posts
are included. `local-demo.manifest.json` is the readable inventory of the ZIP.

`docker-compose.local.yml` enables this automatically. Other stacks leave the
patient seed disabled unless `LOCAL_DEMO_SEED=true` is explicitly set. Set
`LOCAL_DEMO_SEED=false` in the root `.env` before the first local startup to
start without these cases. This flag does not delete existing patients.

To export a new snapshot from the source backend, after reviewing which demo
data will be shared:

```powershell
docker exec neuroproject-tunnel-backend-1 python scripts/export_local_demo.py --output /tmp/local-demo.zip
docker cp neuroproject-tunnel-backend-1:/tmp/local-demo.zip backend/demo_data/local-demo.zip
docker cp neuroproject-tunnel-backend-1:/tmp/local-demo.manifest.json backend/demo_data/local-demo.manifest.json
```

This export only reads the source data. Fresh clones need no R2 credentials
or connection to the author's database to load the bundled cases.
