import os
import zipfile
import io
import requests

OUT_ROOT = "./data/TCGA-LUSC"
NUM_PATIENTS = 8
MIN_SLICES = 60
MAX_SLICES = 300   # Keeps download size reasonable while ensuring full chest coverage

os.makedirs(OUT_ROOT, exist_ok=True)

print("Querying TCIA for TCGA-LUSC CT series...")
url = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries"
params = {"Collection": "TCGA-LUSC", "Modality": "CT"}
resp = requests.get(url, params=params, timeout=60)
resp.raise_for_status()
series_list = resp.json()

# Filter for 1 valid CT series per unique patient
selected = []
seen_patients = set()

for s in series_list:
    pid = s.get("PatientID")
    uid = s.get("SeriesInstanceUID")
    count = int(s.get("ImageCount", 0))
    if pid in seen_patients:
        continue
    if MIN_SLICES <= count <= MAX_SLICES:
        seen_patients.add(pid)
        selected.append((pid, uid, count))
    if len(selected) == NUM_PATIENTS:
        break

print(f"Selected {len(selected)} patients. Starting download...\n")

for i, (pid, uid, count) in enumerate(selected, 1):
    patient_dir = os.path.join(OUT_ROOT, pid)
    os.makedirs(patient_dir, exist_ok=True)
    print(f"[{i}/{len(selected)}] Downloading {pid} ({count} slices)...")

    dl_url = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"
    r = requests.get(dl_url, params={"SeriesInstanceUID": uid}, timeout=300)
    r.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(patient_dir)

print("\nDone! All 8 patient DICOM folders are ready in ./data/TCGA-LUSC/")