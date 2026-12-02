# BioPBL — Clinical Screening & 3D Anatomical Visualization Suite

An offline-first clinical screening and 3D tumor/organ visualization web application built with **FastAPI**, **PyTorch**, **OpenCV**, **pgmpy**, and **Three.js**.

---

## Prerequisites

Before starting, make sure you have:
- **Python 3.10+** ([python.org](https://www.python.org/downloads/))
- **Git** ([git-scm.com](https://git-scm.com/downloads))
- **Git LFS** *(only needed if `.glb` / `.pt` files appear as tiny 1 KB pointer files after cloning)*:
  - macOS: `brew install git-lfs && git lfs install`
  - Windows: included with [Git for Windows](https://git-scm.com/download/win) (`git lfs install`)

---

## Step-by-Step Setup (macOS / Linux)

Copy and paste each block into **Terminal**:

### 1. Clone the repository & enter the folder
```bash
git clone https://github.com/ABHINAVPRASAD19/BIOPBL.git
cd BIOPBL
```

*(If you have Git LFS installed, run `git lfs pull` to ensure all 3D `.glb` models and `.pt` weights are downloaded:)*
```bash
git lfs pull
```

### 2. Create & activate a Python virtual environment
```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
```

### 3. Install required Python packages
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application server
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open in your browser
Open:
```text
http://localhost:8000
```

---

## Step-by-Step Setup (Windows — PowerShell)

Copy and paste each block into **PowerShell**:

### 1. Clone the repository & enter the folder
```powershell
git clone https://github.com/ABHINAVPRASAD19/BIOPBL.git
cd BIOPBL
git lfs pull
```

### 2. Create & activate a Python virtual environment
```powershell
python -m venv backend\venv
backend\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

### 3. Install required Python packages
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application server
```powershell
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open in your browser
Open:
```text
http://localhost:8000
```

---

## Daily Workflow for Collaborators

### Running the app again later
From inside the `BIOPBL` folder:

**macOS / Linux:**
```bash
source backend/venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Windows (PowerShell):**
```powershell
backend\venv\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Getting the latest changes & pushing your updates
```bash
git pull origin main
```
After editing files:
```bash
git add .
git commit -m "Describe your change"
git push origin main
```

---

## Key Features Included
- **Diagnostic Scan Triage (`/api/scan`):** Breast Ultrasound/MRI, Chest X-Ray, and Brain MRI analysis with Grad-CAM overlays.
- **Smartphone Optical Screening (`/api/camera`):**
  - **Skin Cancer (HAM10000 + ABCDE):** Normal Skin, Benign Mole, Melanoma, Basal Cell Carcinoma (BCC), Squamous Cell Carcinoma (SCC), and Actinic Keratosis.
  - **Eye Cancer (CRADLE + Ocular Oncology):** Normal Eye, Retinoblastoma (Leukocoria), Uveal/Iris Melanoma, and Scleral Icterus.
  - **Out-of-Distribution Gate:** Automatically rejects non-clinical photos (e.g., animals, landscapes, or monochrome scans).
- **Hereditary Genetics Pedigree (`/api/genetics`):** Bayesian risk inference using `pgmpy` (BRCAPRO & Lynch Syndrome modeling).
- **Report-to-3D Visualizer (`/api/jargon-translate`):** Parses medical reports/scans and maps lesion size, shape, and anatomical location onto interactive holographic 3D models (`Brain`, `Lungs`, `Breast`, `Pancreas`, `Eye`, and `Skin`).
