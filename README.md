# BioPBL — Clinical Screening & 3D Anatomical Visualization Suite

## Local Setup (For Collaborators)

1. **Clone the repository**
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd BIOPBL
   ```
   *(If using Git LFS, run `git lfs pull` if large `.glb` / `.pt` files aren't downloaded automatically.)*

2. **Create and activate a Python virtual environment**
   ```bash
   python3 -m venv backend/venv
   source backend/venv/bin/activate   # macOS / Linux
   # backend\venv\Scripts\activate    # Windows
   ```

3. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Then open `http://localhost:8000` in your browser.
