# Diagnostic Triage Suite - Project Presentation Outline

## Slide 1: Title Slide
*   **Project Name:** [Your Project Name] - A Unified Non-Invasive Diagnostic Triage Suite
*   **Team Members:** [Names]
*   **One-Liner:** Empowering early detection through Genetics, Clinical Imaging, and Smartphone Optical AI.

## Slide 2: The Problem
*   **Core Problem:** Early detection is universally recognized as the single most effective intervention to reduce cancer mortality; however, conventional healthcare models place heavy financial and logistical friction at the very first point of contact. Standard clinical screening panels (costing between ₹5,000–₹10,000 out-of-pocket) force economically vulnerable populations into a dangerous cycle of silent hesitation—where individuals ignore early warning signs (such as atypical moles, mucosal pallor, or familial predispositions) out of fear of unaffordable diagnostic bills.
*   **Primary Research Evidence (N = 22):**
    *   **90.9%** of respondents view standard ₹6,000 routine hospital screening as financially prohibitive or a heavy strain.
    *   **86.4%** remain unaware of diagnostic costs, fostering uncertainty and avoidance.
    *   **86.3%** of delayed screenings stem directly from high costs (54.5%) and lack of symptom/facility awareness (31.8%).
*   **The Impact Gap:** Without an accessible, zero-cost, preliminary risk-triage mechanism, patients delay seeking specialist care until symptoms manifest aggressively—turning curable, low-cost early-stage interventions (Stage I $>95\%$ survival) into catastrophic out-of-pocket medical emergencies (Stage IV $<25\%$ survival).

## Slide 3: Our Solution - The Triage Suite
*   A unified, privacy-first platform designed to triage patients locally.
*   **Three Pillars of Analysis:**
    1.  **Genetic Risk Engine:** Pedigree & probability mapping.
    2.  **Medical Imaging Engine:** Clinical scan evaluation (X-Rays, MRIs, Ultrasounds).
    3.  **Smartphone Optical Engine:** Ubiquitous camera-based screening.
*   **Key Advantage:** Self-hosted local AI models. Zero external API calls, ensuring patient data privacy (HIPAA/GDPR compliance) and offline capability.

## Slide 4: Pillar I - Genetic Risk Engine
*   **Focus:** Hereditary Cancers (BRCA1/BRCA2, Lynch Syndrome).
*   **How it Works:** Multi-generational family health questionnaire fed into Bayesian statistical networks.
*   **Technology:** Python backend integrating with the open-source BayesMendel (BRCAPRO/MMRpro) algorithms via `rpy2`.
*   **Output:** Quantitative probability score justifying physical DNA testing.

## Slide 5: Pillar II - Medical Imaging Engine
*   **Focus:** Breast Tumors, Lung Pathologies, Brain Neoplasms.
*   **How it Works:** Secure upload of clinical scans (DICOM/JPEG).
*   **Technology & Datasets:** 
    *   *Breast Ultrasound:* Fine-tuned ResNet-50 on the BUSI dataset.
    *   *Chest X-Rays:* DenseNet-121 on the NIH ChestX-ray14 dataset.
    *   *Brain MRIs:* VGG-16/EfficientNet on Kaggle MRI datasets.
*   **Output:** Classification (Normal/Benign/Malignant) with Grad-CAM heatmaps for clinician review.

## Slide 6: Pillar III - Smartphone Optical Engine
*   **Focus:** Melanoma, Retinoblastoma, Anemia, Jaundice.
*   **How it Works:** Direct smartphone camera capture or gallery upload.
*   **Technology & Datasets:**
    *   *Skin Lesions:* MobileNetV3 trained on HAM10000.
    *   *Anemia (Pallor):* OpenCV conjunctiva region extraction mapping HSV/LAB color space.
    *   *Jaundice:* Sclera extraction analyzing yellow-channel pixel distribution.
*   **Output:** Immediate risk tier alert (Low/Moderate/High) and direct doctor referral checklist.

## Slide 7: Technical Architecture (The "Under the Hood" Slide)
*   **Frontend:** [React / Vue / HTML&JS]
*   **Backend:** Python FastAPI (Handling routing & preprocessing).
*   **Model Hosting:** Locally loaded `.pt` (PyTorch) and `.h5` (TensorFlow) weights. No third-party API dependencies.
*   **Visual Diagram:** (Show a simple flowchart of Image -> FastAPI Backend -> PyTorch Model -> JSON Response -> Frontend).

## Slide 8: Live Demonstration
*   *(Switch to live screen share)*
*   **Scenario 1:** Uploading a Breast Ultrasound image and showing the instant response.
*   **Scenario 2:** Running a sample skin lesion photo through the smartphone engine.
*   *Note to judges: Emphasize the speed and privacy of local inference.*

## Slide 9: Future Roadmap & Clinical Viability
*   **Integration:** EMR (Electronic Medical Record) integration via FHIR standards.
*   **Regulatory:** Path to FDA Software as a Medical Device (SaMD) approval.
*   **Expansion:** Adding more optical models (e.g., Diabetic Retinopathy).

## Slide 10: Conclusion & Q&A
*   **Summary:** Our suite bridges the gap between patient curiosity and specialist intervention.
*   **Call to Action:** Standardizing AI triage to save lives.
*   **"Thank you. Any questions?"**
