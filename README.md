# carecare-prescription-extraction

Extracting structured information from scanned French medical prescriptions (prescriber name, RPPS number, prescription
date, signature…), with the health startup **CareCare**. School project at CentraleSupélec. This public
repository holds **the code only**: the documents, the annotations and the trained weights are confidential and not included.

## The problem

Prescriptions arrive as phone photos or scans: skewed, low contrast, handwritten or printed, with stamps and signatures on top
of the text. CareCare needed the key fields as structured data, and a check that the prescriber is real.

## Approaches compared (`experiments/`)

| Folder | Approach |
|---|---|
| `01_document-ai/` | **Google Document AI** custom extractor; evaluation against the ground-truth labels (accuracy, precision, recall, F1) |
| `03_yolo-signature-detection/` | **YOLO11** (Ultralytics) trained to detect the signature/stamp area |
| `04_handwritten-classifier/` | **ResNet-50** classifier: handwritten vs printed prescription, to route each document to the right pipeline |
| `05_trocr/` | Handwriting recognition with a TrOCR-style encoder-decoder (custom tokenizer and transformer) |
| `06_custom-vlm-dinov2-pagnol/` | **Vision-language model built from parts:** DINOv2-small image encoder (positional embeddings interpolated for higher resolution), a projection module, and the French language model PAGnol; pretrained on the DAHN corpus of typewritten documents, then trained on CareCare prescriptions |
| `07_smoldocling/` | **SmolDocling-256M** fine-tuned with LoRA: annotations converted to the DocTags format, then evaluation per field |

A PaddleOCR + fine-tuned TinyBERT pipeline was also tried; its scripts are not part of this repository.

## Web prototype (`webapp/`)

- **Backend** (TypeScript, Express): `POST /ocr` sends the document to the Document AI processor, then **checks the prescriber
  against the RPPS registry** (PostgreSQL copy of the public `Personne_activite` table) with fuzzy matching on the RPPS number and
  the name (60 / 40 weights), and normalises the prescription date. `POST /signature_detection` calls a second processor.
- **Frontend** (React, Vite): document upload, and a classifier run **in the browser** with ONNX Runtime Web.

Configuration comes from environment variables (`PROJECT_ID`, `LOCATION`, `PROCESSOR_ID_EXTRACTION`, `PROCESSOR_ID_SIGN`,
`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`).

## What is not here, and why

- **No documents, annotations or data:** real prescriptions contain health data and identifiers of doctors and patients.
- **No trained weights** (ONNX, PyTorch, YOLO): they were trained on that data.
- **Notebook outputs are stripped**, since they displayed prescriptions. The notebooks show the method, but they don't run without the data.

## What I learned

- On real phone photos, the managed Document AI extractor was the fastest way to a working pipeline. Smaller self-hosted models
  (fine-tuned VLMs) would be cheaper at scale and keep sensitive documents in-house, but needed more data than we had.
- Validating extracted fields against a reference (the RPPS registry, date rules) fixes many OCR errors that the model alone cannot.
- With health data, privacy rules shape the engineering work: what can leave the company, what can be logged, what can be published.

## Tech stack
Python · PyTorch · Hugging Face Transformers · Ultralytics YOLO11 · DINOv2 · SmolDocling · LoRA · Google Document AI ·
TypeScript · Express · PostgreSQL · fuzzball · React · Vite · ONNX Runtime Web

## Licence
MIT for the code, see `LICENSE`. The data and models are not covered and not distributed.
