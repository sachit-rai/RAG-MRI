# MRIChat

A full-stack medical imaging application that classifies brain tumors from MRI scans and lets you ask natural-language questions about the results using a RAG-powered chat interface.

Upload an MRI → get a tumor classification → ask "what does this mean?" and get answers grounded in indexed medical documents.

---

## What it does

- **Classifies** brain MRI scans into 4 categories: Glioma, Meningioma, Pituitary Tumor, or No Tumor
- **Explains** the result through a chat interface backed by a vector search pipeline over medical documents
- **Serves** everything through a React frontend talking to a Python backend

---

## Model

- Architecture: ResNet with CBAM (Convolutional Block Attention Module) for channel and spatial attention
- Dataset: 7,000+ labeled MRI scans across 4 tumor classes
- Validation accuracy: **90%+**
- Training: Fine-tuned on pretrained ResNet weights; CBAM modules added to enhance feature localization

CBAM helps the model focus on diagnostically relevant regions of the MRI rather than treating the whole image uniformly — this matters a lot for medical imaging where lesion location is significant.

---

## RAG Pipeline

After classification, the chat interface answers questions using:

1. A **FAISS** vector store indexed over 50+ medical reference documents
2. Semantic search to retrieve the most relevant context for each query
3. An LLM that answers using only the retrieved context — no hallucination from general training data

This means responses are grounded in real medical literature, not guesswork.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React.js, TypeScript |
| Backend | Python, FastAPI |
| ML Model | PyTorch, ResNet, CBAM |
| Vector Store | FAISS |
| Embeddings | LangChain |

---

## Project Structure
```
MRIChat/
├── app/                  # React frontend
├── brain-scan-insight/   # FastAPI backend + model serving
├── data/                 # Dataset and preprocessing scripts
├── models/               # Saved model weights
├── requirements.txt
└── index.html
```

---

## Getting Started

**Backend**
```bash
git clone https://github.com/Anshtyagi1729/MRIChat
cd MRIChat
pip install -r requirements.txt
cd brain-scan-insight
uvicorn main:app --reload
```

**Frontend**
```bash
cd app
npm install
npm run dev
```

Then open `http://localhost:5173` and upload an MRI scan.

---

## Results

| Class | Description |
|---|---|
| Glioma | Tumor arising from glial cells |
| Meningioma | Tumor on the membranes around the brain |
| Pituitary | Tumor on the pituitary gland |
| No Tumor | Healthy scan |

The model correctly handles class imbalance in the dataset and generalizes across MRI orientations (axial, coronal, sagittal).

---

## Limitations

- Not a medical device. Do not use for actual diagnosis.
- Performance may degrade on low-resolution or heavily artifacted scans.
- RAG answers are only as good as the indexed documents — gaps in the document set will produce incomplete answers.

---

## Author

**Ansh Tyagi** — [github.com/Anshtyagi1729](https://github.com/Anshtyagi1729)
