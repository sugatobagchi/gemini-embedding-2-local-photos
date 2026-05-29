# AI Photo Memory Search

Search your personal photo library with natural language. This project indexes images using [Google Gemini](https://ai.google.dev/) multimodal embeddings and stores them in [ChromaDB](https://www.trychroma.com/), so you can find photos by describing what you remember — not by filenames or folders.

## Features

- **Semantic search** — Query with phrases like *"waterfalls in Coorg"* or *"street food in Mumbai"*
- **Multimodal embeddings** — Uses `gemini-embedding-2` for both image indexing and text queries
- **Trip-aware organization** — Photos are grouped by subfolder; trip names appear in search results
- **Incremental indexing** — Skips already-indexed files using MD5 content hashes
- **Broad format support** — PNG, JPEG, WebP, and HEIC/HEIF (common on iPhones)
- **Parallel indexing** — Processes multiple photos concurrently for faster batch runs

## How It Works

```
photos/                    index.py                     chroma_db/
  Coorg Trip/    ──►  Gemini embeddings  ──►  Vector store
  Mumbai Trip/        (768-dim, cosine)

                                              app.py
User query text  ──►  Text embedding  ──►  Similarity search  ──►  Photo grid
```

1. **`index.py`** scans the `photos/` directory, generates an embedding for each image, and stores it in ChromaDB along with metadata (file path, filename, trip name).
2. **`app.py`** embeds your text query with the same model, searches the vector store, and displays matching photos in a Streamlit UI with confidence scores.

## Prerequisites

- Latest version of Python
- A [Google AI Studio](https://aistudio.google.com/) API key with access to Gemini embedding models

## Setup

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd multimodal-search
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key**

   Create a `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage

### 1. Add photos

Organize images under `photos/`, with each subfolder representing a trip or album:

```
photos/
├── Coorg Trip/
│   ├── IMG_001.jpg
│   └── waterfall.heic
└── Mumbai Trip/
    ├── street_food.jpg
    └── sunset.png
```

The subfolder name becomes the **trip name** shown in search results.

### 2. Index your library

```bash
python index.py
```

This scans `photos/` recursively, embeds new images via the Gemini API, and writes vectors to `chroma_db/`. Already-indexed files (matched by MD5 hash) are skipped automatically.

To index a different folder or adjust concurrency, edit the call at the bottom of `index.py`:

```python
indexer.index_directory("photos", max_workers=4)
```

### 3. Search your photos

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`), enter a natural-language query, and adjust the number of results with the slider.

## Project Structure

```
multimodal-search/
├── app.py              # Streamlit search UI
├── index.py            # Photo indexing pipeline
├── requirements.txt    # Python dependencies
├── .env                # Your API key stays there
├── photos/             # Your photo library 
└── chroma_db/          # Local vector database
```

## Configuration

| Variable         | Required | Description                          |
|------------------|----------|--------------------------------------|
| `GEMINI_API_KEY` | Yes      | Google AI API key for Gemini embeddings |

## Supported Image Formats

| Extension | MIME type     |
|-----------|---------------|
| `.png`    | `image/png`   |
| `.jpg`    | `image/jpeg`  |
| `.jpeg`   | `image/jpeg`  |
| `.webp`   | `image/webp`  |
| `.heic`   | `image/heic`  |
| `.heif`   | `image/heif`  |

## Tech Stack

- **[google-genai](https://github.com/googleapis/python-genai)** — Gemini embedding API
- **[ChromaDB](https://www.trychroma.com/)** — Local persistent vector store
- **[Streamlit](https://streamlit.io/)** — Search web interface
- **[Pillow](https://python-pillow.org/)** + **[pillow-heif](https://pypi.org/project/pillow-heif/)** — Image loading and HEIC support

## Notes

- Re-run `python index.py` whenever you add new photos to `photos/`.
- Search confidence is derived from cosine distance: `(1 - distance) × 100`.
- The index and photo folders are gitignored; only share the code, not your personal library or API key.
