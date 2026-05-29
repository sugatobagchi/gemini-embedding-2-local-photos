import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
import pillow_heif
import streamlit as st

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    st.error("System Environment Error: GEMINI_API_KEY is missing from .env")
    st.stop()

st.set_page_config(page_title="Search Your Photos", layout="wide")
st.title("Search Your Photos")


@st.cache_resource
def init_search_engine():
    ai_client = genai.Client()
    db_path = os.path.abspath("chroma_db")
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(
        name="photos", metadata={"hnsw:space": "cosine"}
    )
    return ai_client, collection


ai_client, collection = init_search_engine()


def get_text_embedding(query_text: str) -> list[float]:
    formatted_query = f"task: search result | query: {query_text}"
    response = ai_client.models.embed_content(
        model="gemini-embedding-2",
        contents=formatted_query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    return response.embeddings[0].values


def load_visual_asset(file_path: Path) -> Image.Image:
    if file_path.suffix.lower() in {".heic", ".heif"}:
        heif_file = pillow_heif.open_heif(str(file_path))
        return Image.frombytes(
            heif_file.mode,
            heif_file.size,
            heif_file.data,
            "raw",
        )
    return Image.open(file_path)


query = st.text_input(
    "What are you looking for?",
    placeholder="e.g., 'waterfalls in Coorg', 'street food in Mumbai'",
)

limit = st.slider("Number of results", min_value=1, max_value=24, value=8)

if query.strip():
    with st.spinner("Searching semantic space..."):
        try:
            query_vector = get_text_embedding(query)
            results = collection.query(query_embeddings=[query_vector], n_results=limit)

            if not results or not results["ids"] or not results["ids"][0]:
                st.warning("No matching visual records located.")
            else:
                COLUMNS_PER_ROW = 4
                cols = st.columns(COLUMNS_PER_ROW)

                for i in range(len(results["ids"][0])):
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]
                    confidence = (1 - distance) * 100

                    file_path = Path(metadata["file_path"])
                    col_index = i % COLUMNS_PER_ROW

                    with cols[col_index]:
                        with st.container(border=True):
                            if file_path.exists():
                                try:
                                    img = load_visual_asset(file_path)
                                    st.image(img, width="stretch")
                                except Exception as img_err:
                                    st.error(f"Rendering error: {img_err}")
                            else:
                                st.error(f"File missing at: {file_path}")

                            st.caption(
                                f"📍 **Trip:** {metadata['trip_name']}  \n"
                                f"🎯 **Match:** {confidence:.1f}%"
                            )
        except Exception as e:
            st.error(f"Search Execution Failed: {e}")
