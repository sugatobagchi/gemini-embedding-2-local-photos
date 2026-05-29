import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

from chromadb import PersistentClient
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("System Environment Error: GEMINI_API_KEY is missing.")


class PhotoIndexer:
    MODEL_NAME = "gemini-embedding-2"
    EMBEDDING_DIM = 768
    MIME_TYPES = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".heic": "image/heic",
        ".heif": "image/heif",
    }

    def __init__(self, db_path: str = "chroma_db", collection_name: str = "photos"):
        self.ai_client = genai.Client()
        self.chroma_client = PersistentClient(path=os.path.abspath(db_path))
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _compute_md5(file_path: Path) -> str:
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _generate_image_embedding(self, file_path: Path) -> List[float]:
        try:
            suffix = file_path.suffix.lower()
            mime_type = self.MIME_TYPES.get(suffix, "image/jpeg")

            with open(file_path, "rb") as f:
                image_bytes = f.read()

            response = self.ai_client.models.embed_content(
                model=self.MODEL_NAME,
                contents=types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.EMBEDDING_DIM,
                ),
            )
            return response.embeddings[0].values
        except Exception as e:
            print(f"Embedding Generation Failed for {file_path.name}: {e}")
            raise

    def _process_single_file(self, file_path: Path) -> Tuple[bool, str]:
        file_hash = self._compute_md5(file_path)
        existing = self.collection.get(ids=[file_hash])

        if existing and existing["ids"]:
            return False, "cached"

        try:
            print(f"Indexing asset: {file_path.name}")
            embedding = self._generate_image_embedding(file_path)
            self.collection.add(
                embeddings=[embedding],
                metadatas=[
                    {
                        "file_path": str(file_path),
                        "filename": file_path.name,
                        "trip_name": file_path.parent.name,
                    }
                ],
                ids=[file_hash],
            )
            return True, "indexed"
        except Exception:
            return False, "failed"

    def index_directory(
        self, root_folder: str = "photos", max_workers: int = 4
    ) -> None:
        root_path = Path(root_folder)
        if not root_path.exists():
            root_path.mkdir(exist_ok=True)
            print(
                f"Target directory '{root_folder}' initialized. Populate files and restart."
            )
            return

        print(f"Scanning target location: '{root_path.resolve()}'")

        target_files = [
            p
            for p in root_path.rglob("*")
            if p.is_file() and p.suffix.lower() in self.MIME_TYPES
        ]

        new_indexed = 0
        skipped = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._process_single_file, fp): fp
                for fp in target_files
            }

            for future in as_completed(futures):
                success, status = future.result()
                if success:
                    new_indexed += 1
                elif status == "cached":
                    skipped += 1

        print(
            f"\nExecution Completed | New Indexed: {new_indexed} | Cached Skipped: {skipped}"
        )


if __name__ == "__main__":
    indexer = PhotoIndexer()
    indexer.index_directory("photos", max_workers=4)
