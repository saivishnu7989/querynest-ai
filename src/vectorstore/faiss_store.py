from pathlib import Path
import copy
import faiss
import numpy as np
import json
import os
import shutil
import tempfile


class FAISSVectorStore:
    """Store and search document embeddings using FAISS."""

    def __init__(self, dimension: int = 384):
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("Dimension must be a positive integer.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add_embeddings(self, embedded_chunks: list[dict]) -> None:
        """Add document embeddings and their metadata to the index."""

        if not isinstance(embedded_chunks, list):
            raise TypeError("Embedded chunks must be provided as a list.")

        if not embedded_chunks:
            return

        vectors = []
        new_chunks = []

        for position, chunk in enumerate(embedded_chunks):
            if not isinstance(chunk, dict):
                raise TypeError(f"Chunk at index {position} must be a dictionary.")

            if "embedding" not in chunk:
                raise ValueError(f"Chunk at index {position} is missing its embedding.")

            embedding = np.asarray(
                chunk["embedding"],
                dtype=np.float32,
            )

            if embedding.shape != (self.dimension,):
                raise ValueError(
                    f"Chunk at index {position} has an invalid "
                    f"embedding shape: {embedding.shape}"
                )

            if not np.all(np.isfinite(embedding)):
                raise ValueError(
                    f"Chunk at index {position} contains non-finite values."
                )

            vectors.append(embedding)
            new_chunks.append(chunk.copy())

        vectors_array = np.vstack(vectors)

        faiss.normalize_L2(vectors_array)

        self.index.add(vectors_array)
        self.chunks.extend(new_chunks)

    def create_snapshot(self) -> tuple:
        """Create a snapshot of the current index and chunk metadata."""

        return (
            faiss.clone_index(self.index),
            copy.deepcopy(self.chunks),
        )

    def restore_snapshot(self, snapshot: tuple) -> None:
        """Restore the index and metadata from a previous snapshot."""

        index, chunks = snapshot

        if index.d != self.dimension:
            raise ValueError("Snapshot dimension does not match vector store.")

        if index.ntotal != len(chunks):
            raise ValueError("Snapshot index and metadata counts do not match.")

        self.index = index
        self.chunks = chunks

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """Retrieve the most similar document chunks."""

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_vector.shape != (self.dimension,):
            raise ValueError(f"Query embedding must have shape ({self.dimension},).")

        if not np.all(np.isfinite(query_vector)):
            raise ValueError("Query embedding contains non-finite values.")

        if np.linalg.norm(query_vector) == 0:
            raise ValueError("Query embedding must not be a zero vector.")

        query_vector = query_vector.reshape(1, -1).copy()
        faiss.normalize_L2(query_vector)

        actual_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_vector,
            actual_k,
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            if index_position == -1:
                continue

            result = self.chunks[index_position].copy()
            result["similarity_score"] = float(score)

            results.append(result)

        return results

    def save(self, directory: str | Path) -> None:
        """Safely save the FAISS index and metadata to disk."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self.index.ntotal != len(self.chunks):
            raise ValueError("FAISS index count and chunk metadata count do not match.")

        metadata = [
            {key: value for key, value in chunk.items() if key != "embedding"}
            for chunk in self.chunks
        ]

        # Create temporary directory inside the destination directory.
        with tempfile.TemporaryDirectory(
            prefix=".faiss-save-",
            dir=directory,
        ) as temporary_directory:

            temp_dir = Path(temporary_directory)

            temp_index = temp_dir / "index.faiss"
            temp_metadata = temp_dir / "metadata.json"

            index_path = directory / "index.faiss"
            metadata_path = directory / "metadata.json"

            # Write both new files before replacing existing files.
            faiss.write_index(self.index, str(temp_index))

            with temp_metadata.open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "dimension": self.dimension,
                        "chunks": metadata,
                    },
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            # Preserve existing files for rollback if replacement fails.
            backup_index = temp_dir / "index_backup.faiss"
            backup_metadata = temp_dir / "metadata_backup.json"

            had_index = index_path.exists()
            had_metadata = metadata_path.exists()

            if had_index:
                shutil.copy2(index_path, backup_index)

            if had_metadata:
                shutil.copy2(metadata_path, backup_metadata)

            try:
                os.replace(temp_index, index_path)
                os.replace(temp_metadata, metadata_path)

            except Exception:
                # Restore the previous files.
                if had_index:
                    os.replace(backup_index, index_path)
                else:
                    index_path.unlink(missing_ok=True)

                if had_metadata:
                    os.replace(backup_metadata, metadata_path)
                else:
                    metadata_path.unlink(missing_ok=True)

                raise

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a previously saved FAISS index and metadata."""

        directory = Path(directory)

        index_path = directory / "index.faiss"
        metadata_path = directory / "metadata.json"

        if not index_path.is_file():
            raise FileNotFoundError("FAISS index file not found.")

        if not metadata_path.is_file():
            raise FileNotFoundError("Metadata file not found.")

        # Load metadata
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        if not isinstance(metadata, dict):
            raise ValueError("Invalid metadata format.")

        dimension = metadata.get("dimension")
        chunks = metadata.get("chunks")

        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension <= 0
        ):
            raise ValueError("Invalid embedding dimension in metadata.")

        if not isinstance(chunks, list) or not all(
            isinstance(chunk, dict) for chunk in chunks
        ):
            raise ValueError("Invalid chunks metadata.")

        # Load FAISS index
        index = faiss.read_index(str(index_path))

        if not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("Unsupported FAISS index type.")

        if index.d != dimension:
            raise ValueError("FAISS index dimension does not match metadata.")

        if index.ntotal != len(chunks):
            raise ValueError("FAISS index count does not match metadata count.")

        # Restore vector store
        store = cls(dimension)
        store.index = index
        store.chunks = chunks

        return store
