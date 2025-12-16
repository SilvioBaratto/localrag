"""Vector storage using Qdrant."""

from typing import List, Dict, Optional, cast
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Condition,
)
from rich.console import Console
import hashlib
import gc

console = Console()


class VectorStore:
    """Manage vector storage with Qdrant."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "localrag_documents"
    ):
        """
        Initialize the vector store.

        Args:
            host: Qdrant server host
            port: Qdrant server port
            collection_name: Name of the collection to use
        """
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.vector_size = 768  # Default for many embedding models

    def initialize_collection(self, vector_size: int = 768, force_recreate: bool = False):
        """
        Initialize or recreate the collection.

        Args:
            vector_size: Size of the embedding vectors
            force_recreate: Whether to delete and recreate the collection if it exists
        """
        self.vector_size = vector_size

        try:
            collections = self.client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)

            if collection_exists:
                if force_recreate:
                    console.print(f"[yellow]Deleting existing collection: {self.collection_name}[/yellow]")
                    self.client.delete_collection(self.collection_name)
                else:
                    console.print(f"[cyan]Collection already exists: {self.collection_name}[/cyan]")
                    return

            console.print(f"[cyan]Creating collection: {self.collection_name}[/cyan]")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
            console.print(f"[green]Collection created successfully[/green]")

        except Exception as e:
            console.print(f"[red]Error initializing collection: {e}[/red]")
            raise

    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadata: Optional[List[Dict]] = None
    ) -> bool:
        """
        Add documents to the vector store.

        Args:
            texts: List of document texts
            embeddings: List of embedding vectors
            metadata: Optional list of metadata dicts for each document

        Returns:
            True if successful, False otherwise
        """
        if len(texts) != len(embeddings):
            console.print("[red]Mismatch between texts and embeddings length[/red]")
            return False

        if metadata is None:
            metadata = [{} for _ in texts]

        try:
            points = []
            for text, embedding, meta in zip(texts, embeddings, metadata):
                # Create a unique ID based on content hash
                point_id = int(hashlib.md5(text.encode()).hexdigest()[:16], 16) % (10 ** 10)

                payload = {
                    "text": text,
                    **meta
                }

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload=payload
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )

            console.print(f"[green]Added {len(points)} documents to vector store[/green]")
            return True

        except Exception as e:
            console.print(f"[red]Error adding documents: {e}[/red]")
            return False

    def add_documents_stream(
        self,
        chunks_embeddings_generator,
        batch_size: int = 100
    ) -> int:
        """
        Add documents to the vector store from a generator in batches.
        This reduces memory usage by not loading all documents at once.

        Args:
            chunks_embeddings_generator: Generator yielding (text, embedding, metadata) tuples
            batch_size: Number of documents to upload in each batch

        Returns:
            Total number of documents added
        """
        total_added = 0
        batch_texts = []
        batch_embeddings = []
        batch_metadata = []

        try:
            for text, embedding, metadata in chunks_embeddings_generator:
                batch_texts.append(text)
                batch_embeddings.append(embedding)
                batch_metadata.append(metadata)

                if len(batch_texts) >= batch_size:
                    # Upload this batch
                    if self.add_documents(batch_texts, batch_embeddings, batch_metadata):
                        total_added += len(batch_texts)

                    # Clear batch to free memory
                    batch_texts = []
                    batch_embeddings = []
                    batch_metadata = []
                    # Force garbage collection after upload
                    gc.collect()

            # Upload remaining documents
            if batch_texts:
                if self.add_documents(batch_texts, batch_embeddings, batch_metadata):
                    total_added += len(batch_texts)

            return total_added

        except Exception as e:
            console.print(f"[red]Error in stream upload: {e}[/red]")
            return total_added

    def search(
        self,
        query_embedding: List[float],
        limit: int = 5,
        score_threshold: float = 0.0,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query vector
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score
            filter_dict: Optional metadata filter

        Returns:
            List of search results with text, metadata, and score
        """
        try:
            search_filter = None
            if filter_dict:
                # Build filter from dict (simple equality filter)
                conditions: List[Condition] = [
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                    for key, value in filter_dict.items()
                ]
                search_filter = Filter(must=conditions)

            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=search_filter
            ).points

            return [
                {
                    "text": (hit.payload or {}).get("text", ""),
                    "metadata": {k: v for k, v in (hit.payload or {}).items() if k != "text"},
                    "score": hit.score
                }
                for hit in results
            ]

        except Exception as e:
            console.print(f"[red]Error searching: {e}[/red]")
            return []

    def get_collection_info(self) -> Optional[Dict]:
        """Get information about the collection."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "vectors_count": info.indexed_vectors_count or 0,
                "points_count": info.points_count or 0,
                "status": info.status
            }
        except Exception as e:
            console.print(f"[red]Error getting collection info: {e}[/red]")
            return None

    def clear_collection(self):
        """Delete all points from the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self.initialize_collection(self.vector_size)
            console.print(f"[green]Collection cleared[/green]")
        except Exception as e:
            console.print(f"[red]Error clearing collection: {e}[/red]")
