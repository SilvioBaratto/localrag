"""RAG engine using Ollama for embeddings and generation."""

from typing import List, Dict, Optional
import ollama
from rich.console import Console

console = Console()


class RAGEngine:
    """RAG query engine using Ollama."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        embedding_model: str = "nomic-embed-text",
        generation_model: str = "llama3.2"
    ):
        """
        Initialize the RAG engine.

        Args:
            host: Ollama server URL
            embedding_model: Model to use for embeddings
            generation_model: Model to use for text generation
        """
        self.host = host
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.client = ollama.Client(host=host)

    def set_models(self, embedding_model: str, generation_model: str):
        """Update the models used by the engine."""
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.ensure_models()  # Auto-pull if not installed

    def ensure_models(self):
        """Ensure required models are available."""
        try:
            # Check if models are available
            models_response = self.client.list()

            # Handle both dict and object response formats
            if hasattr(models_response, 'models'):
                models_list = models_response.models
            elif isinstance(models_response, dict):
                models_list = models_response.get('models', [])
            else:
                models_list = []

            # Extract model names
            available_models = []
            for m in models_list:
                if hasattr(m, 'model'):
                    available_models.append(m.model)
                elif isinstance(m, dict) and 'name' in m:
                    available_models.append(m['name'])
                elif isinstance(m, dict) and 'model' in m:
                    available_models.append(m['model'])

            # Pull embedding model if needed
            if not any(self.embedding_model in m for m in available_models):
                console.print(f"[yellow]Pulling embedding model: {self.embedding_model}[/yellow]")
                self.client.pull(self.embedding_model)
                console.print(f"[green]Embedding model ready[/green]")

            # Pull generation model if needed
            if not any(self.generation_model in m for m in available_models):
                console.print(f"[yellow]Pulling generation model: {self.generation_model}[/yellow]")
                self.client.pull(self.generation_model)
                console.print(f"[green]Generation model ready[/green]")

        except Exception as e:
            console.print(f"[red]Error ensuring models: {e}[/red]")
            console.print("[yellow]Note: Make sure Ollama is running (http://localhost:11434)[/yellow]")

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get embedding vector for text.

        Args:
            text: Input text

        Returns:
            Embedding vector or None if failed
        """
        try:
            response = self.client.embeddings(
                model=self.embedding_model,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            console.print(f"[red]Error getting embedding: {e}[/red]")
            return None

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Get embeddings for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of embedding vectors
        """
        embeddings = []
        for text in texts:
            embedding = self.get_embedding(text)
            if embedding:
                embeddings.append(embedding)
            else:
                # Return zero vector on failure
                embeddings.append([0.0] * 768)
        return embeddings

    def get_embeddings_stream(self, texts_generator, batch_size: int = 50):
        """
        Stream embeddings for texts from a generator, processing in batches.
        This reduces memory usage by not loading all texts at once.

        Args:
            texts_generator: Generator yielding text strings
            batch_size: Number of texts to process in each batch

        Yields:
            Embedding vectors one at a time
        """
        batch = []
        for text in texts_generator:
            batch.append(text)

            if len(batch) >= batch_size:
                # Process this batch
                for embedding in self.get_embeddings_batch(batch):
                    yield embedding
                # Clear batch to free memory
                batch = []

        # Process remaining texts
        if batch:
            for embedding in self.get_embeddings_batch(batch):
                yield embedding

    def generate_response(
        self,
        query: str,
        context: List[str],
        stream: bool = False,
        think: bool = False
    ) -> str:
        """
        Generate a response using retrieved context.

        Args:
            query: User query
            context: Retrieved context documents
            stream: Whether to stream the response
            think: Whether to enable thinking mode

        Returns:
            Generated response
        """
        # Build prompt with context
        context_text = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context)])

        # Add thinking directive for Qwen3 models
        think_directive = "/think\n" if think else "/no_think\n"

        prompt = f"""{think_directive}You are a helpful assistant answering questions based on the provided documents.

Context Documents:
{context_text}

Question: {query}

Instructions:
- Answer the question based on the context provided above
- If the answer cannot be found in the context, say so
- Be concise and accurate
- Cite which document(s) you used when relevant

Answer:"""

        try:
            if stream:
                response_text = ""
                stream_response = self.client.chat(
                    model=self.generation_model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    think=think
                )

                for chunk in stream_response:
                    # Handle both dict and object responses from Ollama
                    if hasattr(chunk, 'message'):
                        msg = chunk.message
                        content = msg.content if hasattr(msg, 'content') else ''
                        thinking = msg.thinking if hasattr(msg, 'thinking') else ''
                    else:
                        msg = chunk.get('message', {})
                        content = msg.get('content', '')
                        thinking = msg.get('thinking', '')

                    if think and thinking:
                        # Show thinking in dim text
                        console.print(f"[dim]{thinking}[/dim]", end="", markup=True)

                    if content:
                        response_text += content
                        console.print(content, end="")

                console.print()  # New line after streaming
                return response_text
            else:
                response = self.client.chat(
                    model=self.generation_model,
                    messages=[{"role": "user", "content": prompt}],
                    think=think
                )
                return response['message']['content']

        except Exception as e:
            console.print(f"[red]Error generating response: {e}[/red]")
            return "Sorry, I encountered an error generating a response."

    def query(
        self,
        question: str,
        vector_store,
        top_k: int = 5,
        stream: bool = False,
        think: bool = False
    ) -> Dict:
        """
        Complete RAG query: retrieve and generate.

        Args:
            question: User question
            vector_store: VectorStore instance to search
            top_k: Number of documents to retrieve
            stream: Whether to stream the response
            think: Whether to enable thinking mode

        Returns:
            Dict with 'answer', 'sources', and 'retrieved_docs'
        """
        # Get query embedding
        query_embedding = self.get_embedding(question)
        if not query_embedding:
            return {
                "answer": "Error: Could not generate query embedding",
                "sources": [],
                "retrieved_docs": []
            }

        # Search for relevant documents
        results = vector_store.search(
            query_embedding=query_embedding,
            limit=top_k,
            score_threshold=0.3
        )

        if not results:
            return {
                "answer": "No relevant documents found to answer this question.",
                "sources": [],
                "retrieved_docs": []
            }

        # Extract context and metadata
        context_docs = [r['text'] for r in results]
        sources = [r['metadata'] for r in results]

        # Generate response
        if stream:
            console.print("\n[bold cyan]Answer:[/bold cyan]\n")

        answer = self.generate_response(
            query=question,
            context=context_docs,
            stream=stream,
            think=think
        )

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_docs": results
        }

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings from the current model."""
        try:
            test_embedding = self.get_embedding("test")
            if test_embedding:
                return len(test_embedding)
            return 768  # Default fallback
        except:
            return 768  # Default fallback
