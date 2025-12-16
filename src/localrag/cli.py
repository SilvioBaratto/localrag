"""CLI interface for LocalRAG."""

import sys
from pathlib import Path
from typing import List
import ollama
import inquirer
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
import gc

from .document_processor import DocumentProcessor
from .vector_store import VectorStore
from .rag_engine import RAGEngine

console = Console()


def get_available_models() -> tuple[list[str], list[str]]:
    """Fetch available models from Ollama, separated by type."""
    try:
        client = ollama.Client(host="http://localhost:11434")
        response = client.list()

        # Extract model names
        models: list[str] = []
        if hasattr(response, 'models'):
            models = [m.model for m in response.models if m.model]
        elif isinstance(response, dict):
            models = [m.get('model', m.get('name', '')) for m in response.get('models', []) if m.get('model') or m.get('name')]

        # Separate embedding models (contain 'embed' in name)
        embedding_models = [m for m in models if m and 'embed' in m.lower()]
        generation_models = [m for m in models if m and 'embed' not in m.lower()]

        return embedding_models, generation_models
    except Exception as e:
        console.print(f"[red]Error connecting to Ollama: {e}[/red]")
        return [], []


def select_models(
    current_embedding: str | None = None, current_generation: str | None = None
) -> tuple[str, str]:
    """Interactive model selection using inquirer."""
    embedding_models, generation_models = get_available_models()

    if not embedding_models and not generation_models:
        console.print("[yellow]No models found. Using defaults.[/yellow]")
        return "nomic-embed-text", "llama3.2"

    console.print("\n[bold cyan]Model Configuration[/bold cyan]\n")

    # Select embedding model
    embed_choices = embedding_models + ["── Enter custom model name ──"]
    questions = [
        inquirer.List(
            'embedding',
            message="Select embedding model",
            choices=embed_choices,
            default=current_embedding if current_embedding in embed_choices else None
        )
    ]
    answer = inquirer.prompt(questions)

    if not answer:
        return "nomic-embed-text", "llama3.2"

    if answer['embedding'] == "── Enter custom model name ──":
        embedding_model = Prompt.ask("Enter embedding model name")
    else:
        embedding_model = answer['embedding']

    # Select generation model
    gen_choices = generation_models + ["── Enter custom model name ──"]
    questions = [
        inquirer.List(
            'generation',
            message="Select generation model",
            choices=gen_choices,
            default=current_generation if current_generation in gen_choices else None
        )
    ]
    answer = inquirer.prompt(questions)

    if not answer:
        return embedding_model, "llama3.2"

    if answer['generation'] == "── Enter custom model name ──":
        generation_model = Prompt.ask("Enter generation model name")
    else:
        generation_model = answer['generation']

    console.print(f"\n[green]✓ Models selected:[/green]")
    console.print(f"  Embedding: [cyan]{embedding_model}[/cyan]")
    console.print(f"  Generation: [cyan]{generation_model}[/cyan]\n")

    return embedding_model, generation_model


def get_subdirectories(base_path: Path) -> List[Path]:
    """Get all subdirectories in the base path."""
    try:
        subdirs = [d for d in base_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
        return sorted(subdirs)
    except PermissionError:
        console.print(f"[red]Permission denied accessing: {base_path}[/red]")
        return []


def select_folders(base_path: Path) -> List[Path]:
    """Interactive folder selection."""
    subdirs = get_subdirectories(base_path)

    if not subdirs:
        console.print("[yellow]No subdirectories found in current directory[/yellow]")
        use_current = Confirm.ask("Use current directory?", default=True)
        if use_current:
            return [base_path]
        return []

    # Show available directories
    console.print("\n[bold cyan]Available directories:[/bold cyan]")
    for i, d in enumerate(subdirs, 1):
        console.print(f"  {i}. {d.name}")

    # Use inquirer for multi-select
    choices = [d.name for d in subdirs]
    choices.append("-- Use current directory --")

    questions = [
        inquirer.Checkbox(
            'folders',
            message="Select folders to index (use Space to select, Enter to confirm)",
            choices=choices,
        ),
    ]

    answers = inquirer.prompt(questions)

    if not answers or not answers['folders']:
        console.print("[yellow]No folders selected[/yellow]")
        return []

    selected = []
    for folder_name in answers['folders']:
        if folder_name == "-- Use current directory --":
            selected.append(base_path)
        else:
            selected.append(base_path / folder_name)

    return selected


def index_folders(
    folders: List[Path],
    vector_store: VectorStore,
    rag_engine: RAGEngine,
    embedding_batch_size: int = 10,  # Reduced from 50 for PDF compatibility
    upload_batch_size: int = 25      # Reduced from 100 for PDF compatibility
):
    """
    Index the selected folders using streaming to minimize RAM usage.

    Args:
        folders: List of folder paths to index
        vector_store: VectorStore instance
        rag_engine: RAGEngine instance
        embedding_batch_size: Number of chunks to embed at once
        upload_batch_size: Number of chunks to upload to Qdrant at once
    """
    processor = DocumentProcessor()

    # Count files for progress tracking
    total_files = 0
    for folder in folders:
        pattern = "**/*"
        all_files = [f for f in folder.glob(pattern) if f.is_file()]
        total_files += len([f for f in all_files if processor.is_supported(f)])

    if total_files == 0:
        console.print("[yellow]No supported documents found to index[/yellow]")
        return False

    console.print(f"[cyan]Found {total_files} supported files to process[/cyan]")

    # Track progress
    processed_files = [0]  # Use list to allow modification in nested function
    processed_chunks = [0]

    def document_stream_all_folders():
        """Generator that streams documents from all folders."""
        for folder in folders:
            console.print(f"\n[bold]Processing folder: {folder}[/bold]")
            for doc in processor.process_directory_stream(folder, recursive=True):
                processed_files[0] += 1
                yield doc

    def chunks_stream():
        """Generator that streams chunks from documents."""
        doc_generator = document_stream_all_folders()
        chunk_generator = processor.chunk_documents_stream(doc_generator)
        for chunk_text, chunk_meta in chunk_generator:
            processed_chunks[0] += 1
            yield chunk_text, chunk_meta

    def chunks_with_embeddings():
        """Generator that yields (text, embedding, metadata) tuples."""
        console.print("\n[cyan]Processing and embedding documents in batches...[/cyan]")

        # Collect chunks in small batches to get embeddings
        chunk_batch = []
        metadata_batch = []
        batch_count = 0

        for chunk_text, chunk_meta in chunks_stream():
            chunk_batch.append(chunk_text)
            metadata_batch.append(chunk_meta)

            # Process when we reach batch size
            if len(chunk_batch) >= embedding_batch_size:
                batch_count += 1
                console.print(f"[dim]Embedding batch {batch_count} ({len(chunk_batch)} chunks, {processed_files[0]} files processed)...[/dim]")

                # Get embeddings for this batch
                embeddings = rag_engine.get_embeddings_batch(chunk_batch)

                # Yield each item
                for text, embedding, metadata in zip(chunk_batch, embeddings, metadata_batch):
                    yield text, embedding, metadata

                # Clear batches to free memory
                chunk_batch = []
                metadata_batch = []
                # Force garbage collection after each batch
                gc.collect()

        # Process remaining chunks
        if chunk_batch:
            batch_count += 1
            console.print(f"[dim]Embedding final batch ({len(chunk_batch)} chunks)...[/dim]")
            embeddings = rag_engine.get_embeddings_batch(chunk_batch)
            for text, embedding, metadata in zip(chunk_batch, embeddings, metadata_batch):
                yield text, embedding, metadata

    # Store in vector database using streaming
    console.print(f"\n[cyan]Storing in vector database (batches of {upload_batch_size})...[/cyan]")
    total_added = vector_store.add_documents_stream(
        chunks_with_embeddings(),
        batch_size=upload_batch_size
    )

    if total_added > 0:
        # Show collection info
        info = vector_store.get_collection_info()
        if info:
            console.print(f"\n[green]Indexing complete![/green]")
            console.print(f"  Total chunks added: {total_added}")
            console.print(f"  Total vectors: {info['vectors_count']}")
            console.print(f"  Total points: {info['points_count']}")
        return True
    else:
        console.print("[red]Failed to index documents[/red]")
        return False


def interactive_query(vector_store: VectorStore, rag_engine: RAGEngine) -> RAGEngine:
    """Interactive query loop with model switching support."""
    thinking_enabled = False

    def show_header():
        console.print("\n" + "="*80)
        console.print("[bold cyan]RAG Query Mode[/bold cyan]")
        think_status = "[green]ON[/green]" if thinking_enabled else "[red]OFF[/red]"
        console.print(f"Thinking: {think_status} | Model: [cyan]{rag_engine.generation_model}[/cyan]")
        console.print("Commands: [dim]'t' toggle think, /model, exit[/dim]")
        console.print("="*80)

    show_header()

    while True:
        try:
            question = Prompt.ask("\n[bold green]Your question[/bold green]")

            if question.lower() in ['exit', 'quit', 'q']:
                console.print("[yellow]Exiting query mode[/yellow]")
                break

            if not question.strip():
                continue

            # Handle 't' or '/think' to toggle thinking mode
            if question.strip().lower() in ['t', '/think', '/t']:
                thinking_enabled = not thinking_enabled
                status = "[green]ON[/green]" if thinking_enabled else "[red]OFF[/red]"
                console.print(f"Thinking: {status}")
                continue

            # Handle /model command
            if question.strip().lower() in ['/model', '/switch']:
                embedding_model, generation_model = select_models(
                    rag_engine.embedding_model,
                    rag_engine.generation_model
                )
                rag_engine.set_models(embedding_model, generation_model)
                console.print("[green]Models updated![/green]")
                show_header()
                continue

            # Perform RAG query
            result = rag_engine.query(
                question=question,
                vector_store=vector_store,
                top_k=5,
                stream=True,
                think=thinking_enabled
            )

            # Show sources
            if result['sources']:
                console.print("\n[bold]Sources:[/bold]")
                table = Table(show_header=True)
                table.add_column("File", style="cyan")
                table.add_column("Score", style="green")

                seen_files = set()
                for i, (source, doc) in enumerate(zip(result['sources'], result['retrieved_docs'])):
                    filename = source.get('filename', 'Unknown')
                    if filename not in seen_files:
                        table.add_row(
                            filename,
                            f"{doc['score']:.3f}"
                        )
                        seen_files.add(filename)

                console.print(table)

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted[/yellow]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")

    return rag_engine


def direct_chat(rag_engine: RAGEngine) -> RAGEngine:
    """Direct chat with the LLM without RAG."""
    thinking_enabled = False  # Start with thinking disabled for cleaner output
    messages = []  # Conversation history

    def show_header():
        console.print("\n" + "="*80)
        console.print("[bold cyan]Direct Chat Mode[/bold cyan]")
        think_status = "[green]ON[/green]" if thinking_enabled else "[red]OFF[/red]"
        console.print(f"Thinking: {think_status} | Model: [cyan]{rag_engine.generation_model}[/cyan]")
        console.print("Commands: [dim]'t' toggle think, /model, /clear, exit[/dim]")
        console.print("="*80)

    show_header()

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]")

            if user_input.lower() in ['exit', 'quit', 'q']:
                console.print("[yellow]Exiting chat mode[/yellow]")
                break

            if not user_input.strip():
                continue

            # Handle 't' or '/think' to toggle thinking mode
            if user_input.strip().lower() in ['t', '/think', '/t']:
                thinking_enabled = not thinking_enabled
                status = "[green]ON[/green]" if thinking_enabled else "[red]OFF[/red]"
                console.print(f"Thinking: {status}")
                continue

            # Handle /model command
            if user_input.strip().lower() in ['/model', '/switch']:
                embedding_model, generation_model = select_models(
                    rag_engine.embedding_model,
                    rag_engine.generation_model
                )
                rag_engine.set_models(embedding_model, generation_model)
                console.print("[green]Models updated![/green]")
                show_header()
                continue

            # Handle /clear command to reset conversation
            if user_input.strip().lower() == '/clear':
                messages = []
                console.print("[yellow]Conversation cleared[/yellow]")
                continue

            # Build messages for API call with thinking directive
            think_directive = "/no_think " if not thinking_enabled else ""
            api_messages = messages.copy()
            api_messages.append({"role": "user", "content": think_directive + user_input})

            # Store original message in history (without directive)
            messages.append({"role": "user", "content": user_input})

            # Generate response
            console.print("\n[bold cyan]Assistant[/bold cyan]")
            try:
                response_text = ""
                thinking_text = ""

                stream_response = rag_engine.client.chat(
                    model=rag_engine.generation_model,
                    messages=api_messages,
                    stream=True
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

                    if thinking_enabled and thinking:
                        # Show thinking in dim text
                        console.print(f"[dim]{thinking}[/dim]", end="", markup=True)
                        thinking_text += thinking

                    if content:
                        response_text += content
                        console.print(content, end="")

                console.print()  # New line after streaming

                # Add assistant response to history
                messages.append({"role": "assistant", "content": response_text})

            except Exception as e:
                console.print(f"\n[red]Error generating response: {e}[/red]")

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted[/yellow]")
            break

    return rag_engine


def show_banner():
    """Show welcome banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║                      LocalRAG v0.1.0                     ║
    ║                                                          ║
    ║         Local RAG System for Any Project Directory      ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def main():
    """Main CLI entry point."""
    show_banner()

    # Get current working directory
    cwd = Path.cwd()
    console.print(f"\n[cyan]Current directory:[/cyan] {cwd}\n")

    # Check Docker services status
    console.print("[yellow]Checking services...[/yellow]")
    console.print("  Ollama: http://localhost:11434")
    console.print("  Qdrant: http://localhost:6333")
    console.print("\n[dim]Make sure the Docker container is running![/dim]\n")

    try:
        # Initialize components
        vector_store = VectorStore(
            host="localhost",
            port=6333,
            collection_name=f"localrag_{cwd.name}"
        )

        # Interactive model selection at startup
        embedding_model, generation_model = select_models()

        rag_engine = RAGEngine(
            host="http://localhost:11434",
            embedding_model=embedding_model,
            generation_model=generation_model
        )

        # Main menu
        while True:
            console.print("\n[bold cyan]What would you like to do?[/bold cyan]")

            questions = [
                inquirer.List(
                    'action',
                    message="Choose an action",
                    choices=[
                        ('Chat with model', 'chat'),
                        ('Query indexed documents (RAG)', 'query'),
                        ('Index new folders', 'index'),
                        ('Re-index (clear and rebuild)', 'reindex'),
                        ('Show collection info', 'info'),
                        ('Exit', 'exit')
                    ],
                ),
            ]

            answers = inquirer.prompt(questions)

            if not answers or answers['action'] == 'exit':
                console.print("\n[yellow]Goodbye![/yellow]")
                break

            action = answers['action']

            if action == 'chat':
                rag_engine.ensure_models()
                rag_engine = direct_chat(rag_engine)

            elif action == 'index':
                folders = select_folders(cwd)
                if folders:
                    console.print("\n[bold]Selected folders:[/bold]")
                    for f in folders:
                        console.print(f"  - {f}")

                    # Ensure models are available
                    rag_engine.ensure_models()

                    # Get embedding dimension
                    console.print("\n[cyan]Detecting embedding dimension...[/cyan]")
                    embedding_dim = rag_engine.get_embedding_dimension()
                    console.print(f"[green]Embedding dimension: {embedding_dim}[/green]")

                    # Initialize collection
                    vector_store.initialize_collection(
                        vector_size=embedding_dim,
                        force_recreate=False
                    )

                    # Index folders
                    index_folders(folders, vector_store, rag_engine)

            elif action == 'reindex':
                folders = select_folders(cwd)
                if folders:
                    confirm = Confirm.ask(
                        "[yellow]This will delete all existing data. Continue?[/yellow]",
                        default=False
                    )
                    if confirm:
                        rag_engine.ensure_models()
                        embedding_dim = rag_engine.get_embedding_dimension()
                        vector_store.initialize_collection(
                            vector_size=embedding_dim,
                            force_recreate=True
                        )
                        index_folders(folders, vector_store, rag_engine)

            elif action == 'query':
                info = vector_store.get_collection_info()
                if info and info['points_count'] > 0:
                    rag_engine.ensure_models()
                    rag_engine = interactive_query(vector_store, rag_engine)
                else:
                    console.print("[yellow]No documents indexed yet. Please index folders first.[/yellow]")

            elif action == 'info':
                info = vector_store.get_collection_info()
                if info:
                    table = Table(title="Collection Info")
                    table.add_column("Property", style="cyan")
                    table.add_column("Value", style="green")

                    table.add_row("Collection Name", vector_store.collection_name)
                    table.add_row("Vectors Count", str(info['vectors_count']))
                    table.add_row("Points Count", str(info['points_count']))
                    table.add_row("Status", info['status'])

                    console.print(table)
                else:
                    console.print("[yellow]Collection not initialized[/yellow]")

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
