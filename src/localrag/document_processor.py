"""Document processing using MarkItDown with SOTA chunking strategies."""

import re
from pathlib import Path
from typing import List, Dict, Optional, Any, Generator
from markitdown import MarkItDown
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import gc

console = Console()

# Token estimation: ~4 characters per token on average
CHARS_PER_TOKEN = 4

# SOTA recommended settings
DEFAULT_CHUNK_TOKENS = 512  # Optimal for balanced retrieval
DEFAULT_OVERLAP_PERCENT = 0.15  # 15% overlap


class DocumentProcessor:
    """Process documents using MarkItDown."""

    SUPPORTED_EXTENSIONS = {
        '.pdf',
        '.docx', '.doc',
        '.pptx', '.ppt',
        '.xlsx', '.xls',
        '.txt', '.md',
        '.html', '.htm',
    }

    def __init__(self):
        """Initialize the document processor."""
        self.md_converter = MarkItDown()

    def is_supported(self, file_path: Path) -> bool:
        """Check if a file is supported for processing."""
        return file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS

    def process_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """
        Process a single file and convert it to markdown.

        Args:
            file_path: Path to the file to process

        Returns:
            Dict with 'path' and 'content' keys, or None if processing failed
        """
        try:
            # Check file size and warn for large files
            file_size = file_path.stat().st_size
            if file_size > 10 * 1024 * 1024:  # 10 MB
                console.print(f"[yellow]Warning: Large file ({file_size / 1024 / 1024:.1f} MB): {file_path.name}[/yellow]")
                console.print(f"[yellow]This may cause high memory usage during conversion[/yellow]")

            result = self.md_converter.convert(str(file_path))
            content = result.text_content

            # Limit content size to prevent memory issues
            max_content_size = 50 * 1024 * 1024  # 50 MB text content limit
            if len(content) > max_content_size:
                console.print(f"[yellow]Warning: Converted content very large ({len(content) / 1024 / 1024:.1f} MB), truncating[/yellow]")
                content = content[:max_content_size]

            doc = {
                'path': str(file_path),
                'content': content,
                'metadata': {
                    'filename': file_path.name,
                    'extension': file_path.suffix,
                    'size': file_size,
                }
            }

            # Force garbage collection after processing large files
            if file_size > 5 * 1024 * 1024:  # 5 MB
                gc.collect()

            return doc
        except Exception as e:
            console.print(f"[red]Error processing {file_path}: {e}[/red]")
            # Force garbage collection after errors too
            gc.collect()
            return None

    def process_directory(
        self,
        directory: Path,
        recursive: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Process all supported files in a directory.

        Args:
            directory: Path to the directory to process
            recursive: Whether to process subdirectories

        Returns:
            List of processed documents
        """
        documents = []

        if not directory.exists():
            console.print(f"[red]Directory not found: {directory}[/red]")
            return documents

        # Collect all files
        pattern = "**/*" if recursive else "*"
        all_files = [f for f in directory.glob(pattern) if f.is_file()]
        supported_files = [f for f in all_files if self.is_supported(f)]

        console.print(f"[cyan]Found {len(supported_files)} supported files[/cyan]")

        # Process files with progress bar
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]Processing documents...",
                total=len(supported_files)
            )

            for file_path in supported_files:
                progress.update(
                    task,
                    description=f"[cyan]Processing {file_path.name}..."
                )

                doc = self.process_file(file_path)
                if doc:
                    documents.append(doc)

                progress.advance(task)

        console.print(f"[green]Successfully processed {len(documents)} documents[/green]")
        return documents

    def process_directory_stream(
        self,
        directory: Path,
        recursive: bool = True
    ):
        """
        Stream process files in a directory without loading all into memory.
        Yields documents one at a time.

        Args:
            directory: Path to the directory to process
            recursive: Whether to process subdirectories

        Yields:
            Processed documents one at a time
        """
        if not directory.exists():
            console.print(f"[red]Directory not found: {directory}[/red]")
            return

        # Collect all files
        pattern = "**/*" if recursive else "*"
        all_files = [f for f in directory.glob(pattern) if f.is_file()]
        supported_files = [f for f in all_files if self.is_supported(f)]

        for file_path in supported_files:
            doc = self.process_file(file_path)
            if doc:
                yield doc
                # Force garbage collection after EACH document to free PDF conversion memory
                gc.collect()

    def chunk_documents_stream(
        self,
        documents_generator,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None
    ):
        """
        Stream chunk documents using SOTA semantic chunking.
        Memory-efficient: processes one document at a time.

        Args:
            documents_generator: Generator yielding documents
            chunk_size: Max chunk size in chars (default: 512 tokens * 4 = 2048)
            chunk_overlap: Overlap in chars (default: 15% of chunk_size)

        Yields:
            Tuples of (chunk_text, chunk_metadata)
        """
        # Use SOTA defaults
        if chunk_size is None:
            chunk_size = DEFAULT_CHUNK_TOKENS * CHARS_PER_TOKEN
        if chunk_overlap is None:
            chunk_overlap = int(chunk_size * DEFAULT_OVERLAP_PERCENT)
        for doc in documents_generator:
            # Extract metadata before chunking
            doc_path = doc['path']
            doc_filename = doc['metadata']['filename']
            doc_content = doc['content']

            # Delete the document dict immediately to free memory
            del doc
            gc.collect()

            # Use generator-based chunking - yields chunks without creating full list
            for i, chunk in enumerate(self.chunk_document_generator(
                doc_content,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )):
                chunk_metadata = {
                    'source_file': doc_path,
                    'filename': doc_filename,
                    'chunk_index': i,
                }
                yield (chunk, chunk_metadata)

            # Delete content after all chunks yielded
            del doc_content
            gc.collect()

    def chunk_document(
        self,
        content: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[str]:
        """
        Split document content into chunks for vector storage.

        Args:
            content: Document content as markdown text
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters

        Returns:
            List of text chunks
        """
        if len(content) <= chunk_size:
            return [content]

        chunks = []
        start = 0

        while start < len(content):
            end = start + chunk_size

            # Try to find a paragraph break near the end
            if end < len(content):
                # Look for double newline (paragraph break)
                break_point = content.rfind('\n\n', start, end)
                if break_point > start:
                    end = break_point + 2
                else:
                    # Fall back to single newline
                    break_point = content.rfind('\n', start, end)
                    if break_point > start:
                        end = break_point + 1

            chunks.append(content[start:end].strip())
            start = end - chunk_overlap

        return chunks

    def chunk_document_generator(
        self,
        content: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None
    ):
        """
        SOTA Generator: yields semantic chunks optimized for RAG retrieval.
        Uses structure-aware splitting with markdown headers and paragraphs.

        Args:
            content: Document content as markdown text
            chunk_size: Maximum size of each chunk in characters (default: 512 tokens * 4 = 2048)
            chunk_overlap: Overlap between chunks in characters (default: 15% of chunk_size)

        Yields:
            Text chunks one at a time
        """
        # Use SOTA defaults if not specified
        if chunk_size is None:
            chunk_size = DEFAULT_CHUNK_TOKENS * CHARS_PER_TOKEN  # ~2048 chars
        if chunk_overlap is None:
            chunk_overlap = int(chunk_size * DEFAULT_OVERLAP_PERCENT)  # ~15% overlap

        if len(content) <= chunk_size:
            yield content
            return

        # Use semantic chunking
        for chunk in self._semantic_chunk_generator(content, chunk_size, chunk_overlap):
            yield chunk

    def _semantic_chunk_generator(
        self,
        content: str,
        chunk_size: int,
        chunk_overlap: int
    ) -> Generator[str, None, None]:
        """
        SOTA semantic chunking that respects document structure.

        Strategy:
        1. Split by markdown headers (##, ###, etc.) first
        2. Within sections, split by paragraphs
        3. Merge small sections, split large ones recursively
        """
        # Split by markdown headers (preserve headers with content)
        header_pattern = r'(^#{1,6}\s+.+$)'
        sections = re.split(header_pattern, content, flags=re.MULTILINE)

        current_chunk = ""
        current_header = ""

        for section in sections:
            section = section.strip()
            if not section:
                continue

            # Check if this is a header
            if re.match(r'^#{1,6}\s+', section):
                current_header = section
                continue

            # Combine header with its content
            section_with_header = f"{current_header}\n\n{section}" if current_header else section

            # If section fits in chunk, accumulate
            if len(current_chunk) + len(section_with_header) + 2 <= chunk_size:
                if current_chunk:
                    current_chunk += "\n\n" + section_with_header
                else:
                    current_chunk = section_with_header
            else:
                # Yield current chunk if not empty
                if current_chunk:
                    yield current_chunk.strip()

                # If section itself is too large, split it recursively
                if len(section_with_header) > chunk_size:
                    for sub_chunk in self._split_large_section(
                        section_with_header, chunk_size, chunk_overlap, current_header
                    ):
                        yield sub_chunk
                    current_chunk = ""
                else:
                    current_chunk = section_with_header

            current_header = ""

        # Yield remaining content
        if current_chunk:
            yield current_chunk.strip()

    def _split_large_section(
        self,
        content: str,
        chunk_size: int,
        chunk_overlap: int,
        header: str = ""
    ) -> Generator[str, None, None]:
        """
        Split large sections by paragraphs, then sentences if needed.
        Adds context header to each chunk for better retrieval.
        """
        # Split by paragraphs first
        paragraphs = re.split(r'\n\n+', content)

        current_chunk = header + "\n\n" if header else ""
        base_size = len(current_chunk)

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If paragraph fits, add it
            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk += para + "\n\n"
            else:
                # Yield current chunk
                if len(current_chunk) > base_size:
                    yield current_chunk.strip()

                # If single paragraph is too large, split by sentences
                if len(para) + base_size > chunk_size:
                    for sent_chunk in self._split_by_sentences(para, chunk_size, chunk_overlap, header):
                        yield sent_chunk
                    current_chunk = header + "\n\n" if header else ""
                else:
                    # Start new chunk with overlap from previous content
                    current_chunk = (header + "\n\n" if header else "") + para + "\n\n"

        # Yield remaining
        if len(current_chunk) > base_size:
            yield current_chunk.strip()

    def _split_by_sentences(
        self,
        text: str,
        chunk_size: int,
        chunk_overlap: int,
        header: str = ""
    ) -> Generator[str, None, None]:
        """
        Last resort: split by sentences for very large paragraphs.
        """
        # Simple sentence splitting (handles ., !, ?)
        sentences = re.split(r'(?<=[.!?])\s+', text)

        current_chunk = header + "\n\n" if header else ""
        base_size = len(current_chunk)

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) + 1 <= chunk_size:
                current_chunk += sentence + " "
            else:
                if len(current_chunk) > base_size:
                    yield current_chunk.strip()

                # Handle sentence longer than chunk_size (rare)
                if len(sentence) + base_size > chunk_size:
                    # Force split at chunk boundaries with overlap
                    for i in range(0, len(sentence), chunk_size - chunk_overlap - base_size):
                        chunk_text = (header + "\n\n" if header else "") + sentence[i:i + chunk_size - base_size]
                        yield chunk_text.strip()
                    current_chunk = header + "\n\n" if header else ""
                else:
                    current_chunk = (header + "\n\n" if header else "") + sentence + " "

        if len(current_chunk) > base_size:
            yield current_chunk.strip()

    # Legacy method for backwards compatibility
    def chunk_document_generator_legacy(
        self,
        content: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Legacy generator: simple character-based chunking.
        Kept for backwards compatibility.
        """
        if len(content) <= chunk_size:
            yield content
            return

        start = 0
        content_len = len(content)

        while start < content_len:
            end = start + chunk_size

            if end < content_len:
                break_point = content.rfind('\n\n', start, end)
                if break_point > start:
                    end = break_point + 2
                else:
                    break_point = content.rfind('\n', start, end)
                    if break_point > start:
                        end = break_point + 1

            yield content[start:end].strip()
            start = end - chunk_overlap
