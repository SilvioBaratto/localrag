#!/bin/bash

# LocalRAG Setup Script

set -e

echo "========================================="
echo "LocalRAG Setup"
echo "========================================="
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

# Detect Docker Compose command (plugin or standalone)
if docker compose version &> /dev/null; then
    DOCKER_COMPOSE="docker compose"
elif command -v docker-compose &> /dev/null; then
    DOCKER_COMPOSE="docker-compose"
else
    echo "Error: Docker Compose is not installed."
    echo "Visit: https://docs.docker.com/compose/install/"
    exit 1
fi

echo "✓ Docker and Docker Compose are installed"
echo ""

# Pull Qdrant image
echo "Pulling Qdrant image..."
$DOCKER_COMPOSE pull

echo ""
echo "✓ Qdrant image ready"
echo ""

# Start services
echo "Starting services..."
$DOCKER_COMPOSE up -d

echo ""
echo "Waiting for services to start..."
sleep 10

# Check if services are running
if $DOCKER_COMPOSE ps | grep -q "Up"; then
    echo "✓ Services are running"
else
    echo "Error: Services failed to start"
    $DOCKER_COMPOSE logs
    exit 1
fi

echo ""
echo "========================================="
echo "LocalRAG is ready!"
echo "========================================="
echo ""
echo "Services:"
echo "  - Qdrant: http://localhost:6333 (Docker)"
echo "  - Ollama: http://localhost:11434 (System)"
echo ""
echo "Note: Using your existing Ollama installation"
echo ""
echo "Next steps:"
echo "  1. Verify Ollama is running:"
echo "     ollama list"
echo ""
echo "  2. Install the LocalRAG CLI (if not already installed):"
echo "     pip install -e ."
echo ""
echo "  3. Run LocalRAG in any project directory:"
echo "     localrag"
echo ""
echo "To stop Qdrant:"
echo "  $DOCKER_COMPOSE down"
echo ""
