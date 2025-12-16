.PHONY: help setup build start stop restart logs clean install test

# Detect Docker Compose command (plugin or standalone)
DOCKER_COMPOSE := $(shell if docker compose version > /dev/null 2>&1; then echo "docker compose"; else echo "docker-compose"; fi)

help:
	@echo "LocalRAG - Makefile Commands"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make setup      - Build and start Docker services"
	@echo "  make install    - Install Python package"
	@echo ""
	@echo "Docker Management:"
	@echo "  make build      - Build Docker image"
	@echo "  make start      - Start services"
	@echo "  make stop       - Stop services"
	@echo "  make restart    - Restart services"
	@echo "  make logs       - View service logs"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean      - Stop services and remove volumes"
	@echo "  make test       - Run tests"
	@echo ""

setup:
	@echo "Setting up LocalRAG..."
	@chmod +x setup.sh
	@./setup.sh

build:
	@echo "Pulling Qdrant image..."
	@$(DOCKER_COMPOSE) pull

start:
	@echo "Starting Qdrant..."
	@$(DOCKER_COMPOSE) up -d
	@echo "Qdrant started!"
	@echo "  - Qdrant: http://localhost:6333"
	@echo ""
	@echo "Note: Using system Ollama (http://localhost:11434)"

stop:
	@echo "Stopping services..."
	@$(DOCKER_COMPOSE) down

restart:
	@echo "Restarting services..."
	@$(DOCKER_COMPOSE) restart

logs:
	@$(DOCKER_COMPOSE) logs -f

clean:
	@echo "Cleaning up..."
	@$(DOCKER_COMPOSE) down -v
	@echo "All data removed"

install:
	@echo "Installing LocalRAG CLI..."
	@pip install -e .
	@echo "Installation complete! Run 'localrag' to start."

test:
	@echo "Running tests..."
	@pip install -e ".[dev]"
	@pytest
