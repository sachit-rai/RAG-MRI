#!/bin/bash

# Brain Tumor MRI Analysis RAG System Setup Script
# This script sets up the complete development environment

set -e  # Exit on error

echo "=================================================="
echo "Brain Tumor MRI Analysis RAG System Setup"
echo "=================================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' 

# Check Python version
echo -e "${YELLOW}[1/7]${NC} Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.9"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then 
    echo -e "${RED}Error: Python 3.9+ is required. Found: $python_version${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python $python_version${NC}"

# Create virtual environment
echo -e "\n${YELLOW}[2/7]${NC} Creating virtual environment..."
if [ -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment already exists, skipping...${NC}"
else
    python3 -m venv env
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate virtual environment
echo -e "\n${YELLOW}[3/7]${NC} Activating virtual environment..."
source env/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# Install dependencies
echo -e "\n${YELLOW}[4/7]${NC} Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo -e "${GREEN}✓ Dependencies installed${NC}"

# Create directory structure
echo -e "\n${YELLOW}[5/7]${NC} Creating directory structure..."
mkdir -p models
mkdir -p data/knowledge_base
mkdir -p data/uploads
mkdir -p data/vector_store
echo -e "${GREEN}✓ Directories created${NC}"

# Setup environment file
echo -e "\n${YELLOW}[6/7]${NC} Setting up environment configuration..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${YELLOW}⚠ Created .env file from template${NC}"
    echo -e "${YELLOW}⚠ Please edit .env and add your API keys!${NC}"
else
    echo -e "${GREEN}✓ .env file already exists${NC}"
fi

# Initialize vector store
echo -e "\n${YELLOW}[7/7]${NC} Initializing vector store..."
if [ -f "data/knowledge_base/tumor_information.json" ]; then
    python -m app.rag.vector_store --init
    echo -e "${GREEN}✓ Vector store initialized${NC}"
else
    echo -e "${YELLOW}⚠ Knowledge base not found. Please add tumor_information.json${NC}"
    echo -e "${YELLOW}⚠ Run 'python -m app.rag.vector_store --init' after adding the file${NC}"
fi

# Summary
echo ""
echo "=================================================="
echo -e "${GREEN}Setup Complete!${NC}"
echo "=================================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Add your trained model files to the models/ directory:"
echo "   - resnet18_cbam_best.pth"
echo "   - class_names.json"
echo ""
echo "2. Edit .env file and add your API keys:"
echo "   - OPENAI_API_KEY (if using OpenAI)"
echo "   - ANTHROPIC_API_KEY (if using Anthropic)"
echo ""
echo "3. If you haven't already, initialize the vector store:"
echo "   python -m app.rag.vector_store --init"
echo ""
echo "4. Start the application:"
echo "   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
echo ""
echo "5. Access the API documentation at:"
echo "   http://localhost:8000/docs"
echo ""
echo "=================================================="