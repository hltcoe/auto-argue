#!/bin/bash

# Script to create and set up a Python environment using uv
# Environment name: argue

# Exit on error
set -e

# Name for your virtual environment
ENV_NAME="argue"

# Python version
PYTHON_VERSION="3.13"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${YELLOW}Starting environment setup...${NC}"

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo -e "${RED}uv is not installed. Installing uv...${NC}"
    curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | sh
fi

# Create new environment
echo -e "${YELLOW}Creating new Python environment: ${ENV_NAME}${NC}"
uv venv $ENV_NAME --python $PYTHON_VERSION

# Activate the environment
echo -e "${YELLOW}Activating environment...${NC}"
source $ENV_NAME/bin/activate

# Install common packages
# TODO: we should probably move these into requirements.txt
echo -e "${YELLOW}Installing common packages...${NC}"
uv pip install -r requirements.txt

# Verify installation
echo -e "${YELLOW}Verifying installations...${NC}"
python -c "import langchain"
echo -e "${GREEN}langchain \u2714${NC}" || echo -e "${RED}langchain installation failed.${NC}"
python -c "import langchain_anthropic"
echo -e "${GREEN}langchain_anthropic \u2714${NC}" || echo -e "${RED}langchain_anthropic installation failed.${NC}"
python -c "import langchain_community"
echo -e "${GREEN}langchain_community \u2714${NC}" || echo -e "${RED}langchain_community installation failed.${NC}"
python -c "import langchain_huggingface"
echo -e "${GREEN}langchain_huggingface \u2714${NC}" || echo -e "${RED}langchain_huggingface installation failed.${NC}"
python -c "import langchain_openai"
echo -e "${GREEN}langchain_openai \u2714${NC}" || echo -e "${RED}langchain_openai installation failed.${NC}"
python -c "import langchain_together"
echo -e "${GREEN}langchain_together \u2714${NC}" || echo -e "${RED}langchain_together installation failed.${NC}"
python -c "import numpy"
echo -e "${GREEN}numpy \u2714${NC}" || echo -e "${RED}numpy installation failed.${NC}"
python -c "import pandas"
echo -e "${GREEN}pandas \u2714${NC}" || echo -e "${RED}pandas installation failed.${NC}"
python -c "import pydantic"
echo -e "${GREEN}pydantic \u2714${NC}" || echo -e "${RED}pydantic installation failed.${NC}"
python -c "import pytest"
echo -e "${GREEN}pytest \u2714${NC}" || echo -e "${RED}pytest installation failed.${NC}"
python -c "import pytest_asyncio"
echo -e "${GREEN}pytest_asyncio \u2714${NC}" || echo -e "${RED}pytest_asyncio installation failed.${NC}"
python -c "import pytest_cov"
echo -e "${GREEN}pytest_cov \u2714${NC}" || echo -e "${RED}pytest_cov installation failed.${NC}"
python -c "import dotenv"
echo -e "${GREEN}python_dotenv \u2714${NC}" || echo -e "${RED}python_dotenv installation failed.${NC}"
python -c "import rag_run_validator"
echo -e "${GREEN}rag_run_validator \u2714${NC}" || echo -e "${RED}rag_run_validator installation failed.${NC}"
python -c "import sentencepiece"
echo -e "${GREEN}sentencepiece \u2714${NC}" || echo -e "${RED}sentencepiece installation failed.${NC}"
python -c "import together"
echo -e "${GREEN}together \u2714${NC}" || echo -e "${RED}together installation failed.${NC}"
python -c "import tqdm"
echo -e "${GREEN}tqdm \u2714${NC}" || echo -e "${RED}tqdm installation failed.${NC}"
python -c "import transformers"
echo -e "${GREEN}transformers \u2714${NC}" || echo -e "${RED}transformers installation failed.${NC}"
python -c "import typing_extensions"
echo -e "${GREEN}typing_extensions \u2714${NC}" || echo -e "${RED}typing_extensions installation failed.${NC}"

echo -e "${GREEN}All packages successfully installed!${NC}" || \
echo -e "${RED}Some packages failed to install. Please check the error messages above.${NC}"

echo -e "${GREEN}Environment setup complete!${NC}"
echo -e "${YELLOW}To activate the environment, run:${NC}"
echo -e "source ${ENV_NAME}/bin/activate"
echo -e "${YELLOW}To deactivate the environment, run:${NC}"
echo -e "deactivate"