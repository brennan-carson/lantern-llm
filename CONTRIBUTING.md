## Contributing

Lantern is currently being built in public as a solo project during Phase 1-6 of development.

### Development Phases

Currently in **Phase 1: Research & Foundation**

If you're interested in contributing later phases, watch this space.

### Setting Up Development Environment

```bash
# Clone repo
git clone https://github.com/yourusername/lantern.git
cd lantern

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/

# Format code
black lantern/ tests/

# Lint code
flake8 lantern/ tests/
```

### Project Structure

```
lantern/
├── lantern/           # Main package
│   ├── __init__.py
│   ├── quantizer.py   # Core quantization logic
│   ├── backends/      # Device-specific backends
│   └── utils/         # Utilities
├── examples/          # Example usage
├── tests/            # Test suite
├── docs/             # Documentation
├── research/         # Research notes and papers
└── README.md
```

### Code Style

- Python 3.9+
- PEP 8 compliant (use `black` for formatting)
- Type hints where possible
- Docstrings for all public functions

### Reporting Issues

If you find bugs or have suggestions:
1. Check existing issues first
2. Create detailed issue with:
   - What you expected
   - What actually happened
   - Steps to reproduce
   - Your environment (Python version, OS, device)

### Questions?

Feel free to open an issue for questions or discussions!
