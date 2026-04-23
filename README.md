# ikki

A CLI tool for interacting with local LLMs via vLLM.

## Installation

```bash
pip install -e .
```

## Usage

```bash
# Show version
ikki --version

# Send a message
ikki chat "Hello, world!"

# Ingest a file
ikki ingest /path/to/document.txt
```

## Configuration

Create a config file at `~/.config/ikki/config.yaml`:

```yaml
model_url: http://localhost:8000/v1
model_name: microsoft/Warewolf-1.0-7B-001
api_key: ""
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v
```

## License

MIT
