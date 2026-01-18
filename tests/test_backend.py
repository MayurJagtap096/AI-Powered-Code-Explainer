import pytest
from unittest.mock import MagicMock, patch
from app.backend import CodeExplainerBackend, ValidationError, ConfigurationError

# --- Fixtures ---

@pytest.fixture
def mock_backend():
    """Provides a backend instance with a mocked Hugging Face client."""
    with patch("app.backend.InferenceClient") as mock_client:
        with patch("app.backend.load_dotenv"):
            # Mock environment variable for the API key
            with patch("os.getenv", return_value="fake_token"):
                backend = CodeExplainerBackend()
                yield backend

# --- Tests for Language Detection ---

def test_detect_language_python(mock_backend):
    assert mock_backend._detect_language("script.py") == "Python"

def test_detect_language_js(mock_backend):
    assert mock_backend._detect_language("app.js") == "JavaScript"

def test_detect_language_unknown(mock_backend):
    assert mock_backend._detect_language("data.txt") == "Unknown"

# --- Tests for AST Parsing ---

def test_parse_python_valid(mock_backend):
    code = "def hello(): pass\nclass MyClass: pass"
    result = mock_backend._parse_python(code)
    assert result["valid"] is True
    assert "hello" in result["functions"]
    assert "MyClass" in result["classes"]

def test_parse_python_invalid(mock_backend):
    result = mock_backend._parse_python("invalid syntax (((((")
    assert result["valid"] is False
    assert "error" in result

def test_parse_js_valid(mock_backend):
    code = "function test() { var x = 1; } var y = 2;" 
    result = mock_backend._parse_js(code)
    assert result["valid"] is True
    assert "test" in result["functions"]
    
def test_parse_js_invalid(mock_backend):
    code = "func test() { var x = 1; } y = 2;" 
    result = mock_backend._parse_js(code)
    assert result["valid"] is False
    assert "error" in result
    
# --- Tests for Validation ---

def test_validate_inputs_empty(mock_backend):
    with pytest.raises(ValidationError, match="non-empty string"):
        mock_backend._validate_inputs("", "Python")

def test_validate_inputs_unsupported_lang(mock_backend):
    with pytest.raises(ValidationError, match="Unsupported language"):
        mock_backend._validate_inputs("print(1)", "C++")

def test_process_file_syntax_error(mock_backend):
    # No LLM call should happen if parsing fails
    result = mock_backend.process_file("syntax error!", "main.py")
    assert result["success"] is False
    assert "Syntax error" in result["error"]