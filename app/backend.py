import os
import ast
import re
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from huggingface_hub import InferenceClient
from pyjsparser import parse as js_parse
from dotenv import load_dotenv
import sys

# --------------------------------------------------
# Setup
# --------------------------------------------------
load_dotenv()
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))
logger = logging.getLogger("CodeExplainer")

SUPPORTED_LANGUAGES = {
    ".py": "Python",
    ".js": "JavaScript"
}

# Custom exceptions for error handling
class ConfigurationError(Exception):
    pass

class ValidationError(Exception):
    pass


# --------------------------------------------------
# Backend
# --------------------------------------------------
class CodeExplainerBackend:
    """Backend helper that parses code and interacts with an LLM.

    Responsibilities:
    - Validate and parse incoming source files (Python/JS).
    - Build prompts and call the HF InferenceClient for explanations
      and code optimization.
    - Provide small utilities used by the Streamlit frontend.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("HF_TOKEN")
        if not self.api_key:
            logger.error("HF_TOKEN missing in environment")
            raise ConfigurationError("HF_TOKEN missing in environment")

        # Setting up model
        self.repo_id = os.getenv("HF_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct")

        try:
            self.client = InferenceClient(model=self.repo_id, token=self.api_key, timeout=30)
        except Exception as e:
            logger.exception("Failed to initialize InferenceClient")
            raise ConfigurationError(f"Failed to initialize InferenceClient: {e}")

    # --------------------------------------------------
    # Utils
    # --------------------------------------------------
    def _detect_language(self, file_path: str) -> str:
        # Determine programming languauge from a file path
        return SUPPORTED_LANGUAGES.get(Path(file_path).suffix.lower(), "Unknown")

    # --------------------------------------------------
    # AST Parsing
    # --------------------------------------------------
    def _parse_python(self, code: str) -> Dict[str, Any]:
        logger.info("Parsing Python code")
        # Use Python's AST module to gather a few useful pieces of metadata.
        # We intentionally only surface high-level info (functions, classes,
        # and import names) rather than a full AST to keep the UI concise.
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            logger.debug("Python parse error: %s", e)
            return {"valid": False, "error": str(e)}

        return {
            "valid": True,
            "functions": [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)],
            "classes": [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)],
            "imports": [
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            ],
        }

    def _parse_js(self, code: str) -> Dict[str, Any]:
        logger.info("Parsing JavaScript code")
        # The JS parser returns a nested structure. We recursively walk it
        # to collect class names, top-level function declarations, and imports.
        try:
            tree = js_parse(code)
            metadata = {"valid": True, "classes": [], "functions": [], "imports": []}

            def walk(node):
                if not isinstance(node, (dict, list)): return
                
                if isinstance(node, dict):
                    node_type = node.get('type')
                    # Classes
                    if node_type == 'ClassDeclaration':
                        metadata["classes"].append(node['id']['name'])
                    # Standalone Functions
                    elif node_type == 'FunctionDeclaration':
                        metadata["functions"].append(node['id']['name'])
                    # Class Methods
                    elif node_type == 'MethodDefinition':
                        metadata["functions"].append(f"Method: {node['key']['name']}")
                    # Imports
                    elif node_type == 'ImportDeclaration':
                        metadata["imports"].append(node['source']['value'])
                    
                    for val in node.values(): walk(val)
                else:
                    for item in node: walk(item)

            walk(tree)
            metadata["valid"] = True
            return metadata
        except Exception as e:
            logger.debug("JS parse error: %s", e)
            return {"valid": False, "error": str(e)}

    # --------------------------------------------------
    # Main API
    # --------------------------------------------------
    def _validate_inputs(self, file_content: str, language: str) -> None:
        logger.info("Validating inputs")
        if not isinstance(file_content, str) or not file_content.strip():
            raise ValidationError("`file_content` must be a non-empty string")

        if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES.values():
            raise ValidationError(f"Unsupported language '{language}'. Supported: {list(SUPPORTED_LANGUAGES.values())}")

    def process_file(self, file_content: str, file_name: str, max_retries=3) -> Dict[str, Any]:
        logger.info("Processing file: %s", file_name)
        # Top-level method used by the frontend: runs validation, extracts
        # lightweight metadata, and requests an explanatory response from the LLM.
        language = self._detect_language(file_name)

        try:
            self._validate_inputs(file_content, language)
        except ValidationError as ve:
            return {"success": False, "error": str(ve)}

        # Parse Metadata
        if language == "Python":
            meta = self._parse_python(file_content)
        else:
            meta = self._parse_js(file_content)

        if not meta.get("valid", True):
            return {"success": False, "error": f"Syntax error: {meta.get('error')}"}

        system_instruction = (
            "You are a technical educator. Your goal is to explain code structure consistently. "
            "Make use of format mentioned below to generate the response:\n"
            "1. **Overview**: One sentence on what the code does.\n"
            "2. **Key Logic**: Two sentences on the main logic flow.\n"
            "3. **Result**: One sentence on the expected output or effect."
            "4. **Complexity**: One sentence on the time and space complexity of the code."
        )

        user_prompt = (
            f"Explain this {language} code.\n"
            f"Context: {json.dumps(meta)}\n\n"
            f"CODE:\n{file_content}"
        )
        logger.info("Sending request to LLM")
        try:
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt}
                ], 
                max_tokens=500,
                temperature=0.1 
            )
            explanation = response.choices[0].message.content.strip()
            logger.info("Received response from LLM: %s", response)
            return {
                "success": True, 
                "language": language, 
                "metadata": meta, 
                "explanation": explanation
            }

        except Exception as e:
            logger.exception("LLM request failed")
            return {"success": False, "error": f"LLM error: {e}"}

    def optimize_code(self, file_content: str, language: str, max_retries=3) -> Dict[str, Any]:
        logger.info("Optimizing code for language: %s", language)

        try:
            self._validate_inputs(file_content, language)
        except ValidationError as ve:
            return {"success": False, "error": str(ve)}

        system_instruction = (
            "You are an expert software engineer. "
            "Return ONLY the optimized source code inside a single Markdown code block. "
            "Do not include any explanations before or after the code block."
        )

        user_prompt = f"Optimize this {language} code:\n\n{file_content}"

        try:
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=1500,
                temperature=0.0
            )
            
            raw_content = response.choices[0].message.content.strip()
            
            code_match = re.search(r"```(?:\w+)?\s*\n?([\s\S]*?)\n?```", raw_content)            

            if code_match:
                optimized = code_match.group(1).strip()
            else:
                optimized = raw_content
            
            if not optimized:
                return {"success": False, "error": "LLM returned empty code."}

            optimized = optimized.replace("```python", "").replace("```javascript", "").replace("```", "").strip()
            logger.info("Token usage: %s", getattr(response, "usage", None))
            logger.info("Optimization response: %s", optimized)

            return {"success": True, "optimized": optimized}

        except Exception as e:
            logger.exception("LLM optimization request failed")
            return {"success": False, "error": str(e)}

# --------------------------------------------------
# CLI
# --------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backend.py <source-file>")
        sys.exit(1)

    source_path = Path(sys.argv[1])

    if not source_path.exists() or not source_path.is_file():
        print(f"File not found: {source_path}")
        sys.exit(2)

    content = source_path.read_text(encoding='utf-8')

    try:
        backend = CodeExplainerBackend()
        result = backend.process_file(content, source_path.name)
        print(json.dumps(result, indent=2))

    except ConfigurationError as ce:
        logger.error("Configuration error: %s", ce)
        print(f"Configuration error: {ce}")
        sys.exit(4)
        
    except Exception as e:
        logger.exception("Unexpected error in CLI")
        print(f"Unexpected error: {e}")
        sys.exit(5)
