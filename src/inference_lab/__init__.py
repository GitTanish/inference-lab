"""Inference Lab: a hands-on local LLM inference playground.

The project deliberately keeps the layers visible:

    GGUF file -> llama.cpp engine -> HTTP server -> this Python client

Each module maps to one layer so you can open it, read it, and change it.
"""

__version__ = "0.1.0"
