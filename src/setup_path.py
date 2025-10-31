# src/setup_path.py
import sys
import os

def add_project_root():
    """
    Ensures that the project root (the parent of 'src') is on sys.path.
    This allows imports like 'from src.module import ...' to always work.
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if project_root not in sys.path:
        sys.path.append(project_root)
    return project_root
