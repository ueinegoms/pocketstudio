#!/usr/bin/env python3
"""Launch PocketStudio."""
import sys
import os

# Ensure we run from the project root so relative imports work
sys.path.insert(0, os.path.dirname(__file__))

from pocketstudio.main import main

if __name__ == '__main__':
    main()
