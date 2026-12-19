"""Позволяет запускать тесты из корня репозитория:

    python -m unittest discover -s tests -v

Добавляет каталог tests/ и каталог src/ в sys.path, чтобы импортировать
parser/quantizer/tools тем же способом, каким их импортирует run.py.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.abspath(os.path.join(_HERE, "..", "src"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
