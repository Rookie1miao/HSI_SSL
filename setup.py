# !/usr/bin/env python
# -*-coding:utf-8 -*-
"""Editable install: pip install -e . from this directory."""

from setuptools import setup, find_packages

setup(
    name="hsi_ssl",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.8",
)
