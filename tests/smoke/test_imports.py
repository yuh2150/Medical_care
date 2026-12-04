from __future__ import annotations

import importlib


def test_new_api_module_imports_without_agents_package():
    module = importlib.import_module("medical_ai.api.main")
    assert callable(module.create_app)
