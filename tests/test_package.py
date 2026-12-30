"""Smoke-test the package layout without requiring an installed ComfyUI."""

import importlib.util
from pathlib import Path
import sys
import unittest


class PackageLayoutTests(unittest.TestCase):
    def test_custom_node_entrypoint(self):
        root = Path(__file__).resolve().parents[1]
        name = "_techzilla_nodes_smoke_test"
        spec = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)]
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            self.assertIsInstance(module.NODE_CLASS_MAPPINGS, dict)
            self.assertEqual(len(module.NODE_CLASS_MAPPINGS), 7)
            self.assertEqual(set(module.NODE_CLASS_MAPPINGS), set(module.NODE_DISPLAY_NAME_MAPPINGS))
            self.assertIsInstance(module.NODE_DISPLAY_NAME_MAPPINGS, dict)
            self.assertTrue((root / module.WEB_DIRECTORY).is_dir())
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key)


if __name__ == "__main__":
    unittest.main()
