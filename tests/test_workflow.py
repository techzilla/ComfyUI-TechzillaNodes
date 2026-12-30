import json
from pathlib import Path
import unittest


class RenderWorkflowTests(unittest.TestCase):
    def test_render_links(self):
        root = Path(__file__).resolve().parents[1]
        workflow = json.loads((root / "workflows" / "Session_Render_RelayVSR.json").read_text())
        nodes = {n["id"]: n for n in workflow["nodes"]}
        for link_id, source, out_slot, target, in_slot, socket_type in workflow["links"]:
            out = nodes[source]["outputs"][out_slot]
            dest = nodes[target]["inputs"][in_slot]
            self.assertIn(link_id, out["links"])
            self.assertEqual(dest["link"], link_id)
            self.assertEqual(out["type"], socket_type)
            self.assertEqual(dest["type"], socket_type)
        self.assertEqual(sum(n["type"] == "SaveVideo" for n in nodes.values()), 1)
        self.assertFalse(any(n["type"] == "TechzillaVideoSessionAppend" for n in nodes.values()))
