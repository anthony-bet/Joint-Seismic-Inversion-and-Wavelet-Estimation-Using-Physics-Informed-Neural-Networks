"""Guard delayed activation, process checks and validation-only pilot selection."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location('auto_workflow', Path.cwd()/'scripts/auto-loss-workflow-4d.py')
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class WorkflowTests(unittest.TestCase):
    def test_read_only_process_query(self):
        self.assertTrue(workflow.pid_alive(os.getpid()))
        self.assertFalse(workflow.pid_alive(2147483647))

    def test_waits_for_verified_cumulative_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow.save_json(root/'status.json', {'stage': 'training', 'pid': os.getpid()})
            self.assertFalse(workflow.previous_complete(root))
            workflow.save_json(root/'status.json', {'stage': 'failed'})
            with self.assertRaises(RuntimeError):
                workflow.previous_complete(root)
            (root/'prediction/segy').mkdir(parents=True)
            workflow.save_json(root/'status.json', {'stage': 'complete'})
            workflow.save_json(root/'prediction/metadata.json', {'complete': True})
            export = dict(complete=True, products=dict(time_shift_ms=dict(verified=False)))
            workflow.save_json(root/'prediction/segy/manifest.json', export)
            with self.assertRaises(RuntimeError):
                workflow.previous_complete(root)
            export['products']['time_shift_ms']['verified'] = True
            workflow.save_json(root/'prediction/segy/manifest.json', export)
            self.assertTrue(workflow.previous_complete(root))

    def test_activation_preserves_intervening_edits_and_backs_up(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preparation, output = root/'prepared', root/'output'
            preparation.mkdir(); output.mkdir()
            target = root/'module.py'
            target.write_text('original', encoding='utf-8')
            (preparation/'module.py').write_text('new', encoding='utf-8')
            manifest = dict(original_hashes={'module.py': workflow.digest(target)},
                            prepared_hashes={'module.py': workflow.digest(preparation/'module.py')})
            workflow.save_json(preparation/'activation_manifest.json', manifest)
            target.write_text('researcher edit', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                workflow.activate(root, preparation, output)
            self.assertEqual(target.read_text(), 'researcher edit')
            target.write_text('original', encoding='utf-8')
            workflow.activate(root, preparation, output)
            self.assertEqual(target.read_text(), 'new')
            self.assertEqual((output/'activation_backup/module.py').read_text(), 'original')
            self.assertEqual(json.loads((output/'activation.json').read_text())['activated_hashes'],
                             manifest['prepared_hashes'])

    def test_selection_is_honest_when_fixed_control_wins(self):
        records = [dict(method=method, seed=seed, validation=dict(selection_loss=score))
                   for method, score in [('fixed', 1.), ('dwa', 2.), ('relobralo', 3.)]
                   for seed in (31, 73)]
        selection = workflow.choose_method(records)
        self.assertEqual(selection['selected'], 'dwa')
        self.assertFalse(selection['adaptive_beats_fixed'])
        self.assertFalse(selection['reference_shift_used'])
        self.assertFalse(selection['test_labels_used_for_selection'])
        with self.assertRaises(ValueError):
            workflow.choose_method(records[:-1])


if __name__ == '__main__':
    unittest.main()
