"""Whole-well splits: exact counts, stable identities and reviewed exports."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
import lasio
import numpy as np
from PyQt5 import QtWidgets as Q
from seismic_inversion.viewer.core import automatic_well_split
import test_viewer_resampling as ui_fixture


class SplitTests(unittest.TestCase):
    def test_exact_counts_reproducibility_and_table_order(self):
        keys = [f'well_{i:02d}.las' for i in range(20)]
        for mode, amounts, expected in [('percent', [70, 15, 15], [14, 3, 3]),
                                         ('count', [12, 4, 4], [12, 4, 4])]:
            with self.subTest(mode=mode):
                labels = automatic_well_split(keys, amounts, mode, 42)
                counts = Counter(labels)
                self.assertEqual([counts[name] for name in ('train', 'val', 'test')], expected)
                self.assertEqual(labels, automatic_well_split(keys, amounts, mode, 42))
                self.assertNotEqual(labels, automatic_well_split(keys, amounts, mode, 43))
                reversed_labels = automatic_well_split(keys[::-1], amounts, mode, 42)
                self.assertEqual(dict(zip(keys, labels)), dict(zip(keys[::-1], reversed_labels)))
                groups = [set(np.flatnonzero(np.array(labels) == split)) for split in ('train', 'val', 'test')]
                self.assertEqual(set.union(*groups), set(range(20)))
                self.assertTrue(all(not groups[a] & groups[b] for a, b in [(0, 1), (0, 2), (1, 2)]))

    def test_small_populations_and_invalid_requests(self):
        self.assertEqual(Counter(automatic_well_split(['a', 'b', 'c'], [70, 15, 15])), dict(train=1, val=1, test=1))
        for keys, amounts, mode in [(['a', 'b'], [70, 15, 15], 'percent'),
                                     (['a', 'A', 'c'], [1, 1, 1], 'count'),
                                     (['a', 'b', 'c'], [70, 20, 20], 'percent'),
                                     (['a', 'b', 'c'], [80, 20, 0], 'percent'),
                                     (['a', 'b', 'c'], [2, 1, 1], 'count'),
                                     (['a', 'b', 'c'], [1.5, .5, 1], 'count')]:
            with self.subTest(keys=keys, amounts=amounts), self.assertRaises(ValueError):
                automatic_well_split(keys, amounts, mode)

    def test_ui_ignored_wells_manual_revision_and_export_provenance(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer, paths = ui_fixture.ResamplingTests().make_viewer(root)
            try:
                # A well without the requested property may stay visible in the
                # table, but excluding it must not prevent training export.
                las = lasio.LASFile()
                las.append_curve('DEPT', [100, 101, 102], unit='m')
                las.append_curve('Time', [0, 1, 2], unit='ms')
                ignored = root / 'ignored.las'
                las.write(str(ignored), version=2)
                viewer.add_well_paths([str(ignored)])
                viewer.wells.cellWidget(3, 3).setCurrentText('ignorar')
                viewer.resample_enabled.setChecked(True)
                self.assertTrue(viewer.export_button.isEnabled())
                viewer.split_seed.setValue(77)
                viewer.apply_automatic_split()
                self.assertEqual(Counter(viewer.wells.cellWidget(row, 3).currentText() for row in range(3)), dict(train=1, val=1, test=1))
                self.assertEqual(viewer.wells.cellWidget(3, 3).currentText(), 'ignorar')
                self.assertIn('Ignorados: 1', viewer.split_summary.text())
                self.assertEqual(viewer.wells.item(1, 0).checkState(), 0)  # Plot visibility is unaffected.
                assignments = viewer.split_assignments()
                viewer.apply_automatic_split()
                self.assertEqual(assignments, viewer.split_assignments())
                viewer.split_mode.setCurrentIndex(1)
                viewer.split_amounts[0].setValue(2)  # Invalid total: 4, with only 3 eligible.
                with patch.object(Q.QMessageBox, 'warning') as warning:
                    viewer.apply_automatic_split()
                    warning.assert_called_once()
                self.assertEqual(assignments, viewer.split_assignments())
                viewer.split_amounts[0].setValue(1)
                viewer.apply_automatic_split()
                self.assertEqual(viewer._split_plan['mode'], 'count')
                self.assertEqual(viewer._split_plan['requested'], [1, 1, 1])
                first, second = [viewer.wells.cellWidget(row, 3).currentText() for row in (0, 1)]
                viewer.wells.cellWidget(0, 3).setCurrentText(second)
                viewer.wells.cellWidget(1, 3).setCurrentText(first)
                # Editing the seed field alone does not rewrite the applied split.
                viewer.split_seed.setValue(123)
                output, metadata = ui_fixture.ResamplingTests().export(viewer, root)
                self.assertEqual(metadata['seed'], 77)
                self.assertEqual(metadata['split_generation']['seed'], 77)
                self.assertTrue(metadata['split_generation']['modified_after_assignment'])
                self.assertEqual(len(metadata['wells']), 3)
                self.assertNotIn(str(ignored), [well['path'] for well in metadata['wells']])
                self.assertEqual(np.load(output / 'labeled_impedance.npy').shape[0], 3)
                for split in ('train', 'val', 'test'):
                    indices = np.load(output / f'{split}_idxs.npy')
                    self.assertEqual(len(indices), 1)
                    self.assertEqual(metadata['wells'][indices[0]]['split'], split)
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
