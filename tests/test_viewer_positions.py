"""Petrel position parsing and fallback behavior, without opening a survey."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
import lasio
from PyQt5 import QtWidgets as Q
from seismic_inversion.viewer.core import read_well_positions, position_for_well, well_xy
from seismic_inversion.viewer.app import Viewer


class WellPositionTests(unittest.TestCase):
    def positions_file(self, root, rows=None):
        path = root / 'wells_positions'
        # Reordered columns, multiword quoted fields, and bottom-hole coordinates
        # deliberately different from the surface coordinates.
        path.write_text('# Unit in X and Y direction: m\nVERSION 1\nBEGIN HEADER\n'
                        'UWI\nSurface Y\nName\nWell datum description\nSurface X\nBottom hole X\nBottom hole Y\nEND HEADER\n'
                        + (rows if rows is not None else '"" 7516707 "INJ010" "Kelly bushing" 356265 1 2\n"" 7515992 "INJ003" "Kelly bushing" 355709 3 4\n'), encoding='utf-8')
        return path

    def write_las(self, root, filename, name, xy=None):
        las = lasio.LASFile()
        las.well.WELL = name
        if xy is not None:
            las.well.append(lasio.HeaderItem('X', 'm', xy[0]))
            las.well.append(lasio.HeaderItem('Y', 'm', xy[1]))
        las.append_curve('DEPT', [100, 101], unit='m')
        las.append_curve('Time', [1000, 1001], unit='ms')
        las.append_curve('Ip2013', [10, 20])
        path = root / filename
        las.write(str(path), version=2)
        return str(path)

    def test_named_columns_and_well_matching(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            positions = read_well_positions(self.positions_file(root))
            self.assertEqual(positions['inj010'], (356265, 7516707))
            las = lasio.LASFile(); las.well.WELL = ' inj010 '
            self.assertEqual(position_for_well(positions, las, 'other.las'), positions['inj010'])
            las.well.WELL = ''
            self.assertEqual(position_for_well(positions, las, 'INJ003.las'), positions['inj003'])
            self.assertIsNone(position_for_well(positions, las, 'missing.las'))
            las.well.append(lasio.HeaderItem('X', 'm', -999.25))
            las.well.append(lasio.HeaderItem('Y', 'm', 7516707))
            self.assertIsNone(well_xy(las))

    def test_invalid_positions_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for rows in ['"" 20 "A" "" -999 1 2\n', '"" 20 "A" "" nan 1 2\n',
                         '"" 20 "A" "" 10 1\n', '"" 20 "A" "" 10 1 2\n"" 30 "a" "" 15 1 2\n']:
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    read_well_positions(self.positions_file(root, rows))

    def test_ui_positions_before_and_after_las(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            positions = self.positions_file(root)
            paths = [self.write_las(root, 'renamed.las', 'INJ010'),
                     self.write_las(root, 'INJ003.las', 'INJ003', (123, 456)),
                     self.write_las(root, 'unknown.las', 'unknown')]
            for before in (False, True):
                viewer = Viewer()
                if before:
                    viewer.apply_positions_file(positions)
                viewer.add_well_paths(paths)
                if not before:
                    filled, missing = viewer.apply_positions_file(positions)
                    self.assertEqual(filled, 1)
                    self.assertEqual(missing, ['unknown'])
                self.assertEqual(float(viewer.wells.item(0, 1).text()), 356265)
                self.assertEqual(float(viewer.wells.item(0, 2).text()), 7516707)
                self.assertEqual(float(viewer.wells.item(1, 1).text()), 123)
                self.assertEqual(viewer.wells.item(2, 1).text(), '')
                viewer.wells.item(0, 1).setText('99')
                viewer.apply_positions_file(positions)
                self.assertEqual(viewer.wells.item(0, 1).text(), '99')
                viewer.timer.stop()
                viewer.close()


if __name__ == '__main__':
    unittest.main()
