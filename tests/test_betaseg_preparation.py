"""Protect the final 3D label reconstruction against slice-wise substitution."""
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi
import tifffile

spec=importlib.util.spec_from_file_location('prepare_betaseg',Path(__file__).resolve().parents[1]/'scripts/prepare_betaseg.py')
prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class BetaSegPreparationTests(unittest.TestCase):
    def test_open_3d_tunnel_is_not_filled_slice_by_slice(self):
        gt=np.zeros((7,7,7),dtype=np.int16)
        gt[:,1:6,1:6]=1
        gt[:,2:5,2:5]=2
        gt[3,3,3]=3
        result=prepare.make_exclusive_v1(gt,'volume')
        np.testing.assert_array_equal(result,gt)
        self.assertTrue(ndi.binary_fill_holes(gt[3]==1)[3,3])
        with self.assertRaises(ValueError):prepare.make_exclusive_v1(gt,'slice')

    def test_final_cli_defaults_and_rejection_of_old_modes(self):
        argv=['prepare_betaseg','--raw-root','raw','--out-clean','clean','--out-exclusive','exclusive']
        with patch('sys.argv',argv):
            args=prepare.parse_args()
        self.assertEqual((args.exclusive_fill_mode,args.outside_label),('volume',-1))
        for extra in (['--exclusive-fill-mode','slice'],['--outside-label','0']):
            with patch('sys.argv',argv+extra),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):prepare.parse_args()

    def test_output_labels_and_source_preserve_reconstruction_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);key='high_c1';raw=root/'raw'/key;raw.mkdir(parents=True)
            source=np.arange(343,dtype=np.uint16).reshape(7,7,7)
            membrane=np.zeros_like(source);membrane[1:6,1:6,1:6]=1
            nucleus=np.zeros_like(source);nucleus[2:5,2:5,2:5]=1
            granules=np.zeros_like(source);granules[3,3,3]=1;granules[1,1,1]=1
            mito=np.zeros_like(source);mito[3,3,3]=1;mito[1,1,2]=1
            for suffix,array in [('source',source),('membrane_full_mask',membrane),('nucleus_mask',nucleus),('granules',granules),('mitochondria_mask',mito)]:
                tifffile.imwrite(raw/f'{key}_{suffix}.tif',array)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare.process_key(root/'raw',root/'clean',root/'exclusive',key,False,'volume',-1)
            clean=tifffile.imread(root/'clean'/key/f'{key}_gt.tif')
            final=tifffile.imread(root/'exclusive'/key/f'{key}_gt.tif')
            self.assertEqual(clean[3,3,3],3)
            self.assertEqual(final[3,3,3],1)
            self.assertEqual(final[0,0,0],-1)
            self.assertEqual(final[1,1,1],2)
            self.assertEqual(final[1,1,2],3)
            np.testing.assert_array_equal(final,tifffile.imread(root/'exclusive'/key/f'{key}_gt_exclusive_v1.tif'))
            np.testing.assert_array_equal(source,tifffile.imread(root/'exclusive'/key/f'{key}_source.tif'))
