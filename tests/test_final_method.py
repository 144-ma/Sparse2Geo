"""Guard the released method against accidental reintroduction of old modes."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch
from pydantic import ValidationError

from sparse2geo_stage1.config.models import LVAEConfig
from sparse2geo_stage1.config.train import TrainConfig
from sparse2geo_stage1.workflow import initialize, load_experiment


class FinalMethodTests(unittest.TestCase):
    def test_removed_training_options_fail_explicitly(self):
        for field, value in [('dense_patch_label_mode', 'full'), ('center_ce_aux_weight', 1),
                             ('use_teacher_v3_sdf', False), ('initial_threshold', .9),
                             ('teacher_sdf_loss_weight', .4)]:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                TrainConfig(**{field: value})
        for phase in ('initial', 'fullsdf'):
            config = TrainConfig(phase=phase)
            self.assertEqual(config.geometry_enabled, phase == 'fullsdf')
            self.assertEqual(config.teacher_sdf_loss_weight, .05)
            self.assertNotIn('teacher_sdf_loss_weight', config.model_dump())

    def test_old_architecture_and_dataset_modes_are_rejected(self):
        for field, value in [('seg_features', 'bu'), ('conv_mult', 3),
                             ('training_mode', 'semisupervised'), ('mask_strategy', 2)]:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                LVAEConfig(**{field: value})
        with tempfile.TemporaryDirectory() as tmp:
            run = initialize('betaseg', Path(tmp)/'data', Path(tmp)/'run')
            dataset = run/'initial/dataset.yaml'
            with dataset.open('a', encoding='utf-8') as f:
                f.write('mode: semisupervised\n')
            with self.assertRaises(ValidationError):
                load_experiment(run/'initial/exp_config.yaml')

    def test_auxiliary_probability_head_is_required_by_kl(self):
        from sparse2geo_stage1.models import LVAEModel
        torch.manual_seed(42)
        model = LVAEModel(LVAEConfig(n_filters=8, blocks_per_layer=1,
            z_dims=[4,4,4], grad_checkpoint=False), TrainConfig()).eval()
        output = model(torch.randn(2,1,64,64), torch.tensor([0,2]), validation_mode=True)
        output['kl'].backward()
        gradients = [p.grad for p in model.model.segmentation_head.parameters()]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in gradients))

    def test_fixed_geometry_recipe_and_target_class(self):
        from sparse2geo_stage1 import aggregation
        package = ModuleType('segment3D');package.__path__ = []
        parameters = ModuleType('segment3D.parameters')
        backend = ModuleType('segment3D.usegment3d')
        filters = ModuleType('segment3D.filters')
        parameters.get_2D_to_3D_aggregation_params = lambda: {
            'indirect_method':{}, 'gradient_descent':{}, 'postprocess_binary':{}}
        calls = {}
        def aggregate(**kwargs):
            calls.update(kwargs)
            binary = kwargs['segmentations'][0] > 0
            return binary.astype(np.uint16), (binary.astype(np.float32), None)
        backend.aggregate_2D_to_3D_segmentation_indirect_method = aggregate
        filters.remove_small_labels = lambda labels, min_size: labels
        modules = {'segment3D':package, 'segment3D.parameters':parameters,
                   'segment3D.usegment3d':backend, 'segment3D.filters':filters}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pred=np.zeros((5,12,14),np.int16);pred[:,2:10,3:12]=3
            tifffile.imwrite(root/'pred.tif',pred,photometric='minisblack')
            argv=['aggregate','--pred',str(root/'pred.tif'),'--output-dir',str(root/'out'),'--class-id','3']
            with patch.dict(sys.modules,modules), patch.object(sys,'argv',argv), \
                    patch.object(aggregation,'save_mid_slice_viz'), contextlib.redirect_stdout(io.StringIO()):
                aggregation.main()
                with self.assertRaises(FileExistsError):aggregation.main()
            self.assertEqual([v.shape for v in calls['segmentations']],[(5,12,14),(12,5,14),(14,5,12)])
            self.assertEqual(calls['params']['indirect_method'],{'dtform_method':'cellpose_skel','smooth_skel_sigma':1.})
            self.assertEqual(calls['params']['gradient_descent'],{'gradient_decay':.25,'n_iter':250,'momenta':.98,'debug_viz':False})
            self.assertEqual(calls['params']['postprocess_binary'],{'remove_small_objects':64,'binary_fill_holes':True})
            np.testing.assert_array_equal(tifffile.imread(root/'out/pred_binary.tif'),pred==3)
