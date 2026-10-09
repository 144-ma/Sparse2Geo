"""Dataset-independent configuration and the fixed volume prediction entry."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from sparse2geo_stage1.config.datasets import VolumeDatasetConfig
from sparse2geo_stage1.workflow import initialize, load_experiment


class ReleaseCleanupTests(unittest.TestCase):
    def test_dataset_identity_must_be_explicit(self):
        with self.assertRaises(ValidationError) as error:
            VolumeDatasetConfig(data_dir='data', samples_per_class_training={0:1},
                                samples_per_class_validation={0:1})
        missing={e['loc'][0] for e in error.exception.errors()}
        self.assertTrue({'train_keys','test_keys','n_classes','image_pattern','label_pattern'} <= missing)

    def test_unrelated_volume_names_have_no_betaseg_fallback(self):
        config=VolumeDatasetConfig(data_dir='data', train_keys=['specimen_A'], test_keys=['specimen_B'],
            test_center_slices=[None],test_steppings=[1],test_half_depths=[0],
            predict_center_slices=[None],predict_half_depths=[0],seed=42,train_to_val_ratio=.85,
            n_classes=2,samples_per_class_training={0:2,1:2},samples_per_class_validation={0:2,1:2},
            image_pattern='{split}/raw/{key}.tif',label_pattern='{split}/labels/{key}.tif')
        paths=config.get_image_label_paths(['specimen_A','specimen_B'])
        self.assertEqual(paths['specimen_B'][0],Path('data/test/raw/specimen_B.tif'))
        self.assertEqual(config.test_center_slices,[None])

    def test_predict_uses_one_checkpoint_and_preserves_device_policy(self):
        from sparse2geo_stage1 import predict
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=initialize('urocell',root/'data',root/'run')
            exp,*_=load_experiment(run/'fullsdf/exp_config.yaml')
            ckpt=root/'chosen.ckpt';ckpt.write_bytes(b'placeholder; loader is mocked')
            model=SimpleNamespace(eval=lambda:None)
            with patch.object(predict.LVAEModel,'load_from_checkpoint',return_value=model) as load, \
                    patch.object(predict,'EPSSegDataModule') as dm, \
                    patch.object(predict,'PredictionWriterCallback'), \
                    patch.object(predict.torch.cuda,'device_count',return_value=2), \
                    patch.object(predict.L,'Trainer') as trainer:
                predict.predict_volume(exp,ckpt,batch_size=16)
            self.assertEqual(load.call_count,1)
            self.assertEqual(load.call_args.args[0],str(ckpt.resolve()))
            self.assertEqual(dm.call_args.kwargs['train_cfg'].test_batch_size,16)
            self.assertEqual(trainer.call_args.kwargs['devices'],'auto')
            self.assertEqual(trainer.call_args.kwargs['strategy'],'ddp')
            self.assertEqual(trainer.call_args.kwargs['precision'],'16-mixed')
            trainer.return_value.predict.assert_called_once_with(model=model,datamodule=dm.return_value,return_predictions=False)
            trainer.return_value.test.assert_not_called()

    def test_missing_checkpoint_fails_before_model_loading(self):
        from sparse2geo_stage1 import predict
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=initialize('betaseg',root/'data',root/'run')
            exp,*_=load_experiment(run/'initial/exp_config.yaml')
            with patch.object(predict.LVAEModel,'load_from_checkpoint') as load:
                with self.assertRaises(FileNotFoundError):predict.predict_volume(exp,root/'missing.ckpt')
                load.assert_not_called()


class PredictionCLITests(unittest.TestCase):
    def test_public_predict_dispatches_to_experiment_runner(self):
        import sys
        from sparse2geo_stage1.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=initialize('betaseg',root/'data',root/'run')
            checkpoint=root/'chosen.ckpt'
            checkpoint.write_bytes(b'placeholder; prediction is mocked')
            config=run/'fullsdf_predict/high_c4/exp_config.yaml'
            with patch.object(sys,'argv',['sparse2geo','predict','--experiment',str(config),
                    '--checkpoint',str(checkpoint),'--batch-size','16','--seed','42']), \
                    patch('sparse2geo_stage1.predict.predict_volume') as predict, \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            predict.assert_called_once()
            self.assertEqual(predict.call_args.args[0].config_yaml_path,config.resolve())
            self.assertEqual(predict.call_args.args[1],checkpoint.resolve())
            self.assertEqual(predict.call_args.kwargs['batch_size'],16)

    def test_raw_image_arguments_are_not_a_prediction_mode(self):
        import sys
        from sparse2geo_stage1.cli import main
        with patch.object(sys,'argv',['sparse2geo','predict','--experiment','example.yaml',
                '--checkpoint','model.ckpt','--image','raw.tif']), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code,2)
