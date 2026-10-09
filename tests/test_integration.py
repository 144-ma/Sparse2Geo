"""Small synthetic fit -> checkpoint -> configured volume prediction; no scientific result claims."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import numpy as np
import tifffile
import yaml
import torch
import lightning as L
from sparse2geo_stage1.workflow import initialize,load_experiment,write_yaml
from sparse2geo_stage1.teacher import build_teacher
from sparse2geo_stage1 import predict as volume_prediction
from unittest.mock import patch
from sparse2geo_stage1.models import LVAEModel
from sparse2geo_stage1.dataloaders.datamodules import EPSSegDataModule


class IntegrationTests(unittest.TestCase):
    def test_tiny_fullsdf_fit_checkpoint_volume_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=initialize('betaseg',root/'data',root/'run')
            _,_,dc,_=load_experiment(run/'fullsdf/exp_config.yaml')
            rng=np.random.RandomState(42)
            for key,(image,label) in dc.get_image_label_paths(dc.train_keys).items():
                image.parent.mkdir(parents=True)
                raw=rng.randint(0,255,size=(8,80,80)).astype(np.uint8)
                gt=np.zeros_like(raw,dtype=np.int16)
                gt[:,:,40:]=1;gt[:,40:,:40]=2;gt[:,40:,40:]=3
                tifffile.imwrite(image,raw,photometric='minisblack')
                tifffile.imwrite(label,gt,photometric='minisblack')
                mask=root/f'{key}_mask.tif';tifffile.imwrite(mask,(gt==2).astype(np.uint8),photometric='minisblack')
                build_teacher(mask,run,key)
            exp,tc,dc,mc=load_experiment(run/'fullsdf/exp_config.yaml')
            tc.num_workers=0;tc.batch_size=8;tc.batches_per_pseudoepoch=1
            tc.test_batch_size=16;tc.teacher_patches_per_batch=2;tc.amp=False
            dc.samples_per_class_training={i:2 for i in range(4)}
            dc.samples_per_class_validation={i:2 for i in range(4)}
            mc.n_filters=8;mc.blocks_per_layer=1;mc.z_dims=[4,4,4];mc.grad_checkpoint=False
            for name,cfg in [('train',tc),('dataset',dc),('model',mc)]:
                value=cfg.model_dump(exclude={'config_yaml_path'})
                if name=='dataset':value['type']='VolumeDatasetConfig'
                if name=='model':value['type']='LVAEConfig'
                write_yaml(run/f'fullsdf/{name}.yaml',value)
            L.seed_everything(42,workers=True)
            dm=EPSSegDataModule(dc,tc)
            model=LVAEModel(mc,tc)
            trainer=L.Trainer(accelerator='cpu',devices=1,max_epochs=1,logger=False,
                enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,
                limit_train_batches=1,limit_val_batches=1,num_sanity_val_steps=0)
            trainer.fit(model,datamodule=dm)
            self.assertIn('val_full/dice_score_mean',trainer.callback_metrics)
            ckpt=root/'smoke.ckpt';trainer.save_checkpoint(ckpt)
            key=dc.test_keys[0]
            image,label=dc.get_image_label_paths([key])[key]
            image.parent.mkdir(parents=True,exist_ok=True)
            tifffile.imwrite(image,raw[:1,:66,:66],photometric='minisblack')
            gt=np.zeros((1,66,66),dtype=np.int16)
            gt[0,32,32]=-1
            tifffile.imwrite(label,gt,photometric='minisblack')
            pred_dir=run/'fullsdf_predict'/key
            for name in ['train','model']:
                write_yaml(pred_dir/f'{name}.yaml',yaml.safe_load((run/f'fullsdf/{name}.yaml').read_text()))
            pred_exp,*_=load_experiment(pred_dir/'exp_config.yaml')
            # Exercise the production loader and writer on CPU; production GPU policy is unchanged.
            trainer_class=L.Trainer
            def cpu_trainer(**kwargs):
                kwargs.update(accelerator='cpu',devices=1,strategy='auto',precision=32,
                              logger=False,enable_progress_bar=False,enable_model_summary=False)
                return trainer_class(**kwargs)
            with patch.object(volume_prediction.L,'Trainer',side_effect=cpu_trainer):
                volume_prediction.predict_volume(pred_exp,ckpt,batch_size=4)
            output=pred_exp.outputs_dir/'predictions'/ckpt.stem/f'{key}.tif'
            pred=tifffile.imread(output)
            self.assertEqual(pred.shape,(1,66,66))
            self.assertEqual(int((pred!=-1).sum()),3)
            self.assertEqual(int(pred[0,32,32]),-1)
            self.assertTrue(set(np.unique(pred[pred!=-1]))<={0,1,2,3})


if __name__=='__main__':unittest.main()
