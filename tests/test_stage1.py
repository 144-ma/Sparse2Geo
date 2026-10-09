from __future__ import annotations
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import tifffile
import torch
import yaml

from sparse2geo_stage1.workflow import initialize, load_experiment, check_data
from sparse2geo_stage1.sdf import mask_to_sdf
from sparse2geo_stage1.teacher import build_teacher
from sparse2geo_stage1.evaluate import evaluate
from sparse2geo_stage1.dataloaders.datasets import PredictionDataset, SparsePatchDataset
from sparse2geo_stage1.dataloaders.prediction import ReflectPredictionDataset

ROOT=Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_final_profiles_and_disjoint_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            for profile in ('betaseg','urocell'):
                r=initialize(profile,Path(tmp)/'data',Path(tmp)/profile)
                _,t,d,m=load_experiment(r/'fullsdf/exp_config.yaml')
                self.assertEqual((t.teacher_sdf_loss_weight,t.teacher_sdf_seg_consistency_weight),(.05,.05))
                self.assertTrue(t.geometry_enabled)
                self.assertEqual(set(d.train_keys)&set(d.test_keys),set())
                _,it,idd,_=load_experiment(r/'initial/exp_config.yaml')
                self.assertFalse(it.geometry_enabled)
                self.assertEqual(d.cache_dir,idd.cache_dir)
                self.assertEqual(m.n_components,d.n_classes)
                key=d.train_keys[0]
                _,_,p,_=load_experiment(r/'initial_predict'/key/'exp_config.yaml')
                self.assertEqual(p.predict_center_slices,[None])
                self.assertEqual(p.get_image_label_paths([key])[key],d.get_image_label_paths([key])[key])

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'run';initialize('betaseg',tmp,r)
            with self.assertRaises(FileExistsError):initialize('betaseg',tmp,r)

    def test_unknown_loss_field_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=initialize('betaseg',tmp,Path(tmp)/'run')
            f=r/'fullsdf/train.yaml';f.write_text(f.read_text()+'teacher_sdf_loss_weigth: 0.5\n')
            with self.assertRaises(ValueError):load_experiment(r/'fullsdf/exp_config.yaml')

    def test_data_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=initialize('betaseg',Path(tmp)/'data',Path(tmp)/'run')
            _,_,d,_=load_experiment(r/'initial/exp_config.yaml')
            for image,label in d.get_image_label_paths(d.train_keys).values():
                image.parent.mkdir(parents=True)
                tifffile.imwrite(image,np.ones((4,70,70),np.uint8),photometric='minisblack')
                tifffile.imwrite(label,np.zeros((4,70,70),np.int16),photometric='minisblack')
            self.assertEqual(len(check_data(r/'initial/exp_config.yaml')),3)
            label.write_bytes(b'not a tiff')
            with self.assertRaises(Exception):check_data(r/'initial/exp_config.yaml')


class GeometryTests(unittest.TestCase):
    def test_sdf_sign_and_scale(self):
        mask=np.zeros((9,41,41),np.uint8);mask[2:7,10:31,10:31]=1
        sdf=mask_to_sdf(mask)
        self.assertEqual(sdf.dtype,np.float32)
        self.assertTrue(np.all(sdf[mask>0]>0) and np.all(sdf[mask==0]<0))
        self.assertGreater(sdf.max(),1);self.assertLessEqual(np.abs(sdf).max(),16)

    def test_teacher_save_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'agg.tif';m=np.zeros((5,9,9),np.uint8);m[1:4,2:7,2:7]=1
            tifffile.imwrite(p,m,photometric='minisblack')
            record=build_teacher(p,tmp,'sample')
            sdf=tifffile.imread(Path(tmp)/'teacher_sdfs/sample/sample_class2_teacher_sdf.tif')
            np.testing.assert_array_equal(sdf,mask_to_sdf(m))
            self.assertEqual(record['shape_zyx'],[5,9,9])
            with self.assertRaises(FileExistsError):build_teacher(p,tmp,'sample')

    def test_identical_surface_metrics(self):
        g=np.zeros((8,12,12),np.int16);g[2:6,3:9,3:9]=1
        rows=evaluate(g,g,2,0)
        self.assertEqual(rows[1]['dice'],1)
        self.assertEqual(rows[1]['assd'],0)
        self.assertEqual(rows[1]['hd95'],0)
        self.assertEqual(rows[1]['surface_dice_t1'],1)

    def test_ignore_domain_and_missing_predictions(self):
        g=np.zeros((5,10,10),np.int16);g[:,0,:]=-1
        p=g.copy();p[:,1,:]=1
        self.assertEqual(evaluate(g,p,2,2,geometry=False)[0]['dice'],1)
        p[:,4,4]=-1
        with self.assertRaises(ValueError):evaluate(g,p,2,2)

    def test_empty_class_semantics(self):
        g=np.zeros((5,8,8),np.int16)
        self.assertEqual(evaluate(g,g,2,0,empty='one')[1]['dice'],1)
        self.assertIsNone(evaluate(g,g,2,0,empty='nan')[1]['dice'])


class CoordinateTests(unittest.TestCase):
    def test_reflect_padding_center_matches_raw(self):
        image=np.arange(2*8*10).reshape(2,8,10).astype(np.float32)
        labels=np.zeros_like(image,dtype=np.int16)
        ds=ReflectPredictionDataset(images={'x':image},labels={'x':labels},patch_size=4)
        self.assertEqual(len(ds),image.size)
        for i in [0,9,10,len(ds)-1]:
            patch,_,_,coords,_=ds[i];z,y,x=coords.tolist()
            self.assertEqual(patch.shape,(1,4,4))
            self.assertEqual(patch[0,2,2].item(),image[z,y,x])

    def test_valid_border_preserved(self):
        image=np.arange(2*8*10).reshape(2,8,10).astype(np.float32)
        ds=PredictionDataset(images={'x':image},labels={'x':np.zeros_like(image)},patch_size=4)
        self.assertEqual(len(ds),2*(8-4)*(10-4))
        p,_,_,c,_=ds[0]
        self.assertEqual(p[0,2,2],image[tuple(c)])

    def test_historical_training_anchor_and_ce_positions(self):
        # Test the real slicing method without changing its metadata/RNG implementation.
        ds=object.__new__(SparsePatchDataset);ds.dim=2;ds.offset=31
        volume=np.arange(80*80).reshape(1,80,80)
        patch=ds.patch_at(volume,0,35,36)
        self.assertEqual(tuple(patch.shape),(1,64,64))
        self.assertEqual(patch[0,31,31],volume[0,35,36])
        self.assertEqual(patch[0,32,32],volume[0,36,37])

    def test_amp_dtype_is_preserved(self):
        ds=object.__new__(SparsePatchDataset);ds.dim=2;ds.offset=31
        volume=np.zeros((1,80,80),np.float16)
        self.assertEqual(ds.patch_at(volume,0,35,35).dtype,torch.float16)
        ds.input_float32=True
        self.assertEqual(ds.patch_at(volume,0,35,35).dtype,torch.float32)


class ModelTests(unittest.TestCase):
    def test_forward_and_geometry_gradients(self):
        from sparse2geo_stage1.models import LVAEModel
        from sparse2geo_stage1.config.models import LVAEConfig
        from sparse2geo_stage1.config.train import TrainConfig
        # Small channel count for CPU verification; full training preset is not changed.
        cfg=LVAEConfig(n_filters=8,blocks_per_layer=1,z_dims=[4,4,4],grad_checkpoint=False)
        tc=TrainConfig(phase='fullsdf')
        model=LVAEModel(cfg,tc).eval()
        torch.manual_seed(42)
        out=model(torch.randn(2,1,64,64),y=None,validation_mode=False)
        self.assertEqual(out['dense_seg_logits'].shape,(2,4,64,64))
        self.assertEqual(out['dense_sdf'].shape,(2,1,64,64))
        self.assertTrue(torch.isfinite(out['dense_seg_logits']).all())
        logits=torch.zeros((2,4,64,64),requires_grad=True)
        gt=torch.zeros((2,1,64,64),dtype=torch.long)
        gt[:,:,32,32]=2
        loss=model._compute_dense_patch_loss(logits,gt,torch.tensor([0,-1]))
        loss.backward()
        self.assertEqual(int((logits.grad.abs().sum(dim=1)>0).sum()),1)
        sdf=torch.full((2,1,64,64),3.);sdf[:,:,:,31:33]=1
        logits=torch.zeros((2,4,64,64),requires_grad=True)
        consistency=model._compute_teacher_sdf_seg_consistency_loss(logits,sdf,gt)
        consistency.backward()
        self.assertEqual(int((logits.grad[:,[0,1,3]]!=0).sum()),0)
        self.assertEqual(int((logits.grad[:,:,0,0]!=0).sum()),0)
        self.assertGreater(int((logits.grad[:,2,:,31:33]!=0).sum()),0)
        regression=model._compute_teacher_dense_sdf_loss(out['dense_sdf'],sdf,torch.tensor([2,-1]))
        self.assertTrue(torch.isfinite(regression))
        regression.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.model.dense_sdf_head.parameters()))


if __name__=='__main__':unittest.main()
