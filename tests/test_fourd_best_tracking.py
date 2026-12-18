"""Best-prefix semantics, cached media, real offline SDK and safe backfill gate."""
import gc
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import torch
from seismic_inversion.fourd.best_tracking import best_history, log_best_media
from seismic_inversion.fourd.tracking import Tracker
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.model import Inverse4D
from seismic_inversion.fourd.synthetic import make_example


class BestTrackingTests(unittest.TestCase):
    def test_prefix_minimum_keeps_ties_and_never_uses_future(self):
        rows=[dict(epoch=i+1,validation_loss=v) for i,v in enumerate((4.,3.,3.,5.,2.,6.))]
        history=best_history(rows)
        self.assertEqual([r['checkpoint_epoch'] for r in history],[1,2,2,2,5,5])
        self.assertEqual([r['validation_loss'] for r in history],[4.,3.,3.,3.,2.,2.])
        with self.assertRaises(ValueError):
            best_history([dict(epoch=2,validation_loss=1.)])
        with self.assertRaises(ValueError):
            log_best_media(MagicMock(),{},2,3,1.,Path('.'))

    def test_only_improvements_render_and_cache_stays_best(self):
        with tempfile.TemporaryDirectory() as temporary:
            tracker=Tracker({}); tracker.run=MagicMock(); tracker.directory=Path(temporary)
            def render(model,data,directory,epoch,*args):
                directory.mkdir(parents=True)
                path=directory/'inversion.png'; path.write_bytes(b'test')
                return dict(inversion_x_twt=path)
            with patch('seismic_inversion.fourd.tracking.render_diagnostics',side_effect=render) as renderer, \
                 patch('seismic_inversion.fourd.best_tracking.best_media',side_effect=lambda paths,epoch:dict(image=epoch)):
                for epoch,improved,loss in ((1,True,4.),(2,True,3.),(3,False,3.),(4,False,3.)):
                    tracker.best_images(None,None,epoch,improved,loss)
            self.assertEqual(renderer.call_count,2)
            records=[call.args[0] for call in tracker.run.log.call_args_list]
            self.assertEqual([r['best_model/checkpoint_epoch'] for r in records],[1,2,2,2])
            self.assertEqual([r['best_model_observed_epoch'] for r in records],[1,2,3,4])
            self.assertEqual([r['best_model/image'] for r in records],[1,2,2,2])

    def test_real_offline_sdk_reuses_six_images_without_test_labels(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); config=make_example(root/'data',native=True)
            config['wandb']=dict(enabled=True,mode='offline',project='best-model-tests',section_max_traces=4)
            data=PairedData(config)
            model=Inverse4D(data.samples,width=2,parameterization='base_delta',max_shift_ms=6.)
            model.set_reference(torch.stack([data.item(i)['input'] for i in (0,7)]))
            original=data.item
            def guarded(index,labels=False):
                if labels:
                    self.assertIn(index,data.splits['train'])
                return original(index,labels)
            with Tracker(config) as tracker:
                tracker.start(root/'logging')
                with patch.object(data,'item',side_effect=guarded), \
                     patch.object(tracker.run,'log',wraps=tracker.run.log) as logger:
                    model.train(); rng=torch.get_rng_state().clone()
                    tracker.best_images(model,data,1,True,2.)
                    first_media=tracker._best_image_cache['media']
                    with torch.no_grad():
                        model.vp_head.bias.add_(1.) # current model changes; cached best must not
                    tracker.best_images(model,data,2,False,2.)
                    self.assertIs(first_media,tracker._best_image_cache['media'])
                    records=[call.args[0] for call in logger.call_args_list]
                    self.assertEqual([r['best_model/checkpoint_epoch'] for r in records],[1,1])
                    self.assertIs(records[0]['best_model/inversion_x_twt'],records[1]['best_model/inversion_x_twt'])
                    self.assertEqual(len(list((root/'logging/diagnostics').glob('*/*.png'))),6)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    self.assertTrue(model.training)
            import wandb
            wandb.teardown()
            del original,guarded,data,logger,records,first_media,tracker
            gc.collect()

    def test_backfill_gate_and_shared_checkpoint_reader(self):
        spec=importlib.util.spec_from_file_location('backfill_best',Path('scripts/backfill-best-model-4d.py'))
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            module.save(root/'status.json',dict(stage='training'))
            self.assertFalse(module.completed(root))
            module.save(root/'status.json',dict(stage='complete'))
            self.assertTrue(module.completed(root))
            module.save(root/'status.json',dict(stage='failed'))
            with self.assertRaises(RuntimeError):
                module.completed(root)
            path=root/'checkpoint.ckpt'; torch.save(dict(epoch=5,values=torch.arange(3)),path)
            content,saved=module.read_shared_checkpoint(path)
            self.assertEqual(content,path.read_bytes()); self.assertEqual(saved['epoch'],5)


if __name__=='__main__':
    unittest.main()
