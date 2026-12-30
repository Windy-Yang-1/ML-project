from pathlib import Path
import random
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from helpers.BaseRunner import BaseRunner

class ToyModel(torch.nn.Module):
    def __init__(self,path):
        super().__init__()
        self.layer=torch.nn.Linear(3,2)
        self.model_path=str(path)
        self.optimizer=None
    def customize_parameters(self):
        return self.parameters()

def step(model,x):
    model.optimizer.zero_grad()
    model.layer(x).square().mean().backward()
    model.optimizer.step()

class ResumeRecoveryTests(unittest.TestCase):
    def test_disk_checkpoint_restores_optimizer_rng_best_weights_and_next_step(self):
        torch.manual_seed(11);np.random.seed(11);random.seed(11)
        runner=BaseRunner.__new__(BaseRunner)
        runner.main_metric='NDCG@20'
        runner.learning_rate=.001
        runner.l2=0.
        runner.optimizer_name='Adam'
        with tempfile.TemporaryDirectory(dir=ROOT/'review/deadline',prefix='resume_test_') as directory:
            folder=Path(directory).resolve()
            self.assertIn(ROOT,folder.parents)
            best=folder/'best.pt'
            state=folder/'resume/state.pt'
            model=ToyModel(best)
            model.optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            step(model,torch.randn(4,3))
            best_weights={k:v.clone() for k,v in model.state_dict().items()}
            torch.save(best_weights,best)
            step(model,torch.randn(4,3))
            runner._save_resume_state(str(state),model,2,[.3,.2],[{'NDCG@20':.3},{'NDCG@20':.2}])
            expected_draw=(torch.rand(3),np.random.rand(3),random.random())
            next_input=torch.randn(4,3)
            step(model,next_input)
            expected_weights={k:v.clone() for k,v in model.state_dict().items()}
            torch.save({k:torch.zeros_like(v) for k,v in best_weights.items()},best)
            restored=ToyModel(best)
            metrics=[];dev=[]
            self.assertEqual(runner._load_resume_state(str(state),restored,metrics,dev),2)
            self.assertEqual(metrics,[.3,.2])
            torch.testing.assert_close(torch.rand(3),expected_draw[0],rtol=0,atol=0)
            np.testing.assert_array_equal(np.random.rand(3),expected_draw[1])
            self.assertEqual(random.random(),expected_draw[2])
            restored_best=torch.load(best,weights_only=True)
            for key,value in best_weights.items():
                torch.testing.assert_close(restored_best[key],value,rtol=0,atol=0)
            actual_input=torch.randn(4,3)
            torch.testing.assert_close(actual_input,next_input,rtol=0,atol=0)
            step(restored,actual_input)
            for key,value in expected_weights.items():
                torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)

if __name__=='__main__':
    unittest.main()
