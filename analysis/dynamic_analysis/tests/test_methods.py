"""Data-free mathematical contracts, using the actual copied analysis functions."""
from pathlib import Path
import sys,unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'source'),str(ROOT/'source/formal_run_001')]
from formal_run_001.analysis.dynamic_analysis.checks.m31_evidence import evidence
from formal_run_001.analysis.dynamic_analysis.checks.evidence_correlations import corr,centered
from formal_run_001.analysis.dynamic_analysis.checks.population_evidence import select_model,predict
from formal_run_001.analysis.dynamic_analysis.checks.followup_causal import response

class Toy:
    def actor(self,h):return h[:,:1]
    def core(self,x,h):return h+x

class MethodsTests(unittest.TestCase):
    def test_pre_feedback_evidence(self):
        y=np.array([[1.,0.,1.,0.]]);z=y.copy();z[:,2:]=1-z[:,2:]
        np.testing.assert_array_equal(evidence(y,.3)[:,:3],evidence(z,.3)[:,:3])
        self.assertEqual(evidence(y,.3)[0,0],0)
    def test_count_evidence_centered_equivalence(self):
        rng=np.random.default_rng(10);y=rng.integers(0,2,(30,20));h=rng.normal(size=(30,20,3))
        C=np.c_[np.zeros(30),np.cumsum(y[:,:-1],axis=1)]
        hc,ec,_=centered(h,evidence(y,.3));hh,cc,_=centered(h,C)
        np.testing.assert_allclose(corr(hc,ec),corr(hh,cc),atol=1e-12)
    def test_decode_heldout_linear_signal(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(30,12,3));y=x@np.array([.4,-.3,.2])
        m=select_model(x,y,np.arange(20),np.arange(3),fe=False)
        self.assertLess(np.mean((predict(m,x[20:])-y[20:])**2),1e-7)
    def test_null_readout_and_probability_definition(self):
        h=torch.tensor([[.2,0.]],dtype=torch.float64);hp=h+torch.tensor([[0.,.1]])
        x=torch.tensor([[[.3,0.],[-.4,0.]]],dtype=torch.float64)
        r,L,c=response(Toy(),h,x,1);rp,Lp,_=response(Toy(),hp,x,1)
        torch.testing.assert_close(L,Lp);torch.testing.assert_close(r,rp)
        p=torch.sigmoid(L);pc=torch.sigmoid(c)
        expected=(pc[:,0]-p)/(1-p)-(p-pc[:,1])/p
        torch.testing.assert_close(r[:,0],expected)
        rn,_,_=response(Toy(),h,x,-1);torch.testing.assert_close(rn[:,0],-r[:,0])

if __name__=='__main__':unittest.main(verbosity=2)
