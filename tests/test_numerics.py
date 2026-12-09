import numpy as np
import pandas as pd
from src.kinematics import scaled_invariant_mass
from src.fitting import fit_resonance
def test_rest_pair():
    d=pd.DataFrame({f"mu{i}_{k}":[v] for i in (1,2) for k,v in [("pt",0.),("eta",0.),("phi",0.),("mass",.105)]})
    np.testing.assert_allclose(scaled_invariant_mass(d,0),.21)
def test_back_to_back():
    d=pd.DataFrame({f"mu{i}_{k}":[v] for i in (1,2) for k,v in [("pt",1.),("eta",0.),("phi",0. if i==1 else np.pi),("mass",.105)]})
    np.testing.assert_allclose(scaled_invariant_mass(d,.01),2*np.sqrt(1.01**2+.105**2))
def test_fit_synthetic():
    rng=np.random.default_rng(42)
    x=np.r_[rng.normal(3.097,.025,3000),rng.uniform(2.95,3.30,4000)]
    r=fit_resonance(x,(2.95,3.30,3.097,140),"linear")
    assert r["success"] and abs(r["mass"]-3.097)<.005
