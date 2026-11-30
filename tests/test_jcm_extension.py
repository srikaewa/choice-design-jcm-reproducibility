"""Tests for explicitly new, provenance-preserving JCM revisions."""
from pathlib import Path
import sys
import numpy as np
import pytest
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from choice_design.problem import ChoiceDesignProblem
from choice_design.messaging import Probe

@pytest.fixture(scope="module")
def setup_case():
    cfg=yaml.safe_load((ROOT/"config"/"default.yaml").read_text())
    return cfg, ChoiceDesignProblem(cfg["problem"],cfg["prior"],cfg["difficulty"])

def test_objective_guided_message_choice():
    from choice_design.messaging import select_agent_messages
    p=np.zeros((1,1,1),dtype=int)
    probes=[
        Probe((0,0,0),1,p,np.array([-3.,2.,0.,0.,0.,0.]),agent_objective=0),
        Probe((0,0,0),2,p,np.array([-1.,-2.,0.,0.,0.,0.]),agent_objective=0),
        Probe((0,0,0),3,p,np.array([-4.,4.,0.,0.,0.,0.]),agent_objective=1),
        Probe((0,0,0),4,p,np.array([2.,-4.,0.,0.,0.,0.]),agent_objective=1)]
    specialists=select_agent_messages(probes,[0,1],"objective")
    generic=select_agent_messages(probes,[0,1],"uniform")
    assert specialists==[probes[0],probes[3]]
    assert generic==[probes[0],probes[2]]
    assert len(probes)==4 # evaluated probes remain available to both archives

def test_specialist_mode_feasible_and_budgeted(setup_case):
    from choice_design.snm import SNMMultiAgentSearch
    cfg,p=setup_case
    draws=p.sample_prior_draws(17,n=8)
    acfg={**cfg["algorithm"],"evaluation_budget":70,"snm":cfg["snm"]}
    for policy in ("objective","uniform"):
        res=SNMMultiAgentSearch(p,acfg,message_policy=policy).run(9,draws,p.theta_prior_mean)
        assert res.evaluations<=70 and res.metadata["message_policy"]==policy
        assert all(p.is_feasible(d) for d in res.archive_designs)

def test_vot_ce_is_budgeted_and_feasible(setup_case):
    from choice_design.baselines import coordinate_exchange_search
    cfg,p=setup_case
    draws=p.sample_prior_draws(11,n=8)
    res=coordinate_exchange_search(p,{**cfg["algorithm"],"evaluation_budget":50},44,draws,p.theta_prior_mean,target="vot")
    assert res.evaluations==50 and res.metadata["criterion"]=="vot"
    assert p.is_feasible(res.selected_design)

def test_five_objective_comparison_is_real_five_dimensional_search(setup_case):
    from choice_design.objective_views import FiveObjectiveChoiceView
    from choice_design.algorithms import MOEADSearch
    cfg,p=setup_case
    view=FiveObjectiveChoiceView(p)
    res=MOEADSearch(view,{**cfg["algorithm"],"evaluation_budget":60}).run(37,p.sample_prior_draws(14,n=8),p.theta_prior_mean)
    assert len(view.objective_names)==5
    assert res.archive_objectives.shape[1]==5
    assert res.evaluations==60
    assert p.is_feasible(res.selected_design)

def test_vot_reversals_are_not_hidden(setup_case):
    _,p=setup_case
    truth=p.theta_true.copy()
    one=truth.copy();one[p.attr_index["Cost"]]*=-1
    both=one.copy();both[p.attr_index["Time"]]*=-1
    for est in (one,both):
        assert p.vot_sign_reversed(est,truth)
        assert p.vot_signed_abs_log_error(est,truth)==pytest.approx(np.log(1e3))
    assert p.vot_abs_log_error(truth,truth)==pytest.approx(0)

def test_vot_uses_physical_time_and_cost_units(setup_case):
    _,p=setup_case
    assert p.vot_in_cost_per_hour(p.theta_true)==pytest.approx(180)


def test_extension_experiment_runner_exposes_new_variants():
    from choice_design.snm_experiments import run_job
    scen=str(ROOT/"config"/"default.yaml")
    a=run_job({"scenario":scen,"method":"SNMMAS","label":"SNM_Specialist",
               "snm_policy":"objective","seed":9078,"budget":70})
    b=run_job({"scenario":scen,"method":"MOEAD","label":"MOEAD_5",
               "objective_count":5,"seed":9078,"budget":70})
    c=run_job({"scenario":scen,"method":"VOTCE","seed":9078,"budget":70})
    assert a["metadata"]["message_policy"]=="objective"
    assert b["metadata"]["search_objective_count"]==5
    assert len(b["selected_ext"])==6
    assert c["evaluations"]==70
    assert all(x["evaluations"]==70 for x in (a,b,c))
