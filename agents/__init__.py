# Canonical model-free offline RL baselines
from agents.bc import BCAgent
from agents.cql import CQLAgent
from agents.fql import FQLAgent
from agents.idql import IDQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent

# Standard model-based offline RL baselines (shared Gaussian ensemble interface + MAC)
from agents.combo import COMBOAgent
from agents.mac import MACAgent
from agents.mobile import MOBILEAgent
from agents.mopo import MOPOAgent
from agents.morel import MOReLAgent

# Clean trajectory-weighted flow Model-Based IQL (forward & reverse)
from agents.mb_iql import MBIQLAgent

agents = dict(
    bc=BCAgent,
    iql=IQLAgent,
    cql=CQLAgent,
    rebrac=ReBRACAgent,
    fql=FQLAgent,
    idql=IDQLAgent,
    mopo=MOPOAgent,
    morel=MOReLAgent,
    combo=COMBOAgent,
    mobile=MOBILEAgent,
    mac=MACAgent,
    mb_iql=MBIQLAgent,
)
