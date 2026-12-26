# Canonical model-free offline RL baselines
from agents.bc import BCAgent
from agents.cql import CQLAgent
from agents.fql import FQLAgent
from agents.idql import IDQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent

# Clean trajectory-weighted flow Model-Based IQL (forward & reverse)
from agents.mb_iql import MBIQLAgent

agents = dict(
    bc=BCAgent,
    iql=IQLAgent,
    cql=CQLAgent,
    rebrac=ReBRACAgent,
    fql=FQLAgent,
    idql=IDQLAgent,
    mb_iql=MBIQLAgent,
)
