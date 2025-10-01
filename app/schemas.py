from pydantic import BaseModel
from typing import List

class NodeFeatures(BaseModel):
    cpu: float
    mem: float
    bw: float
    latency: float

class DecisionInput(BaseModel):
    nodes: List[NodeFeatures]
