import torch
import torch.nn as nn

class MetaLearner(nn.Module):
    def __init__(self, hidden=32, outputs=7, gate_coeff=None):
        super().__init__()
        self.d = hidden
        self.k = outputs
        self.layers = nn.Sequential(
            nn.Linear(1, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, outputs, bias=False)
        )
        self.gate_coeff = gate_coeff
        if self.gate_coeff != None:
            self.w = nn.Parameter(
                torch.zeros(1, outputs)
            )
            with torch.no_grad():
                self.w[0,1] = gate_coeff
        
        
    def forward(self, x):
        if self.gate_coeff:
            return self.layers(x)*self.w
        else:
            return self.layers(x)