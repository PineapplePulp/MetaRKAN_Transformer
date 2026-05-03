import torch
from models.kernels.rational_func_m4_n3_flash import RationalTriton_m4_n3
from models.kernels.hermite_kernel_helion import HermiteHelion
from .meta_learner import MetaLearner
import math
 
class MetaRationalLinearDense(torch.nn.Module):
    def __init__(
            self,
            out_features,
            in_features,
            m=4,
            n=3,
            d=32,
            bias=True,
            gate_coeff=0.1,
            config=None
    ):
        super(MetaRationalLinearDense, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.params = self.in_features * self.out_features

        self.meta_learner = MetaLearner(gate_coeff=gate_coeff)
        self.z = torch.nn.Parameter(
            torch.empty(in_features*out_features, 1)
        )

        self.is_bias = bias
        if self.is_bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(self.out_features)
            )
        
        # self.indices = torch.arange(self.params).view(self.out_features, self.in_features)
        self.register_buffer("indices", torch.arange(self.params).view(self.out_features, self.in_features), persistent=False)
        self.custom_xavier_normal(self.z, self.in_features, self.out_features, gain=0.5) # changed to initialize all of z

        self.n = n
        self.m = m
        self.d = d
        if m == 4 and n == 3:
            self.rational = RationalTriton_m4_n3.apply
        else:
            raise NotImplementedError

    def custom_xavier_normal(self, tensor, fan_in, fan_out, gain=1):
        std = gain*math.sqrt(2.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.normal_(0, std)
        
    def custom_xavier_uniform(self, tensor, fan_in, fan_out, gain=1):
        a = gain*math.sqrt(6.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.uniform_(-a, a)
    
    def forward(self, x):
        coefficients = self.meta_learner(self.z)
        if self.n > 0:
            x = self.rational(
                x, coefficients[:,0:self.m][self.indices].contiguous(),
                coefficients[:,self.m:self.m+self.n][self.indices].contiguous()
            )
        else:
            x = self.rational(x, coefficients[self.indices].contiguous())
        if self.is_bias:
            x = x + self.bias

        return x

class MetaHermiteLinearDense(torch.nn.Module):
    def __init__(
            self,
            out_features,
            in_features,
            d=32,
            bias=True,
            gate_coeff=0.1,
            order = 4
    ):
        super(MetaHermiteLinearDense, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.params = self.in_features * self.out_features

        self.meta_learner = MetaLearner(gate_coeff=gate_coeff, outputs=order+1)
        self.z = torch.nn.Parameter(
            torch.empty(in_features*out_features, 1)
        )

        self.is_bias = bias
        if self.is_bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(self.out_features)
            )
        
        self.scale = torch.nn.Parameter(torch.empty(self.params, 1))
        self.shift = torch.nn.Parameter(torch.empty(self.params, 1))
        self.order = order
        
        self.register_buffer("indices", torch.arange(self.params).view(self.out_features, self.in_features), persistent=False)
        self.custom_xavier_normal(self.z, self.in_features, self.out_features, gain=0.5) # changed to initialize all of z
        self.custom_xavier_normal(self.scale, self.in_features, self.out_features, gain=0.5)
        self.custom_xavier_normal(self.shift, self.in_features, self.out_features, gain=0.5)

        self.hermite = HermiteHelion.apply

    def custom_xavier_normal(self, tensor, fan_in, fan_out, gain=1):
        std = gain*math.sqrt(2.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.normal_(0, std)
        
    def custom_xavier_uniform(self, tensor, fan_in, fan_out, gain=1):
        a = gain*math.sqrt(6.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.uniform_(-a, a)
    
    def forward(self, x):
        coefficients = self.meta_learner(self.z)
        if len(x.size()) == 3:
            B, S, H = x.shape
            x = self.hermite(x.reshape(B*S, H).contiguous(), coefficients.contiguous(), self.scale, self.shift, self.order)
            
            if self.is_bias:
                x = x + self.bias
            return x.reshape(B, S, self.out_features)
        else:
            x = self.hermite(x.contiguous(), coefficients.contiguous(), self.scale, self.shift, self.order)
            
            if self.is_bias:
                x = x + self.bias
            return x