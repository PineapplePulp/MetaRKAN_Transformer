import torch
from models.kernels.rational_1d_m4_n3 import RationalTriton1D_m4_n3
from models.kernels.rational_1d_m2 import RationalTriton1D_m2
from models.kernels.rational_func_m4_n3_flash import RationalTriton_m4_n3
from .meta_learner import MetaLearner
import math

class ReducedRationalLinear(torch.nn.Module):
    def __init__(
            self,
            out_features,
            in_features,
            m=4,
            n=3,
            v_proj=False,
            bias = True
    ):
        super(ReducedRationalLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.v_proj = v_proj
        gain = 0.25

        #Indexing
        self.params = self.in_features * self.out_features
        self.weight = torch.nn.Parameter(
            torch.zeros(self.in_features, out_features)
        )
        self.custom_xavier_normal(self.weight, self.in_features, self.out_features, gain=0.5)
        
        self.indices = torch.arange(self.params).view(self.in_features, self.out_features)

        self.is_bias = bias
        if self.is_bias:
            self.bias = torch.nn.Parameter(
                torch.zeros(self.out_features)
            )

        if self.v_proj:
            self.groups = self.in_features
            self.numerator_v = torch.nn.Parameter(
                torch.zeros(self.groups, m)
            )
            idx = 0
            if n > 0:
                self.denominator_v = torch.nn.Parameter(
                    torch.zeros(self.groups, n)
                )
                idx = 1
            #self.custom_normal(self.numerator_v, gain)
            #self.custom_normal(self.denominator_v, gain)
            self.numerator_v[:, idx].data += 1

            self.n = n
            if m == 4 and n == 3:
                self.rational = RationalTriton1D_m4_n3.apply
            elif m == 2 and n == 0:
                self.rational = RationalTriton1D_m2.apply
            else:
                raise NotImplementedError

    def custom_normal(self, tensor, initial_variance):
        _, num_params = tensor.shape
        positions = torch.linspace(0, 1, num_params)
        decay_factor = (1-positions)**(num_params-1)
        std_dev = initial_variance * decay_factor ** 0.5 
        std_dev = std_dev + std_dev[-2]
        tensor.data = torch.normal(mean=tensor.data, std=std_dev)

    def custom_xavier_normal(self, tensor, fan_in, fan_out, gain=1):
        std = gain*math.sqrt(2.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.normal_(0, std)
        
    def custom_xavier_uniform(self, tensor, fan_in, fan_out, gain=1):
        a = gain*math.sqrt(6.0 / (fan_in + fan_out))
        with torch.no_grad():
            return tensor.uniform_(-a, a)
        
    def forward(self, x):
        if self.v_proj:
            if self.n > 0:
                x = self.rational(x, self.numerator_v, self.denominator_v)
            else:
                x = self.rational(x, self.numerator_v)
        
        if self.is_bias:
            return x @ (self.weight) + self.bias
        else:
            return x @ (self.weight)
        
class MetaRationalLinearDense(torch.nn.Module):
    def __init__(
            self,
            out_features,
            in_features,
            m=4,
            n=3,
            d=32,
            bias=True,
            gate_coeff=0.1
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
        elif m == 3 and n == 2:
            self.rational = RationalTriton_m3_n2.apply
        elif m == 2 and n == 0:
            self.rational = RationalTriton_m2.apply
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