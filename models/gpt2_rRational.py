from torch.nn import functional as F
import torch
import torch.nn as nn
import math
from .kernels.rational_1d_m4_n3 import RationalTriton1D_m4_n3
from .kernels.rational_1d_m2 import RationalTriton1D_m2
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.gpt2.modeling_gpt2 import GPT2Model, GPT2Block, GPT2MLP, GPT2LMHeadModel, GPT2PreTrainedModel, GPT2Attention
from transformers.activations import ACT2FN
import os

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


class GPT2ReducedRat(GPT2MLP):
    def __init__(self, intermediate_size, config, args):
        super().__init__(intermediate_size, config)
        embed_dim = config.hidden_size
        self.c_fc = ReducedRationalLinear(intermediate_size, embed_dim, m=args.numerator_degree, n=args.denominator_degree, v_proj=args.v_proj, bias=args.bias)
        self.c_proj = ReducedRationalLinear(config.hidden_size, intermediate_size, m=args.numerator_degree, n=args.denominator_degree, v_proj=args.v_proj, bias=args.bias)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)


class GPT2BlockWithReducedRat(GPT2Block):
    def __init__(self, config, args, layer_idx=None):
        super().__init__(config, layer_idx)
        hidden_size = config.hidden_size
        inner_dim = config.n_inner if config.n_inner is not None else 4 * hidden_size

        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config=config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)

        if config.add_cross_attention:
            self.crossattention = GPT2Attention(config=config, is_cross_attention=True, layer_idx=layer_idx)
            self.ln_cross_attn = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)

        self.mlp = GPT2ReducedRat(inner_dim, config, args)

class GPT2ModelWithReducedRat(GPT2Model):
    def __init__(self, config, args):
        super().__init__(config)

        self.embed_dim = config.hidden_size

        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, self.embed_dim)

        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([GPT2BlockWithReducedRat(config, args, layer_idx=i) for i in range(config.num_hidden_layers)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)

        # Model parallel
        self.model_parallel = False
        self.device_map = None
        self.gradient_checkpointing = False
        self._attn_implementation = config._attn_implementation

        # Initialize weights and apply final processing
        self.post_init()


class GPT2LMHeadModelWithReducedRat(GPT2LMHeadModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.transformer = GPT2ModelWithReducedRat(config, args)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Model parallel
        self.model_parallel = False
        self.device_map = None

        # Initialize weights and apply final processing
        self.post_init()


def swap_reduced_state_dict(state_dict, new_model_state_dict, args):
    for key in state_dict.keys():
        key_no_prefix = key
        if 'transformer.' in key:
            key_no_prefix = key_no_prefix[len('transformer.'):]
        if 'transformer.' + key in new_model_state_dict.keys():
            new_model_state_dict['transformer.' + key_no_prefix] = state_dict[key]
            continue

        for module in args.modules_to_include:
            if module in key or 'all' in args.modules_to_include:
                if 'weight' in key:
                    key = key.replace('weight', '')
                    new_model_state_dict[key + 'weight_I'] = state_dict[key + 'weight'].flatten()

    return new_model_state_dict

def initialize_reducedrat_layers(model):
    for layer in model.transformer.h:
        fc = layer.mlp.c_fc
        fc.custom_xavier_normal(fc.weight, fc.in_features, fc.out_features, gain=0.5)
        proj = layer.mlp.c_proj
        proj.custom_xavier_normal(proj.weight, proj.in_features, proj.out_features, gain=0.5)