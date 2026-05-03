from models.layers import MetaRationalLinearDense, MetaHermiteLinearDense
from transformers.models.roberta.modeling_roberta import RobertaIntermediate, RobertaOutput, RobertaLayer, RobertaEncoder, RobertaModel, RobertaForMaskedLM, RobertaForSequenceClassification
import torch.nn as nn
from .meta_learner import MetaLearner
import os
import torch

class RobertaMetaRKANIntermediate(RobertaIntermediate):
    def __init__(self, which, config):
        super().__init__(config)
        if which == "hermite":
            self.dense = MetaHermiteLinearDense(config.intermediate_size, config.hidden_size, bias=config.bias, gate_coeff=config.gate_coeff)
        elif which == "rational":
            self.dense = MetaRationalLinearDense(config.intermediate_size, config.hidden_size, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)
        else:
            raise Exception("Invalid kernel option")


class RobertaMetaRKANOutput(RobertaOutput):
    def __init__(self, which, config):
        super().__init__(config)
        if which == "hermite":
            self.dense = MetaHermiteLinearDense(config.hidden_size, config.intermediate_size, bias=config.bias, gate_coeff=config.gate_coeff)
        elif which == "rational":
            self.dense = MetaRationalLinearDense(config.hidden_size, config.intermediate_size, m=int(config.numerator_degree), n=int(config.denominator_degree), bias=config.bias, gate_coeff=config.gate_coeff)
        else:
            raise Exception("Invalid kernel option")


class RobertaMetaRKANLayer(RobertaLayer):
    def __init__(self, which, config, layer_idx=None):
        super().__init__(config, layer_idx=layer_idx)
        self.intermediate = RobertaMetaRKANIntermediate(which, config)
        self.output = RobertaMetaRKANOutput(which, config)
    
class RobertaMetaRKANEncoder(RobertaEncoder):
    def __init__(self, which, config):
        super().__init__(config)
        self.layer = nn.ModuleList([RobertaMetaRKANLayer(which, config, layer_idx=i) for i in range(config.num_hidden_layers)])


class RobertaMetaRKANModel(RobertaModel):
    _no_split_modules = ["RobertaEmbeddings", "RobertaMetaRKANLayer"]

    def __init__(self, which, config, add_pooling_layer=True):
        r"""
        add_pooling_layer (bool, *optional*, defaults to `True`):
            Whether to add a pooling layer
        """
        super().__init__(config)
        self.encoder = RobertaMetaRKANEncoder(which, config)

        # Initialize weights and apply final processing
        self.post_init()

    
class RobertaMetaRKANForSequenceClassification(RobertaForSequenceClassification):

    def __init__(self, which, config):
        super().__init__(config)

        self.roberta = RobertaMetaRKANModel(which, config, add_pooling_layer=False)

        # Initialize weights and apply final processing
        self.post_init()
        
        
class RobertaMetaRKANForMaskedLM(RobertaForMaskedLM):
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.word_embeddings.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, which, config):
        super().__init__(config)

        self.roberta = RobertaMetaRKANModel(config, add_pooling_layer=False)

        # Initialize weights and apply final processing
        self.post_init()


def swap_roberta_meta_state_dict(state_dict, new_model_state_dict, args):
    for key in state_dict.keys():
        if key in new_model_state_dict.keys():
            new_model_state_dict[key] = state_dict[key]
            continue
        
        for module in args.modules_to_include:
            if module in key or 'all' in args.modules_to_include:
                if 'weight' in key:
                    key = key.replace('.weight', '')
                    new_model_state_dict[key + '.z'] = state_dict[key + '.weight'].flatten().contiguous()[:, None]
    return new_model_state_dict

def load_roberta_meta_learners(model, args):
    if args.meta_learner_path is None:
        print("Not loading meta_learners", flush=True)
    elif os.path.isdir(args.meta_learner_path):
        for i in range(len(model.roberta.encoder.layer)):
            model.roberta.encoder.layer[i].output.dense.meta_learner.load_state_dict(torch.load(os.path.join(args.meta_learner_path, f"roberta.encoder.layer.{i}.output.dense.weight.META_LEARNER_STATE_DICT.pt")))
            model.roberta.encoder.layer[i].intermediate.dense.meta_learner.load_state_dict(torch.load(os.path.join(args.meta_learner_path, f"roberta.encoder.layer.{i}.intermediate.dense.weight.META_LEARNER_STATE_DICT.pt")))
    else:
        for i in range(len(model.roberta.encoder.layer)):
            model.roberta.encoder.layer[i].output.dense.meta_learner.load_state_dict(torch.load(args.meta_learner_path))
            model.roberta.encoder.layer[i].intermediate.dense.meta_learner.load_state_dict(torch.load(args.meta_learner_path))