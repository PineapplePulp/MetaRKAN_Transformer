import torch
from matplotlib import pyplot as plt
import time
import safetensors.torch
import os
    
def attention_plot(enc_attention, cross_attention, dec_attention, ):
    fig1, ax1 = plt.subplots()
    cax1 = ax1.matshow(enc_attention[0][0,0].cpu(), cmap='Greens')
    fig1.colorbar(cax1)
    plt.savefig(f'enc_attention_{time.time()}.png')
    plt.close()

    fig2, ax2 = plt.subplots()
    cax2 = ax2.matshow(cross_attention[0][0,0].cpu(), cmap='Greens')
    fig2.colorbar(cax2)
    #plt.show()
    plt.savefig(f'cross_attention_{time.time()}.png')
    plt.close()

    fig3, ax3 = plt.subplots()
    cax3 = ax3.matshow(dec_attention[0][0,0].cpu(), cmap='Greens')
    fig3.colorbar(cax3)
    #plt.show()
    #plt.savefig(f'dec_attention_{time.time()}.png')
    plt.close()

def strip_state_dict_prefix(state_dict, prefix='transformer.'):
    """
    Strips the specified prefix from keys in the state_dict.
    
    Args:
        state_dict (dict): The state dictionary to modify.
        prefix (str): The prefix to strip from the keys.
        
    Returns:
        dict: A new state dictionary with the prefix stripped.
    """
    return {
        # if key starts with prefix, drop it; otherwise keep key as-is
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }

def add_prefix_to_state_dict(state_dict, prefix='transformer.'):
    """
    Adds the specified prefix to keys in the state_dict.
    
    Args:
        state_dict (dict): The state dictionary to modify.
        prefix (str): The prefix to add to the keys.
        
    Returns:
        dict: A new state dictionary with the prefix added.
    """
    return {prefix + k: v for k, v in state_dict.items()}

def build_config_checkpoint(args, config_class, pretrained_model_class):
    if args.use_pretrained:
        print("LOADING WEIGHTS FROM GPT2LMHeadModel.from_pretrained('gpt2')")
        pretrained_model = pretrained_model_class.from_pretrained("gpt2")
        config = pretrained_model.config
        checkpoint_state_dict = strip_state_dict_prefix(pretrained_model.state_dict())
        source = "pretrained"
    elif args.swap_from_path is not None:
        print(f"SWAPPING STATE_DICT FROM {args.swap_from_path}")
        checkpoint_state_dict = safetensors.torch.load_file(
            os.path.join(args.swap_from_path, "model.safetensors"),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        config = config_class.from_pretrained(args.swap_from_path)
        source = "swap_from_path"
    else:
        print("NOT USING PRETRAINED WEIGHTS - INITIALIZING FROM SCRATCH")
        if 'gpt' in args.model_name.lower():
            config = config_class(
                n_layer=args.n_layer,
                n_embd=args.n_embd,
                n_head=args.n_head,
                n_inner=args.n_inner,
            )
        elif 'bert' in args.model_name.lower():
            config = config_class(
                num_hidden_layers=args.n_layer,
                hidden_size=args.n_embd,
                num_attention_heads=args.n_head,
                intermediate_size=args.n_inner,
            )
        else:
            raise NotImplementedError
        checkpoint_state_dict = None
        source = "scratch"

    return config, checkpoint_state_dict, source


def build_model_for_layer_type(config, args, model_class, metalearner_load_func):
    if args.layer_type == "kan":
        config.numerator_degree = args.numerator_degree
        config.denominator_degree = args.denominator_degree
        config.gate_coeff = args.gate_coeff
        config.bias = args.bias
        model = model_class(config)
        metalearner_load_func(model, args)
    else:
        model = model_class(config)
    return model

def freeze_modules(module, args, parent_name=""):
    for name, child in module.named_children():
        if parent_name + '.' + name in args.modules_to_freeze or 'all' in args.modules_to_freeze:
            for name, param in child.named_parameters():
                if 'numerator' in name:
                    # Define a hook to zero out gradients for specific portion
                    def hook_fn(grad):
                        grad[..., 1] = 0  # Zero out the gradients for the column you want to freeze
                        return grad
                    # Register the hook to the parameter's backward pass
                    param.register_hook(hook_fn)
                elif hasattr(param, 'requires_grad'):
                    param.requires_grad = False
        else:
            freeze_modules(child, args, name)