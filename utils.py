from transformers import DataCollatorForSeq2Seq
import torch
from matplotlib import pyplot as plt
import time
    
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
