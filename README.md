## MetaRKAN_Transformer

An offshoot of Meaffel/ModuleSwapper, where the feature of swapping modules is replaced by hard-coded architectures for GPT2 models that use either reduced rational layers, rational metakan layers, or mlps. These classes are under layers/, which also holds MetaLearner.py, 


Due to print statements sometimes not appearing, the stdout buffer is flushed every step. To disable this behavior, use the HF Trainer instead of FlushTrainer in `train_wrapper`.
## Setup
```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
## Training the Meta-Learner

A GPT2LMHeadModelWithMetaRKAN instance may optionally accept a pretrained meta-learner, which may be created by calling train_meta_learner.py.
```
python3 train_meta_learner.py --save_path ${METALEARNER_PATH} train
```
This command populates the directory at --save_path with the state dictionaries of the pretrained meta-learners. Each mlp.c_fc and mlp.c_proj of an instance of GPT2LMHeadModel.from_pretrained('gpt2') is sampled from to create a training dataset, and each dataset is used to train one meta-learner.

A few optional parameters may be specified, which leads to these changes:
* `--gate_coeff <float>` – adds a gate coefficient `w` to the meta-learner.
* `--epochs <int>` – default is 32.
* `--source_path <str>` – specifies the model to sample training datasets from. Default is `GPT2LMHeadModel.from_pretrained('gpt2')`.
* `--dataset_size <int>` – size of each training dataset. Default is 4096.
* `--batch_size <int>` – default is 128.
* `--layer_type [kan|reduced|mlp]` – required if `source_path` is used. Specifies whether the script loads from `GPT2LMHeadModelWithMetaRKAN`, `GPT2LMHeadModelWithReducedRat`, or `GPT2LMHeadModel`.

## Training the Model

The following command will initialize an instance of GPT2LMHeadModelWithMetaRKAN using the pretrained meta-learners from before and train it for an epoch. If a gate coefficient was used in training the meta-learners, add the argument --gate_coeff and specify an arbitrary float value.
```
python3 train.py \
    --output_dir ${OUTPUT_DIR} \
    --meta_learner_path ${METALEARNER_PATH} \
    --learning_rate 1e-4 --max_grad_norm 100 --num_train_epochs 1 \
    --per_device_train_batch_size 32 --per_device_eval_batch_size 16 \
    --evaluation_strategy steps --eval_steps 2814 \
    --save_strategy epoch \
    --max_seq_length 256 --logging_strategy steps --logging_steps 2814 \
    --train_set Salesforce/wikitext --train_subset wikitext-103-v1 \
    --logging_dir logs --numerator_degree 4 --denominator_degree 3 \
    --custom_module meta_dense_rational \
    --modules_to_include mlp.c_proj mlp.c_fc \
    --layer_type kan --use_pretrained \
    --gate_coeff 0.1 \
```
Many of the arguments for training are the same as ModuleSwapper, however there are some differences:
* `--max_grad_norm <float>` – passed to `max_grad_norm` in HF `TrainingArguments`.
* `--use_pretrained` – copies weights from `GPT2LMHeadModel.from_pretrained("gpt2")`.
* `--meta_learner_path <str>` – should be the same as the argument given to `--save_path` when calling train_meta_learner.py
* `--swap_from_path <str>` – uses ModuleSwapper’s state-dict swapping. If `--meta_learner_path` was not specified, it manually sets each meta-learner to be the identity function, like ModuleSwapper does.
* `--checkpoint_path <str>` – loads a checkpoint from a specified path. Overrides `resume_from_checkpoint`.
* `--resume_from_checkpoint` – loads the latest checkpoint from `output_dir`.
* `--layer_type [kan|reduced|mlp]` – selects architecture variant.
* `--gate_coeff <float>` - adds a gate coefficient `w` to the meta-learner. Necessary if loading meta-learners with gate coefficients.

To train from scratch, leave both `use_pretrained` and `swap_from_path` at their default values.

## Example: Two-Pass Training with Wikitext-2

An offshoot of Meaffel/ModuleSwapper where module swapping is replaced by hard-coded GPT-2 architectures using reduced rational layers, rational MetaKAN layers, or MLPs.
```
python3 train.py --output_dir ${OUTPUT_DIR} \
    --learning_rate 1e-4 --num_train_epochs 2 \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 16 \
    --evaluation_strategy steps --eval_steps 164 \
    --save_strategy steps --save_steps 164 \
    --max_seq_length 256 \
    --logging_strategy steps --logging_steps 164 \
    --train_set Salesforce/wikitext --train_subset  wikitext-2-v1 \
    --logging_dir logs --layer_type reduced --bias \
    --numerator_degree 4 --denominator_degree 3 \
    --modules_to_include mlp.c_proj mlp.c_fc
```
Next, a GPT2LMHeadModel with rational metaKAN layers swaps with the state dict of the previous model before continuing training.
```
python3 train.py --output_dir ${OUTPUT_DIR} \
    --meta_learner_path ${METALEARNER_PATH} \
    --learning_rate 1e-4 --num_train_epochs 1 \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 16 \
    --evaluation_strategy steps --eval_steps 164 \
    --save_strategy steps --save_steps 164 \
    --max_seq_length 256 \
    --logging_strategy steps --logging_steps 164 \
    --train_set Salesforce/wikitext --train_subset wikitext-2-v1 \
    --logging_dir logs --layer_type kan --bias \
    --numerator_degree 4 --denominator_degree 3 \
    --modules_to_include mlp.c_proj mlp.c_fc \
    --swap_from_path ${SWAP_PATH}
```
