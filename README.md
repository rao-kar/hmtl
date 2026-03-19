# HMTL - Hierarchical Multi-Task Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

HMTL is a **Hierarchical Multi-Task Learning** model that jointly learns four core semantic NLP tasks:

- **Named Entity Recognition (NER)**
- **Entity Mention Detection (EMD)**
- **Relation Extraction (RE)**
- **Coreference Resolution (CR)**

By combining these tasks in a hierarchical architecture, HMTL achieves state-of-the-art results on Named Entity Recognition, Entity Mention Detection, and Relation Extraction. Using [SentEval](https://github.com/facebookresearch/SentEval), we demonstrate that the model learns increasingly complex semantic representations as we move from the bottom to the top layers of the hierarchy.

> [**A Hierarchical Multi-Task Approach for Learning Embeddings from Semantic Tasks**](https://arxiv.org/abs/1811.06031)
> Victor Sanh, Thomas Wolf, Sebastian Ruder
> *Accepted at AAAI 2019*

## Architecture

<img src="https://github.com/rao-kar/hmtl/blob/master/HMTL_architecture.png" alt="HMTL Architecture" width="400"/>

The model is organized as a hierarchy of tasks. Lower layers handle simpler tasks (NER), while upper layers tackle progressively more complex ones (EMD, RE, CR). Each layer builds on the representations learned by the layers below it.

## Project Structure

```
hmtl/
├── configs/                # JSON configuration files for experiments
│   ├── hmtl_coref_conll.json
│   ├── hmtl_coref_ace.json
│   ├── ner.json
│   ├── ner_emd.json
│   ├── ner_emd_relation.json
│   ├── ner_emd_coref_ace.json
│   ├── emd.json
│   ├── emd_relation.json
│   ├── emd_coref_ace.json
│   ├── coref_conll.json
│   ├── coref_ace.json
│   └── relation.json
├── demo/                   # Online demo server and web interface
│   ├── server.py           # REST API server
│   ├── hmtlPredictor.py    # Prediction formatter
│   ├── model_dumps/        # Pre-trained model weights
│   └── web/                # Web frontend (TypeScript + LESS)
├── hmtl/                   # Core library
│   ├── common/             # Utility functions
│   ├── dataset_readers/    # AllenNLP dataset readers (OntoNotes, ACE)
│   ├── models/             # Model definitions (layer combinations)
│   ├── modules/            # Custom modules (encoders, embedders)
│   ├── tasks/              # Task definitions
│   └── training/           # Multi-task trainer and metrics
├── scripts/                # Setup scripts
│   ├── machine_setup.sh    # Environment and dependency setup
│   └── data_setup.sh       # Download pre-trained embeddings (ELMo, GloVe)
├── SentEval/               # SentEval submodule for embedding evaluation
├── train.py                # Train a model from a config file
├── fine_tune.py            # Fine-tune a pre-trained model on new data
├── evaluate.py             # Evaluate a trained model and report metrics
├── hmtl_senteval.py        # Evaluate embeddings with SentEval
├── requirements.txt        # Python dependencies (pinned versions)
└── LICENSE                 # MIT License
```

## Dependencies and Installation

### Requirements

- **Python 3.6**
- [PyTorch](https://pytorch.org/) 0.4.1
- [AllenNLP](https://github.com/allenai/allennlp) 0.7.0
- [SentEval](https://github.com/facebookresearch/SentEval) (only for evaluating embeddings)

### Quick Setup

The fastest way to get a working environment is to run the provided setup script:

```bash
./scripts/machine_setup.sh
```

This script will:

1. Install [git-lfs](https://git-lfs.github.com/) (needed for downloading pre-trained model weights)
2. Install Python 3.6
3. Create a virtual environment (`.env`)
4. Install all dependencies from `requirements.txt`
5. Initialize the SentEval submodule and download its evaluation data

### Manual Setup

If you prefer to set up manually:

```bash
# Create and activate a virtual environment
virtualenv -p python3.6 .env
source .env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Initialize the SentEval submodule (optional, for embedding evaluation)
git submodule init
git submodule update
```

### Pre-trained Models

To download the pre-trained model weights, install [git-lfs](https://git-lfs.github.com/) and run:

```bash
git lfs pull
```

The weights will be saved in the `demo/model_dumps/` folder. Three pre-trained models are available:

| Model Name | NER (F1) | EMD (F1) | RE (F1) | CR (F1) | Description |
| --- | --- | --- | --- | --- | --- |
| `conll_small_elmo` | 85.73 | 83.51 | 58.40 | 62.85 | Small ELMo embeddings |
| `conll_medium_elmo` | 86.41 | 84.02 | 58.78 | 61.62 | Medium ELMo embeddings |
| `conll_full_elmo` *(default)* | 86.40 | 85.59 | 61.37 | 62.26 | Original (full) ELMo embeddings |

## Usage

HMTL is built on the [AllenNLP](https://github.com/allenai/allennlp) library. If you are new to AllenNLP, check out the [official tutorials](https://allennlp.org/tutorials).

Each experiment is defined by a JSON configuration file (see `configs/` for examples). The configuration describes the datasets to load, the model architecture, and all hyperparameters.

### Training

Train a model from scratch using a configuration file:

```bash
python train.py --config_file_path configs/hmtl_coref_conll.json \
                --serialization_dir my_training
```

**Arguments:**

| Flag | Description |
| --- | --- |
| `-c`, `--config_file_path` | Path to the JSON configuration file |
| `-s`, `--serialization_dir` | Directory to save model checkpoints and logs |
| `-r`, `--recover` | Resume training from a previous checkpoint in `serialization_dir` |

Monitor training progress with [TensorBoard](https://www.tensorflow.org/guide/summaries_and_tensorboard):

```bash
tensorboard --logdir my_training/log
```

### Fine-Tuning

Fine-tune an existing pre-trained model on a different dataset:

```bash
python fine_tune.py --config_file_path configs/hmtl_coref_conll.json \
                    --serialization_dir my_fine_tuning \
                    --pretrained_dir my_training \
                    --pretrained_model_name best.th
```

**Arguments:**

| Flag | Description |
| --- | --- |
| `-c`, `--config_file_path` | Path to the new JSON configuration file |
| `-s`, `--serialization_dir` | Directory to save the fine-tuned model and logs |
| `-p`, `--pretrained_dir` | Directory containing the pre-trained model |
| `-m`, `--pretrained_model_name` | Filename of the pre-trained weight file |

### Evaluation

Evaluate a trained model and report metrics:

```bash
python evaluate.py --serialization_dir my_training
```

**Arguments:**

| Flag | Description |
| --- | --- |
| `-s`, `--serialization_dir` | Directory where the trained model is saved |
| `-g`, `--gold_mentions` | Use gold mentions for coreference evaluation |

## Evaluating Embeddings with SentEval

[SentEval](https://github.com/facebookresearch/SentEval) is used to assess the linguistic properties captured by each layer of the HMTL hierarchy (shared word embeddings and encoders).

The script `hmtl_senteval.py` provides the interface between SentEval and HMTL. Before running, make sure the SentEval submodule is initialized and the evaluation data is downloaded:

```bash
git submodule init
git submodule update
cd SentEval/data/downstream/
./get_transfer_data.bash
```

## Data Setup

### Pre-trained Embeddings

Download the pre-trained ELMo and GloVe embeddings used by HMTL:

```bash
./scripts/data_setup.sh
```

This downloads three sizes of ELMo embeddings (small, medium, original) and GloVe embeddings into the `data/` directory.

### Training Datasets

The datasets used to train HMTL are not included in this repository due to licensing restrictions. You will need to obtain them separately:

- [OntoNotes 5.0](https://catalog.ldc.upenn.edu/LDC2013T19)
- [CoNLL 2003](https://www.clips.uantwerpen.be/conll2003/ner/)
- [ACE 2005](https://catalog.ldc.upenn.edu/LDC2006T06)

Place the datasets in the `data/` directory. The configuration files expect them to be located there.

## Demo

An online web demo and pre-trained weights are available. The demo lets you interactively test HMTL on all four tasks. The code for the web interface is in the `demo/` folder.

HMTL can also be used as a REST API. See [`demo/server.py`](demo/server.py) for an example server:

```bash
# Launch with the default (full) model
gunicorn -b:8000 'server:build_app()'

# Launch with a specific model
gunicorn -b:8000 'server:build_app(model_name="conll_small_elmo")'
```

Query the API:

```bash
curl "http://localhost:8000/jmd/?text=Barack%20Obama%20is%20the%20former%20president."
```

For more details, see the [demo README](demo/README.md).

## References

If you use this repository in your research, please cite the following paper:

```bibtex
@article{sanh2018hmtl,
  title={A Hierarchical Multi-task Approach for Learning Embeddings from Semantic Tasks},
  author={Sanh, Victor and Wolf, Thomas and Ruder, Sebastian},
  journal={arXiv preprint arXiv:1811.06031},
  year={2018}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
