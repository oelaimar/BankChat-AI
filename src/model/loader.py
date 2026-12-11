
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizerBase

sys.path.append(str(Path(__file__).resolve().parents[2]))

def _build_bnb_config(config):

      quant_cfg = config["quantization"]
      compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
      return BitsAndBytesConfig(
            load_in_4bit=quant_cfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
      )

def load_model_4bit(config):

      model_cfg = config['model']

      bnb_config = _build_bnb_config(config)

      model = AutoModelForCausalLM.from_pretrained(
            model_cfg['base_model_name'],
            quantization_config=bnb_config,
            device_map='auto',
            trust_remote_code=model_cfg.get('trust_remote_code', True),
      )

      model.config.use_cache = False
      
      return model


def load_tokenizer(configs_qween):
      #Charge le tokenizer du modèle de base et s'assure qu'un pad_token existe

      model_name= configs_qween['model']['base_model_name']

      tokenizer = AutoTokenizer.from_pretrained(model_name)

      if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

      tokenizer.padding_side = 'right'

      return tokenizer


def load_model_bf16(config: dict) :
    model_cfg = config["model"]

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_name"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )

    return model


def _build_bnb_config(config: dict) :
    quant_cfg = config["quantization"]
    compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
    return BitsAndBytesConfig(
        load_in_4bit=quant_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
    )


def load_model_4bit(config: dict) :
    
    model_cfg = config["model"]
    
    bnb_config = _build_bnb_config(config)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )
    model.config.use_cache = False
    return model
