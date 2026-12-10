from transformers import AutoTokenizer
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))


def load_tokenizer(configs_qween):
      #Charge le tokenizer du modèle de base et s'assure qu'un pad_token existe

      model_name= configs_qween['model']['base_model_name']

      tokenizer = AutoTokenizer.from_pretrained(model_name)

      if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

      tokenizer.padding_side = 'right'

      return tokenizer