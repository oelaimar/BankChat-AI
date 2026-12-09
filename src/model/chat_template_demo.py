import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.model.loader import load_tokenizer
from src.utils import load_yaml_config
from src.data.explore_dataset import create_message, tokenizer_text

TEXT = {
            "instruction" : "I lost my card, can you block it for me?",
            "response" : "I'm sorry to hear that. I've started the process to block your card immediately so no one can use it."
      }



def main():

      configs_qween = load_yaml_config('qlora_config.yaml')

      tokenizer = load_tokenizer(configs_qween=configs_qween)

      print(f"Le Text brute :\n{TEXT}\n")

      message = create_message(TEXT['instruction'], TEXT['response'])

      print(f"La strucure de la conversation :\n{str(message)}\n")

      formated_text = tokenizer_text(message,tokenizer,  False)

      print(f"Le message formatée par chat_model :\n{formated_text}\n")
      print(f"Le message formatée par chat_model :\n{len(formated_text)}\n")
      tokens_ids = tokenizer_text(message,tokenizer,  True)

      print(f"Ids de tokens :\n{len(tokens_ids)} tokens\n")

      print(f"{tokens_ids}\n")

      print(f"\npad_token = {tokenizer.pad_token}, pad_token_id= {tokenizer.pad_token_id} ")

      print(f"\nIl faut garder une convention cohérente entre La préparation des données(ex: le system prompt utilise pour formater la conversation d'entrainement), le fine-tuning(le meme system prompt et le meme chat template lors de la preparation des exemple), et l'inference(le meme contexte systeme lorsqu'un utlisatuer envoie une nouvelle demande)\n")



if __name__ == "__main__":
      main()

