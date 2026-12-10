import pandas as pd
import numpy as np
from transformers import AutoTokenizer
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))



def category_intent_distribution(ds, columns):
      df = ds.to_pandas()

      len_df = df.shape[0]

      results = {}
      for key in ('category', 'intent'):
            col = columns.get(key)

            if col not in df.columns:
                  continue

            counts = df[col].value_counts()

            pourcentages = df[col].value_counts() * 100 / len_df

            results[f'count_{col}'] = counts
            results[f'pct_{col}'] = pourcentages
      return results



def create_message(instruction, response):
      return [
            {
                  "role" : "system",
                  "content" : "You are a helpful banking customer support assistant."
            },
            {
                  "role" : "user" ,
                  "content": instruction
            },
            {
                  "role" : "assistant" ,
                  "content": response
            }
      ]



def tokenizer_text(message, tokenizer,tokenize=True):

      text = tokenizer.apply_chat_template(message, tokenize=tokenize, add_generation_prompt=False)
      if tokenize:
            return text['input_ids']
      return text


def token_length_stats(ds, columns, tokenizer):

      df = ds.to_pandas()

      # Longueur des instructions
      df['instruction_tokens'] = df[columns['instruction']].apply(
            lambda text: len(tokenizer(text, add_special_tokens=False)['input_ids'])
      )

      # Longueur des réponses
      df['response_tokens'] = df[columns['response']].apply(
            lambda text: len(tokenizer(text, add_special_tokens=False)['input_ids'])
      )

      # Création des conversations
      df['message'] = df.apply(
            lambda row : create_message(
                  row[columns['instruction']],
                  row[columns['response']]),
            axis=1
      )

      df['conversation_tokens'] = df['message'].apply(
            lambda message : len(tokenizer_text(message, tokenizer, True))
      )

      def calculate_stats(series):
            return {
                  "mean": float(series.mean()),
                  "median": float(series.median()),
                  "max": float(series.max()),
                  "p95": float(series.quantile(0.95)),
            }

      return {
            "instructions" : calculate_stats(df['instruction_tokens']),
            "response" : calculate_stats(df['response_tokens']),
            "conversation" : calculate_stats(df['conversation_tokens']),
            "suggested_max_seq_length" : np.ceil(df['conversation_tokens'].quantile(0.95))
      }



