import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
     # Sends a POST request to the local Ollama API (running on port 11434)
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3", # model name that used for embedding
        "input": text_list
    })

    embedding = r.json()['embeddings']
    return embedding


jsons = os.listdir("jsons") #list all the json
my_dict = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    embedding = create_embedding([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id # assign unique ID
        chunk['embedding'] = embedding[i]
        chunk_id +=1
        my_dict.append(chunk) # add processed chunk to list

# Convert data into a Pandas DataFrame
df = pd.DataFrame.from_records(my_dict)
#saving the dataframe
joblib.dump(df, 'embeddings.joblib')
