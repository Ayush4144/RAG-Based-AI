import pandas as pd
import numpy as np
from preprocess_json import create_embedding
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",  # To improve the accuracy we need to use best models like gpt5, llama3.2 is not enough but for practice it will be good
        "prompt": prompt,
        "stream": False
    }) 

    response = r.json()
    print(response)
    return response

df = joblib.load('embeddings.joblib')
incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0]

# Find similarities of question embedding with other embedding
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx]
# print(new_df[["title", "number", "text"]])

prompt = f"""
You have access to video subtitle chunks in JSON format. Each record contains:
- title (video title)
- number (video number)
- start (start time in seconds)
- end (end time in seconds)
- text (spoken content)

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

--------------------------------
User question: "{incoming_query}"

Instructions:
- If the question is about the course content, respond in a natural, helpful way. 
- Clearly state which video(s) cover the topic and at what timestamps. 
- Briefly explain what is taught there and guide the user to that part of the video. 
- Keep the tone friendly and conversational, as if you’re personally pointing them to the right spot. 
- Do not mention JSON, data, or formatting. 
- If the question is unrelated to the course, politely say you can only answer questions about the course.
"""


with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)


# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
