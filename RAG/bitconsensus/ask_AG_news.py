import json
import ollama
import os
import torch
from src.encoder import HVEncoder
from src.manager import Manager
from src.utils.warm_up_func import warm_up_pipeline
from src.utils.live_ingestion import live_ingestion
from src.utils.retriever import retriever

document_list = []
original_document_list = []
label_class = {
    1: 'World',
    2: 'Sports',
    3: 'Business',
    4: 'Tech'
}
with open('dataset/AG_news/corpus.jsonl', mode = 'r') as AG_news:
    for line in AG_news:
        doc = json.loads(line)
        original_document_list.append(doc)
        merged_strings = (doc['title'] + '\n' + doc['description'])
        document_list.append(merged_strings)

encoder = HVEncoder()
manager_path = 'RAG/manager/AG_news_manager'

if os.path.exists(manager_path):
    print('Loading the complete index')
    manager = torch.load(manager_path, weights_only = False)

else:
    print('Index does not exist, constructing a new one')
    manager = Manager()
    print('Encoding documents')
    packed_doc_hv_matrix = encoder.encode(document_list, True)
    warm_up_doc_matrix = packed_doc_hv_matrix[ : 1500 , :]
    live_doc_matrix = packed_doc_hv_matrix[1500 : , :]
    print('Starting warm-up sequences')
    warm_up_pipeline(manager, warm_up_doc_matrix)

    print('Warm-up complete, switching to live ingestion')
    live_ingestion(manager,live_doc_matrix)

    torch.save(manager, manager_path)
    print(f'Index completed & saved')

while True:
    question = input('Ask me a question: ')
    question = [question]
    if question[0].strip().lower() == 'bye':
        print('Bye')
        break

    packed_query_matrix = encoder.encode(question, False)

    result = retriever(manager, packed_query_matrix, 3)
    ranked_retrieved_doc_ids_list, ham_dist = result[0]

    context = ''
    source_id_list = []

    for id in ranked_retrieved_doc_ids_list[:3]:
        context += document_list[id] + '\n' + '----------'
        source_id_list.append(id)

    model_instruction = 'You are answering questions using news articles, do not use the knowledge from your memory or make thing up to make your answer sounds more complete. Please read the context below carefully. If the context fully or partly answers the question, answer in one or two complete sentences in your own words, using only facts stated in the context. The answer may be worded differently from the question, so look for the meaning, not the exact words. Do not copy headlines. Only if none of the context is related to the question, reply exactly with: the provided context does not contain the answer'

    prompt = f"""{model_instruction} context: {context} question: {question[0]}"""
    response = ollama.chat(model = 'gemma3:1b', messages = [
        {
        'role': 'user',
        'content': prompt
        }
    ])
    print(response.message.content)

    #Getting sources
    for i, id in enumerate(source_id_list):
        print(f'Source #{i}')
        print(f'Doc id: {id}')
        print(f'Label: {label_class[original_document_list[id]['label']]}')
        print(f'Title: {original_document_list[id]['title']}')
        print(f'Text: {original_document_list[id]['description'][:100]}')
        print(f'----------')
