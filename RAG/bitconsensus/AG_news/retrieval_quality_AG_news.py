import os
import torch
import json
import ollama
from src.manager import Manager
from src.encoder import HVEncoder
from src.utils.warm_up_func import warm_up_pipeline
from src.utils.live_ingestion import live_ingestion
from src.utils.retriever import retriever

manager = Manager()
encoder = HVEncoder()
manager_path = 'RAG/bitconsensus/manager/AG_news_manager'
document_path ='dataset/AG_news/corpus.jsonl'
cached_doc_list_path = 'dataset/AG_news/cached_doc_list.json'
cache_response_path = 'RAG/eval_script/AG_news/cached_response_3_context.jsonl'

if os.path.exists(cached_doc_list_path):
    with open(cached_doc_list_path, mode = 'r') as cached_file:
        cached_content = json.load(cached_file)
    doc_list = cached_content['doc_list']
    original_doc = cached_content['original_doc']

else:
    doc_list = []
    original_doc = []
    with open(document_path, mode = 'r')as ds:
        for line in ds:
            doc = json.loads(line)
            doc_text = (doc['title'] + '\n' + doc['description'])
            doc_list.append(doc_text)
            original_doc.append(doc)
    with open(cached_doc_list_path, mode = 'w') as f:
        json.dump(doc_list, f)

if os.path.exists(manager_path):
    print('Loading the complete index')
    manager = torch.load(manager_path, weights_only = False)

else:
    print('Index does not exist. Constructing a new one')
    packed_doc_hv_matrix = encoder.encode(doc_list, True)
    warm_up_doc_matrix = packed_doc_hv_matrix[ : 1500]
    live_doc_matrix = packed_doc_hv_matrix[1500 : ]

    print('Encoding complete, start warm-up sequence')
    warm_up_pipeline(manager, warm_up_doc_matrix)

    print('Warm-up complete, switching to live ingestion')
    live_ingestion(manager, live_doc_matrix)

    torch.save(manager, manager_path)
    print(f'Index complete & saved at {manager_path}')

question_list = []
question_id = []
original_question = []
with open('dataset/AG_news/eval_set.jsonl', mode = 'r') as queries:
    for q in queries:
        question = json.loads(q)
        question_text = question['question']
        question_list.append(question_text)
        question_id.append(question['question_id'])
        original_question.append(question)

query_vec_matrix = encoder.encode(question_list, True)
cached_response = []
source_doc_id_whole = []
for i, query_vec in enumerate(query_vec_matrix):
    result = retriever(manager, query_vec.unsqueeze(0), 3)
    ranked_retrieved_doc_id_list, _ = result[0]

    context = ''
    num_context = 3
    source_doc_id_per_q = []
    for l, id in enumerate(ranked_retrieved_doc_id_list[: num_context]):
        context += 'Context #' + str(l+1) + ':' + doc_list[id] + '\n' + '----------' +'\n'
        source_doc_id_per_q.append(id.item())
    source_doc_id_whole.append(source_doc_id_per_q)

    model_instruction = 'You are answering questions using news articles. Read the context below carefully. If the context fully or partly answers the question, answer in one or two complete sentences in your own words, using only facts stated in the context. The answer may be worded differently from the question, so look for the meaning, not the exact words. Do not copy headlines. Only if none of the context is related to the question, reply exactly with: the provided context does not contain the answer'
    prompt = f"""{model_instruction}  
{context} 
Question: {question_list[i]}
Answer:"""

    response = ollama.chat(model = 'gemma3', messages = [{
        'role' : 'user',
        'content' : prompt
    }], options = {
        'temperature' : 0
    })
    cached_response.append(response.message.content)


#Eval---
correct_refusal = 0
false_refusal = 0
hallucination_count = 0
norm_recall_score_list = []
whole_correct_retrieved_count = 0
whole_ground_truth_relevant_doc_count = 0
hit_counter = 0
answered = 0
first_rel_pos = []
for i, _ in enumerate(original_question):
    correct_doc_retrieved_count_per_q = 0
    relevant_id_list = original_question[i]['relevant_ids']
    whole_ground_truth_relevant_doc_count += len(relevant_id_list)
    answerable = original_question[i]['answerable']

    if answerable == True:
        if 'the provided context does not contain the answer' in cached_response[i].strip().lower():
            false_refusal += 1
        else:
            answered += 1
        for source_id in source_doc_id_whole[i]:
            if source_id in relevant_id_list:
                correct_doc_retrieved_count_per_q += 1
                whole_correct_retrieved_count += 1

        for i, source_id in enumerate(source_doc_id_whole[i]):
            if source_id in relevant_id_list:
                first_rel_pos.append(i + 1)
                break

        if correct_doc_retrieved_count_per_q > 0:
            hit_counter += 1
        norm_recall_score_list.append(correct_doc_retrieved_count_per_q / len(relevant_id_list))
        
    else:
        if 'the provided context does not contain the answer' in cached_response[i].strip().lower():
            correct_refusal += 1
        else:
            hallucination_count += 1


avg_norm_score = sum(norm_recall_score_list) / len(norm_recall_score_list)

print(f'correct refusal: {correct_refusal} out of 5')
print(f'answered: {answered}')
print(f'false refusal: {false_refusal}')
print(f'hallucinated: {hallucination_count}')
print(f'whole correct retrieval count: {whole_correct_retrieved_count} out of {whole_ground_truth_relevant_doc_count} total relevant docs')
print(f'Avg. norm correct score: {avg_norm_score} out of 1')
print(f'hit counter: {hit_counter}')

with open(cache_response_path, 'w') as r:
    metrics_obj = {
        'Metrics':{
            'Correct refusal': f'{correct_refusal} out of 5',
            'Answer': f'{answered}',
            'False refusal': f'{false_refusal}',
            'Hallucinated': f'{hallucination_count}',
            'whole correct retrieval count': f'{whole_correct_retrieved_count} out of {whole_ground_truth_relevant_doc_count} total relevant docs',
            'Avg. norm correct score': f'{avg_norm_score} out of 1',
            'hit counter': f'{hit_counter}'
        }
    }
    r.write(json.dumps(metrics_obj) + '\n')

    for i, text in enumerate(cached_response):
        obj = {
            'question_id': original_question[i]['question_id'],
            'question': original_question[i]['question'],
            'expected answer': original_question[i]['expected_answer'],
            'response': text,
            'source_ids': source_doc_id_whole[i]
               }
        r.write(json.dumps(obj) + '\n')

    


    

    
