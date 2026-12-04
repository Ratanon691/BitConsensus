import json

from src.encoder import HVEncoder
from RAG.bitconsensus.bc_function import build_bitconsensus
from RAG.bm25.build_bm25 import build_bm25
from RAG.hybrid_search.hybrid_search_func import hybrid_search
from RAG.prompt_augmentation.query_prep import load_query_jsonl, augmented_generation_pipeline

encoder = HVEncoder()
manager_path = 'RAG/bitconsensus/manager/AG_news_manager'
document_path ='dataset/AG_news/corpus.jsonl'
query_path = 'dataset/AG_news/eval_set.jsonl'
question_column_title = 'question'
cached_response_path = 'RAG/cached_response/hybrid_search_0.2_warm_up_response.jsonl'

n_candidate = 20
final_top_n = 3

model = 'gemma3'
model_instruction = 'You are answering questions using news articles. Read the context below carefully. If the context fully or partly answers the question, answer in one or two complete sentences in your own words, using only facts stated in the context. The answer may be worded differently from the question, so look for the meaning, not the exact words. Do not copy headlines. Only if none of the context is related to the question, reply exactly with: the provided context does not contain the answer'
temperature = 0

#---prep dataset---
doc_list = []
original_doc = []
with open(document_path, mode = 'r')as ds:
    for line in ds:
        doc = json.loads(line)
        doc_text = (doc['title'] + '\n' + doc['description'])
        doc_list.append(doc_text)
        original_doc.append(doc)

#---index construction---
print(f'Constructing BitConsensus index')
bitconsensus_index = build_bitconsensus(encoder, doc_list, 0.2, manager_path)

print('Constructing bm25 index')
bm25_index = build_bm25(doc_list)

#---prep query---
query_list, original_question = load_query_jsonl(query_path, question_column_title)

#---retrieval---
consolidated_retrieved_doc_id_list = hybrid_search(bitconsensus_index, encoder, bm25_index, query_list, n_candidate, final_top_n)

#---augmentation and generation---
cached_response, source_doc_id_whole = augmented_generation_pipeline(consolidated_retrieved_doc_id_list, doc_list, query_list, model, model_instruction, temperature)

#---eval---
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

        for r, source_id in enumerate(source_doc_id_whole[i]):
            if source_id in relevant_id_list:
                first_rel_pos.append(r + 1)
                break
        else:
            first_rel_pos.append(None)

        if correct_doc_retrieved_count_per_q > 0:
            hit_counter += 1
        norm_recall_score_list.append(correct_doc_retrieved_count_per_q / min(len(relevant_id_list), final_top_n))
        
    else:
        first_rel_pos.append(None)
        if 'the provided context does not contain the answer' in cached_response[i].strip().lower():
            correct_refusal += 1
        else:
            hallucination_count += 1


avg_recall_score = sum(norm_recall_score_list) / len(norm_recall_score_list)

print(f'correct refusal: {correct_refusal} out of 50')
print(f'answered: {answered}')
print(f'false refusal: {false_refusal}')
print(f'hallucinated: {hallucination_count}')
print(f'whole correct retrieval count: {whole_correct_retrieved_count} out of {whole_ground_truth_relevant_doc_count} total relevant docs')
print(f'Avg. recall@{final_top_n}: {avg_recall_score} out of 1')
print(f'hit counter: {hit_counter}')

with open(cached_response_path, 'w') as r:
    metrics_obj = {
        'Metrics':{
            'Correct refusal': f'{correct_refusal} out of 50',
            'Answer': f'{answered}',
            'False refusal': f'{false_refusal}',
            'Hallucinated': f'{hallucination_count}',
            'whole correct retrieval count': f'{whole_correct_retrieved_count} out of {whole_ground_truth_relevant_doc_count} total relevant docs',
            f'Avg. Recall@{final_top_n}': f'{avg_recall_score} out of 1',
            'hit counter': f'{hit_counter}',
            'model': model,
            'model instruction': model_instruction,
            'n_candidate before list fusion': n_candidate,
            'final top n from fused list': final_top_n
        }
    }
    r.write(json.dumps(metrics_obj) + '\n')

    for i, text in enumerate(cached_response):
        obj = {
            'question_id': original_question[i]['question_id'],
            'question': original_question[i]['question'],
            'expected answer': original_question[i]['expected_answer'],
            'first relevant doc position': first_rel_pos[i],
            'response': text,
            'source_ids': source_doc_id_whole[i]
               }
        r.write(json.dumps(obj) + '\n')
