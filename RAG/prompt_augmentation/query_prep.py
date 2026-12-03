import json
import ollama

def load_query_jsonl(query_path: str, question_column_title: str):
    query_list = []
    original_question = []
    with open(query_path, mode = 'r') as queries:
        for q in queries:
            question = json.loads(q)
            question_text = question[question_column_title]
            query_list.append(question_text)
            original_question.append(question)
    return query_list, original_question

def context_prep(retrieved_doc_id_list: list, doc_list: list):
    context_list_per_q = []
    source_doc_id_whole = []
    for doc_id_list in retrieved_doc_id_list:
        retrieved_context = ''
        source_id_per_q = []
        for i, doc_id in enumerate(doc_id_list):
            doc_text = doc_list[doc_id]
            retrieved_context += f'Context#{i + 1}: ' 'Content: ' + doc_text + '\n' + '----------' +'\n'
            source_id_per_q.append(doc_id)
        context_list_per_q.append(retrieved_context)
        source_doc_id_whole.append(source_id_per_q)
    return context_list_per_q, source_doc_id_whole

def prompt_augmentation(context_list_per_q: list, query_list: list, model_instruction: str):
    augmented_prompt_list = []
    for i, q in enumerate(query_list):
        augmented_prompt = model_instruction + '\n' + context_list_per_q[i] + '\n' + f'Question: {q}' + '\n' + 'Your answer:'
        augmented_prompt_list.append(augmented_prompt)
    return augmented_prompt_list

def augmented_generation( augmented_prompt_list: list, model = 'gemma3', temperature = 0):
    cached_response = []
    for prompt in augmented_prompt_list:
        response = ollama.chat(model, messages = [{
            'role' : 'user',
            'content': prompt
        }], options = {
            'temperature': temperature
        })
        cached_response.append(response.message.content)
    return cached_response

def augmented_generation_pipeline(retrieved_doc_id_list: list, doc_list: list, query_list: list, model, model_instruction, temperature):
    context_list_per_q, source_doc_id_whole = context_prep(retrieved_doc_id_list, doc_list)
    augmented_prompt_list = prompt_augmentation(context_list_per_q, query_list, model_instruction)
    cached_response = augmented_generation(augmented_prompt_list, model, temperature)
    return cached_response, source_doc_id_whole
