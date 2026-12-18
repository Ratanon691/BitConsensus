initial_manager_path = 'RAG/bitconsensus/manager/AG_news_manager'
saved_manager_path = 'api/manager/AG_news_api_manager'


corpus_path = 'dataset/AG_news/corpus.jsonl'
saved_corpus_path = 'api/corpus/AG_news_api_corpus.jsonl'
model = 'gemma3'
model_instruction = 'You are answering questions using news articles. Read the context below carefully. If the context fully or partly answers the question, answer in one or two complete sentences in your own words, using only facts stated in the context. The answer may be worded differently from the question, so look for the meaning, not the exact words. Do not copy headlines. Only if none of the context is related to the question, reply exactly with: the provided context does not contain the answer'
temperature = 0
n_candidate = 20
final_top_n = 3
