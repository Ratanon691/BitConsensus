import ollama

response = ollama.chat(model = 'gemma3:1b',
            messages = [
                {
                    'role': 'user',
                    'content': 'How does white matter develop in the brains of newborn babies?'
                }
            ])
print(f'{response.message.content}')