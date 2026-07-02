class PromptBuilder:
    def build_prompt(self, query, retrieved_chunks):
        context = "\n\n".join(retrieved_chunks)

        prompt = f"""
You are a helpful AI assistant.

Answer the user's question ONLY using the context provided below.

If the answer is not present in the context, simply say:
"I couldn't find the answer in the provided document."

Context:
{context}

Question:
{query}

Answer:
"""
        return prompt
