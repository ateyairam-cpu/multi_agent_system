# multi_agent_system.py
# Chat-Style Multi-Agent System with Memory Recall

import math
from collections import defaultdict, Counter
from datetime import datetime
from typing import List, Dict, Any

# ----------------------------- Utilities ---------------------------------
def now_ts():
    return datetime.utcnow().isoformat() + "Z"

def cosine_sim(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    denom_a = math.sqrt(sum(x * x for x in a))
    denom_b = math.sqrt(sum(y * y for y in b))
    if denom_a == 0 or denom_b == 0:
        return 0.0
    return num / (denom_a * denom_b)

# --------------------------- Memory Agent --------------------------------
class MemoryAgent:
    def __init__(self):
        self.conversations: List[Dict[str, Any]] = []
        self.knowledge: List[Dict[str, Any]] = []
        self.vocab = {}
        self.kb_vectors: List[List[float]] = []

    def add_conversation(self, speaker: str, text: str):
        rec = {'ts': now_ts(), 'speaker': speaker, 'text': text}
        self.conversations.append(rec)

    def add_fact(self, topic: str, content: str, source: str, agent: str, confidence: float = 0.8):
        rec = {
            'id': len(self.knowledge) + 1,
            'ts': now_ts(),
            'topic': topic,
            'content': content,
            'source': source,
            'agent': agent,
            'confidence': confidence
        }
        self.knowledge.append(rec)
        self._index_fact_vector(rec)
        return rec

    def _tokenize(self, text: str):
        return [w.lower() for w in ''.join(ch if ch.isalnum() else ' ' for ch in text).split() if w]

    def _index_fact_vector(self, fact_rec: Dict[str, Any]):
        tokens = self._tokenize(fact_rec['topic'] + ' ' + fact_rec['content'])
        for t in tokens:
            if t not in self.vocab:
                self.vocab[t] = len(self.vocab)
        vec = [0.0] * len(self.vocab)
        counts = Counter(tokens)
        for t, c in counts.items():
            vec[self.vocab[t]] = float(c)
        for i in range(len(self.kb_vectors)):
            if len(self.kb_vectors[i]) < len(self.vocab):
                self.kb_vectors[i].extend([0.0] * (len(self.vocab) - len(self.kb_vectors[i])))
        self.kb_vectors.append(vec)

    def search(self, query: str, top_k: int = 3):
        tokens = self._tokenize(query)
        if not tokens:
            return []
        qvec = [0.0] * len(self.vocab)
        for t in tokens:
            if t in self.vocab:
                qvec[self.vocab[t]] += 1.0
        sims = []
        for idx, fact in enumerate(self.knowledge):
            sim = cosine_sim(qvec, self.kb_vectors[idx]) if idx < len(self.kb_vectors) else 0.0
            sims.append((fact, sim))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:top_k]

# -------------------------- Research Agent -------------------------------
class ResearchAgent:
    def __init__(self, memory: MemoryAgent):
        self.memory = memory
        self.mock_kb = [
            {'title': 'Gradient Descent', 'content': 'An iterative optimization algorithm.'},
            {'title': 'Adam Optimizer', 'content': 'Adaptive moment estimation combining RMSProp and momentum.'},
            {'title': 'SGD', 'content': 'Stochastic gradient descent, simple and effective for large datasets.'},
            {'title': 'Transformers', 'content': 'Attention-based architectures for sequence processing.'},
            {'title': 'RNN', 'content': 'Recurrent neural networks for sequential data.'},
            {'title': 'Q-Learning', 'content': 'Value-based reinforcement learning algorithm.'},
        ]

    def research(self, query: str):
        qtokens = set(query.lower().split())
        results = []
        for doc in self.mock_kb:
            tokens = set((doc['title'] + " " + doc['content']).lower().split())
            if qtokens & tokens:  # overlap
                fact = self.memory.add_fact(topic=doc['title'], content=doc['content'],
                                            source='mock_kb', agent='ResearchAgent', confidence=0.7)
                results.append(fact)
        return results

# -------------------------- Analysis Agent -------------------------------
class AnalysisAgent:
    def __init__(self, memory: MemoryAgent):
        self.memory = memory

    def analyze(self, facts):
        if not facts:
            return "I couldn't find relevant information."
        scores = []
        for f in facts:
            score = 0.5
            if "adaptive" in f['content'].lower():
                score += 0.2
            if "transformer" in f['topic'].lower():
                score += 0.1
            scores.append((f['topic'], score))
        scores.sort(key=lambda x: x[1], reverse=True)
        best = scores[0][0]
        return f"Based on my analysis, **{best}** seems most effective."

# ---------------------------- Coordinator --------------------------------
class Coordinator:
    def __init__(self):
        self.memory = MemoryAgent()
        self.research = ResearchAgent(self.memory)
        self.analysis = AnalysisAgent(self.memory)

    def handle(self, query: str):
        self.memory.add_conversation("user", query)

        # If the user asks about memory recall
        if "remember" in query.lower():
            recall = self.memory.search(query)
            if not recall:
                answer = "I don't recall anything about that yet."
            else:
                answer = "Here’s what I remember:\n"
                for fact, score in recall:
                    answer += f"- {fact['topic']}: {fact['content']} (relevance {score:.2f})\n"
            self.memory.add_conversation("assistant", answer)
            return answer

        # Otherwise: research + analysis
        research_results = self.research.research(query)
        analysis_result = self.analysis.analyze(research_results)
        self.memory.add_conversation("assistant", analysis_result)
        return analysis_result

# --------------------------- Chat Loop -----------------------------------
if __name__ == "__main__":
    print("🤖 Multi-Agent Chat System Ready. Type 'exit' to quit.\n")
    coord = Coordinator()
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye! 👋")
            break
        response = coord.handle(user_input)
        print("Assistant:", response)
