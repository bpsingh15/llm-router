import json
from datetime import datetime
from typing import List, Dict
import os

class QueryDatabase:
    def __init__(self, filename="queries.json"):
        self.filename = filename
        self.data = self._load_data()
    
    def _load_data(self) -> List[Dict]:
        """Load existing data or create new file"""
        if os.path.exists(self.filename):
            with open(self.filename, 'r') as f:
                return json.load(f)
        return []
    
    def _save_data(self):
        """Save data to file"""
        with open(self.filename, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def add_query(self, query: str, model: str, cost: float, tokens: int):
        """Add a new query to the database"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "model": model,
            "cost": cost,
            "tokens": tokens
        }
        self.data.append(entry)
        self._save_data()
    
    def get_stats(self) -> Dict:
        """Calculate statistics"""
        if not self.data:
            return {
                "total_queries": 0,
                "total_cost": 0,
                "gpt4o_count": 0,
                "gpt4mini_count": 0,
                "estimated_savings": 0,
                "recent_queries": []
            }
        
        gpt4o_count = sum(1 for q in self.data if q['model'] == 'gpt-4o')
        gpt4mini_count = sum(1 for q in self.data if q['model'] == 'gpt-4o-mini')
        total_cost = sum(q['cost'] for q in self.data)
        
        # Calculate what it would have cost if everything used GPT-4o
        gpt4o_price_per_1k = 0.0025  # $2.50 per 1M input tokens = $0.0025 per 1k
        total_tokens = sum(q['tokens'] for q in self.data)
        cost_if_all_gpt4o = (total_tokens / 1000) * gpt4o_price_per_1k
        
        estimated_savings = cost_if_all_gpt4o - total_cost
        
        return {
            "total_queries": len(self.data),
            "total_cost": round(total_cost, 4),
            "gpt4o_count": gpt4o_count,
            "gpt4mini_count": gpt4mini_count,
            "estimated_savings": round(estimated_savings, 4),
            "recent_queries": self.data[-10:]  # Last 10 queries
        }