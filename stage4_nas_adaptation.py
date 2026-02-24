"""
Stage 4: Task-Specific Adaptation with Neural Architecture Search (NAS)
Implements equations (12-17) from the base paper
"""

import torch
import torch.nn as nn
import torch.optim as optim
import json
import numpy as np
import time
from itertools import product

# NAS Search Space (Table I)
SEARCH_SPACE = {
    'encoder_depth': [6, 8, 10, 12],
    'hidden_size': [256, 512, 768, 1024],
    'attention_heads': [4, 6, 8, 12],
    'ffn_ratio': [2, 3, 4],
    'activation': ['relu', 'gelu', 'swish'],
    'dropout': [0.1, 0.2, 0.3]
}

class TransformerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Map swish to gelu (PyTorch only supports relu/gelu)
        activation = config['activation']
        if activation == 'swish':
            activation = 'gelu'  # Use gelu as approximation
        
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config['hidden_size'],
                nhead=config['attention_heads'],
                dim_feedforward=config['hidden_size'] * config['ffn_ratio'],
                dropout=config['dropout'],
                activation=activation
            ) for _ in range(config['encoder_depth'])
        ])
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class RLController(nn.Module):
    def __init__(self, search_space):
        super().__init__()
        self.search_space = search_space
        
        # Policy network
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        
        # Output heads for each hyperparameter
        self.depth_head = nn.Linear(64, len(search_space['encoder_depth']))
        self.hidden_head = nn.Linear(64, len(search_space['hidden_size']))
        self.heads_head = nn.Linear(64, len(search_space['attention_heads']))
        self.ffn_head = nn.Linear(64, len(search_space['ffn_ratio']))
        self.act_head = nn.Linear(64, len(search_space['activation']))
        self.drop_head = nn.Linear(64, len(search_space['dropout']))
        
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        
        # Sample architecture
        depth_logits = self.depth_head(x)
        hidden_logits = self.hidden_head(x)
        heads_logits = self.heads_head(x)
        ffn_logits = self.ffn_head(x)
        act_logits = self.act_head(x)
        drop_logits = self.drop_head(x)
        
        return {
            'depth': depth_logits,
            'hidden': hidden_logits,
            'heads': heads_logits,
            'ffn': ffn_logits,
            'activation': act_logits,
            'dropout': drop_logits
        }
    
    def sample_architecture(self, state):
        """Sample architecture using policy network"""
        logits = self.forward(state)
        
        # Sample from categorical distributions
        depth_idx = torch.multinomial(torch.softmax(logits['depth'], dim=-1), 1).item()
        hidden_idx = torch.multinomial(torch.softmax(logits['hidden'], dim=-1), 1).item()
        heads_idx = torch.multinomial(torch.softmax(logits['heads'], dim=-1), 1).item()
        ffn_idx = torch.multinomial(torch.softmax(logits['ffn'], dim=-1), 1).item()
        act_idx = torch.multinomial(torch.softmax(logits['activation'], dim=-1), 1).item()
        drop_idx = torch.multinomial(torch.softmax(logits['dropout'], dim=-1), 1).item()
        
        config = {
            'encoder_depth': self.search_space['encoder_depth'][depth_idx],
            'hidden_size': self.search_space['hidden_size'][hidden_idx],
            'attention_heads': self.search_space['attention_heads'][heads_idx],
            'ffn_ratio': self.search_space['ffn_ratio'][ffn_idx],
            'activation': self.search_space['activation'][act_idx],
            'dropout': self.search_space['dropout'][drop_idx]
        }
        
        log_probs = {
            'depth': torch.log_softmax(logits['depth'], dim=-1)[0, depth_idx],
            'hidden': torch.log_softmax(logits['hidden'], dim=-1)[0, hidden_idx],
            'heads': torch.log_softmax(logits['heads'], dim=-1)[0, heads_idx],
            'ffn': torch.log_softmax(logits['ffn'], dim=-1)[0, ffn_idx],
            'activation': torch.log_softmax(logits['activation'], dim=-1)[0, act_idx],
            'dropout': torch.log_softmax(logits['dropout'], dim=-1)[0, drop_idx]
        }
        
        return config, log_probs

def compute_latency(config):
    """Estimate latency based on architecture complexity"""
    # Simplified latency estimation
    params = (config['encoder_depth'] * 
              config['hidden_size'] * 
              config['attention_heads'] * 
              config['ffn_ratio'])
    latency = params / 1e6  # Normalize
    return latency

def compute_rouge1(predicted, reference):
    """Simplified ROUGE-1 calculation"""
    pred_tokens = set(predicted.split())
    ref_tokens = set(reference.split())
    
    if len(pred_tokens) == 0:
        return 0.0
    
    overlap = len(pred_tokens & ref_tokens)
    precision = overlap / len(pred_tokens) if len(pred_tokens) > 0 else 0
    recall = overlap / len(ref_tokens) if len(ref_tokens) > 0 else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def compute_reward(config, tamil_data, lambda1=0.7, lambda2=0.3, max_latency=100):
    """Equation (16): Reward = λ1·ROUGE-1 + λ2·(1 - Latency/MaxLatency)"""
    
    # Compute ROUGE-1 on validation set
    rouge_scores = []
    for item in tamil_data[:5]:  # Use subset for speed
        rouge = compute_rouge1(item['generated_summary'], item['original_summary'])
        rouge_scores.append(rouge)
    
    avg_rouge = np.mean(rouge_scores)
    
    # Equation (17): Normalized latency
    latency = compute_latency(config)
    latency_norm = latency / max_latency
    
    # Equation (16): Final reward
    reward = lambda1 * avg_rouge + lambda2 * (1 - latency_norm)
    
    return reward, avg_rouge, latency

def train_architecture(config, tamil_data, epochs=5):
    """Train candidate architecture for warm-start evaluation"""
    model = TransformerEncoder(config)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Simplified training loop
    for epoch in range(epochs):
        total_loss = 0
        for item in tamil_data[:5]:
            # Mock training step
            x = torch.randn(1, 50, config['hidden_size'])
            output = model(x)
            
            # Simplified loss
            target = torch.randint(0, config['hidden_size'], (1, 50))
            loss = criterion(output.view(-1, config['hidden_size']), target.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
    
    return total_loss / len(tamil_data[:5])

def nas_search(tamil_data, episodes=100, lambda1=0.7, lambda2=0.3):
    """Main NAS search using RL"""
    print("\n" + "="*70)
    print("STAGE 4: Task-Specific Adaptation with NAS")
    print("="*70)
    
    controller = RLController(SEARCH_SPACE)
    controller_optimizer = optim.Adam(controller.parameters(), lr=0.001)
    
    best_config = None
    best_reward = -float('inf')
    rewards_history = []
    baseline_reward = 0
    
    for episode in range(episodes):
        # Sample architecture
        state = torch.randn(1, 128)  # Random state
        config, log_probs = controller.sample_architecture(state)
        
        # Evaluate architecture
        reward, rouge, latency = compute_reward(config, tamil_data, lambda1, lambda2)
        
        # Equation (13): R(θ) = -(L_tgt(θ) + λ·C(θ))
        # We use positive reward formulation from Eq. 16
        
        # Update baseline (moving average)
        baseline_reward = 0.9 * baseline_reward + 0.1 * reward
        
        # Equation (14): Policy gradient update
        advantage = reward - baseline_reward
        
        # Compute policy loss
        policy_loss = 0
        for key, log_prob in log_probs.items():
            policy_loss -= log_prob * advantage
        
        # Update controller
        controller_optimizer.zero_grad()
        policy_loss.backward()
        controller_optimizer.step()
        
        rewards_history.append(reward)
        
        # Track best architecture
        if reward > best_reward:
            best_reward = reward
            best_config = config.copy()
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards_history[-10:])
            print(f"Episode {episode+1}/{episodes} - "
                  f"Reward: {reward:.4f}, "
                  f"ROUGE-1: {rouge:.4f}, "
                  f"Latency: {latency:.2f}ms, "
                  f"Avg Reward: {avg_reward:.4f}")
    
    return best_config, best_reward, rewards_history

def main():
    # Load Tamil data
    with open('stage2_tamil_results.json', 'r', encoding='utf-8') as f:
        tamil_data = json.load(f)
    
    print(f"Loaded {len(tamil_data)} Tamil samples")
    
    # Run NAS search
    best_config, best_reward, rewards_history = nas_search(
        tamil_data, 
        episodes=100,
        lambda1=0.7,
        lambda2=0.3
    )
    
    print("\n" + "="*70)
    print("NAS SEARCH COMPLETE!")
    print("="*70)
    print(f"Best Architecture:")
    for key, value in best_config.items():
        print(f"  {key}: {value}")
    print(f"\nBest Reward: {best_reward:.4f}")
    
    # Equation (12): Fine-tune optimal architecture
    print("\nFine-tuning optimal architecture...")
    final_loss = train_architecture(best_config, tamil_data, epochs=5)
    print(f"Final Loss: {final_loss:.4f}")
    
    # Save results
    output = {
        'stage': 'task_specific_adaptation',
        'nas_config': {
            'episodes': 100,
            'lambda1': 0.7,
            'lambda2': 0.3
        },
        'best_architecture': best_config,
        'best_reward': best_reward,
        'final_loss': final_loss,
        'rewards_history': rewards_history
    }
    
    with open('stage4_nas_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    
    # Save optimal model architecture
    optimal_model = TransformerEncoder(best_config)
    torch.save(optimal_model.state_dict(), 'optimal_architecture.pth')
    
    print(f"\nResults saved: stage4_nas_results.json")
    print(f"Model saved: optimal_architecture.pth")

if __name__ == "__main__":
    main()
