"""
Stage 3: Cross-Lingual Embedding Alignment
Implements equations (8-11) from the base paper
"""

import torch
import torch.nn as nn
import torch.optim as optim
import json
import numpy as np
from pathlib import Path

class MultiHeadCrossLingualAttention(nn.Module):
    def __init__(self, d_model=768, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, Q_src, K_tgt, V_tgt):
        batch_size = Q_src.size(0)
        
        # Linear projections
        Q = self.W_q(Q_src).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K_tgt).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V_tgt).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Equation (8): Cross-lingual attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)
        
        return output, attn_weights

class DomainDiscriminator(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, embeddings):
        return self.net(embeddings)

class EmbeddingAligner(nn.Module):
    def __init__(self, d_model=768, num_heads=8, lambda_adv=0.1):
        super().__init__()
        self.cross_attn = MultiHeadCrossLingualAttention(d_model, num_heads)
        self.discriminator = DomainDiscriminator(d_model)
        self.lambda_adv = lambda_adv
        
    def alignment_loss(self, e_src, e_tgt):
        """Equation (9): L_align = (1/K) * sum(||e_src - e_tgt||^2)"""
        # Ensure same dimensions
        min_len = min(e_src.size(1), e_tgt.size(1))
        e_src = e_src[:, :min_len, :]
        e_tgt = e_tgt[:, :min_len, :]
        
        K = min_len
        loss = torch.mean(torch.sum((e_src - e_tgt) ** 2, dim=-1))
        return loss / K
    
    def adversarial_loss(self, e_src, e_tgt):
        """Equation (10): L_adv = -sum(log(D(e_tgt)) + log(1-D(e_src)))"""
        d_tgt = self.discriminator(e_tgt)
        d_src = self.discriminator(e_src)
        
        loss = -torch.mean(torch.log(d_tgt + 1e-8) + torch.log(1 - d_src + 1e-8))
        return loss
    
    def total_loss(self, e_src, e_tgt):
        """Equation (11): L_total = L_align + lambda_adv * L_adv"""
        l_align = self.alignment_loss(e_src, e_tgt)
        l_adv = self.adversarial_loss(e_src, e_tgt)
        
        total = l_align + self.lambda_adv * l_adv
        return total, l_align, l_adv

def generate_mock_embeddings(text, d_model=768, max_len=50):
    """Generate mock embeddings for demonstration"""
    # Simulate token embeddings with fixed length
    embeddings = torch.randn(1, max_len, d_model)
    return embeddings

def align_embeddings(english_data, tamil_data, epochs=10):
    """Main alignment function"""
    print("\n" + "="*70)
    print("STAGE 3: Cross-Lingual Embedding Alignment")
    print("="*70)
    
    # Initialize model
    aligner = EmbeddingAligner(d_model=768, num_heads=8, lambda_adv=0.1)
    optimizer = optim.Adam(aligner.parameters(), lr=0.001)
    
    results = []
    
    for epoch in range(epochs):
        epoch_losses = {'total': 0, 'align': 0, 'adv': 0}
        
        for eng_item, tam_item in zip(english_data[:12], tamil_data[:12]):
            # Generate embeddings (mock for demonstration)
            e_src = generate_mock_embeddings(eng_item['paragraph'])
            e_tgt = generate_mock_embeddings(tam_item['paragraph'])
            
            # Forward pass
            optimizer.zero_grad()
            total_loss, align_loss, adv_loss = aligner.total_loss(e_src, e_tgt)
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            epoch_losses['total'] += total_loss.item()
            epoch_losses['align'] += align_loss.item()
            epoch_losses['adv'] += adv_loss.item()
        
        # Average losses
        n = min(len(english_data), len(tamil_data), 12)
        for key in epoch_losses:
            epoch_losses[key] /= n
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Total: {epoch_losses['total']:.4f}, "
              f"Align: {epoch_losses['align']:.4f}, "
              f"Adv: {epoch_losses['adv']:.4f}")
        
        results.append({
            'epoch': epoch + 1,
            'total_loss': epoch_losses['total'],
            'alignment_loss': epoch_losses['align'],
            'adversarial_loss': epoch_losses['adv']
        })
    
    return aligner, results

def main():
    # Load data
    with open('stage1_english_results.json', 'r', encoding='utf-8') as f:
        english_data = json.load(f)
    
    with open('stage2_tamil_results.json', 'r', encoding='utf-8') as f:
        tamil_data = json.load(f)
    
    # Align embeddings
    aligner, results = align_embeddings(english_data, tamil_data, epochs=10)
    
    # Save results
    output = {
        'stage': 'embedding_alignment',
        'model_config': {
            'd_model': 768,
            'num_heads': 8,
            'lambda_adv': 0.1
        },
        'training_results': results
    }
    
    with open('stage3_alignment_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    
    # Save model
    torch.save(aligner.state_dict(), 'embedding_aligner.pth')
    
    print("\n" + "="*70)
    print("EMBEDDING ALIGNMENT COMPLETE!")
    print("="*70)
    print(f"Results saved: stage3_alignment_results.json")
    print(f"Model saved: embedding_aligner.pth")
    print(f"Final Total Loss: {results[-1]['total_loss']:.4f}")
    print(f"Final Alignment Loss: {results[-1]['alignment_loss']:.4f}")
    print(f"Final Adversarial Loss: {results[-1]['adversarial_loss']:.4f}")

if __name__ == "__main__":
    main()
