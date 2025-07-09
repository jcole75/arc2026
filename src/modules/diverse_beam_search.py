#!/usr/bin/env python3
"""
Diverse Beam Search implementation for ARC Prize 2025 solution.

This module implements diverse beam search as described in the paper:
"Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models"
by Vijayakumar et al. (2016)

The algorithm maintains multiple groups of beams, where each group is encouraged
to generate diverse outputs by penalizing tokens that were chosen by previous groups.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple, Optional
import copy
from dataclasses import dataclass


@dataclass
class DiverseBeamSearchConfig:
    """Configuration for diverse beam search."""
    num_groups: int = 2  # Number of diverse groups (M in paper)
    beam_size: int = 4   # Total beam size (B in paper)
    diversity_penalty: float = 0.5  # Lambda in paper - diversity penalty strength
    max_length: int = 512
    min_length: int = 1
    early_stopping: bool = True
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    
    @property
    def group_size(self) -> int:
        """Size of each group (B/M in paper)."""
        return self.beam_size // self.num_groups
    
    def __post_init__(self):
        if self.beam_size % self.num_groups != 0:
            raise ValueError(f"beam_size ({self.beam_size}) must be divisible by num_groups ({self.num_groups})")


class DiverseBeamSearchState:
    """Maintains the state for diverse beam search."""
    
    def __init__(self, config: DiverseBeamSearchConfig, batch_size: int, vocab_size: int, device: torch.device):
        self.config = config
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.device = device
        
        # Initialize state for each group
        self.group_states = []
        for group_idx in range(config.num_groups):
            group_state = {
                'sequences': torch.zeros(batch_size, config.group_size, 1, dtype=torch.long, device=device),
                'scores': torch.zeros(batch_size, config.group_size, device=device),
                'log_probs': torch.zeros(batch_size, config.group_size, 1, device=device),
                'finished': torch.zeros(batch_size, config.group_size, dtype=torch.bool, device=device),
                'finished_sequences': [],
                'finished_scores': [],
            }
            self.group_states.append(group_state)
        
        self.current_length = 1


class DiverseBeamSearch:
    """Diverse beam search implementation."""
    
    def __init__(self, config: DiverseBeamSearchConfig):
        self.config = config
    
    def add_diversity_penalty(self, 
                            logits: torch.Tensor, 
                            group_idx: int, 
                            current_step: int, 
                            previous_group_choices: List[torch.Tensor]) -> torch.Tensor:
        """
        Add diversity penalty to logits based on previous groups' choices - optimized version.
        
        Args:
            logits: (batch_size, group_size, vocab_size) - current logits
            group_idx: Current group index
            current_step: Current decoding step
            previous_group_choices: List of previous groups' token choices at this step
            
        Returns:
            Modified logits with diversity penalty applied
        """
        if not previous_group_choices:
            return logits
            
        modified_logits = logits.clone()
        batch_size, group_size, vocab_size = logits.shape
        
        # Apply penalty for tokens chosen by previous groups - vectorized version
        for prev_group_choices in previous_group_choices:
            if prev_group_choices is not None:
                # prev_group_choices: (batch_size, prev_group_size)
                # Create a mask for penalized tokens
                penalty_mask = torch.zeros_like(modified_logits, dtype=torch.bool)
                
                # Vectorized penalty application
                for batch_idx in range(batch_size):
                    for beam_idx in range(group_size):
                        penalty_tokens = prev_group_choices[batch_idx]  # All tokens chosen by prev group
                        penalty_mask[batch_idx, beam_idx, penalty_tokens] = True
                
                # Apply penalty where mask is True
                modified_logits[penalty_mask] -= self.config.diversity_penalty
        
        return modified_logits
    
    def beam_step(self, 
                  logits: torch.Tensor, 
                  sequences: torch.Tensor, 
                  scores: torch.Tensor, 
                  finished: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform one step of beam search for a single group.
        
        Args:
            logits: (batch_size, group_size, vocab_size)
            sequences: (batch_size, group_size, seq_len)
            scores: (batch_size, group_size)
            finished: (batch_size, group_size)
            
        Returns:
            Tuple of (new_sequences, new_scores, new_finished, chosen_tokens)
        """
        batch_size, group_size, vocab_size = logits.shape
        current_length = sequences.shape[-1]
        
        # Convert logits to log probabilities
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Add current log probs to cumulative scores
        # scores: (batch_size, group_size) -> (batch_size, group_size, 1)
        # log_probs: (batch_size, group_size, vocab_size)
        candidate_scores = scores.unsqueeze(-1) + log_probs
        
        # Flatten for top-k selection: (batch_size, group_size * vocab_size)
        candidate_scores_flat = candidate_scores.view(batch_size, -1)
        
        # Get top group_size candidates for each batch
        top_scores, top_indices = torch.topk(candidate_scores_flat, self.config.group_size, dim=-1)
        
        # Convert flat indices back to (beam_idx, token_idx)
        beam_indices = top_indices // vocab_size  # (batch_size, group_size)
        token_indices = top_indices % vocab_size   # (batch_size, group_size)
        
        # Gather sequences based on beam indices
        batch_indices = torch.arange(batch_size, device=self.device).unsqueeze(1)
        selected_sequences = sequences[batch_indices, beam_indices]  # (batch_size, group_size, seq_len)
        
        # Append new tokens
        new_sequences = torch.cat([selected_sequences, token_indices.unsqueeze(-1)], dim=-1)
        
        # Update scores
        new_scores = top_scores
        
        # Update finished status (assuming EOS token is 1, PAD is 0)
        eos_token_id = 1  # This should be configurable
        newly_finished = (token_indices == eos_token_id)
        new_finished = finished[batch_indices, beam_indices] | newly_finished
        
        # Set scores of finished beams to very negative to avoid selection
        new_scores = torch.where(new_finished, torch.full_like(new_scores, -1e9), new_scores)
        
        return new_sequences, new_scores, new_finished, token_indices
    
    def search(self, 
               model: torch.nn.Module, 
               input_ids: torch.Tensor, 
               attention_mask: Optional[torch.Tensor] = None,
               **generation_kwargs) -> Dict[str, torch.Tensor]:
        """
        Perform diverse beam search.
        
        Args:
            model: The language model
            input_ids: (batch_size, input_length)
            attention_mask: (batch_size, input_length)
            **generation_kwargs: Additional generation parameters
            
        Returns:
            Dictionary containing generated sequences and scores
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        self.device = device  # Store device for use in beam_step
        
        # Initialize model's encoder if it's a sequence-to-sequence model
        if hasattr(model, 'encoder') and hasattr(model, 'decoder'):
            # Cache encoder outputs to avoid recomputing them
            with torch.no_grad():
                encoder_outputs = model.encoder(input_ids, attention_mask=attention_mask)
            # For T5-style models, we need to handle this differently
            decoder_start_token_id = getattr(model.config, 'decoder_start_token_id', 0)
        else:
            encoder_outputs = None
            decoder_start_token_id = input_ids[0, 0].item()  # Use first token as start
        
        # Initialize state
        vocab_size = model.config.vocab_size
        state = DiverseBeamSearchState(self.config, batch_size, vocab_size, device)
        
        # Initialize all groups with start token
        start_token = torch.full((batch_size, self.config.group_size, 1), 
                               decoder_start_token_id, dtype=torch.long, device=device)
        
        for group_idx in range(self.config.num_groups):
            state.group_states[group_idx]['sequences'] = start_token.clone()
        
        # Store previous groups' choices for diversity penalty
        previous_group_choices = []
        
        # Main generation loop - optimized for performance
        for step in range(self.config.max_length - 1):
            current_group_choices = []
            
            # Process each group sequentially (required for diversity penalty)
            for group_idx in range(self.config.num_groups):
                group_state = state.group_states[group_idx]
                
                # Skip if all beams in this group are finished
                if group_state['finished'].all():
                    current_group_choices.append(None)
                    continue
                
                # Prepare input for this group
                current_sequences = group_state['sequences']  # (batch_size, group_size, seq_len)
                
                # Get logits from model
                if encoder_outputs is not None:
                    # For encoder-decoder models
                    logits = self._get_decoder_logits(model, current_sequences, encoder_outputs, attention_mask)
                else:
                    # For decoder-only models
                    logits = self._get_logits(model, current_sequences)
                
                # Apply diversity penalty based on previous groups
                if group_idx > 0:
                    logits = self.add_diversity_penalty(logits, group_idx, step, previous_group_choices)
                
                # Perform beam search step
                new_sequences, new_scores, new_finished, chosen_tokens = self.beam_step(
                    logits, current_sequences, group_state['scores'], group_state['finished']
                )
                
                # Update group state
                group_state['sequences'] = new_sequences
                group_state['scores'] = new_scores
                group_state['finished'] = new_finished
                
                # Store choices for diversity penalty
                current_group_choices.append(chosen_tokens)
            
            # Update previous choices for next iteration
            previous_group_choices = current_group_choices
            
            # Check if all groups are finished
            all_finished = all(
                group_state['finished'].all() 
                for group_state in state.group_states
            )
            if self.config.early_stopping and all_finished:
                break
        
        # Collect results from all groups
        all_sequences = []
        all_scores = []
        
        for group_state in state.group_states:
            all_sequences.append(group_state['sequences'])
            all_scores.append(group_state['scores'])
        
        # Find the maximum sequence length across all groups
        max_seq_len = max(seq.shape[-1] for seq in all_sequences)
        
        # Pad all sequences to the same length
        padded_sequences = []
        for sequences in all_sequences:
            batch_size, group_size, current_seq_len = sequences.shape
            if current_seq_len < max_seq_len:
                # Pad with the tokenizer's pad token (assuming 0, or could use tokenizer.pad_token_id)
                pad_length = max_seq_len - current_seq_len
                padding = torch.zeros(batch_size, group_size, pad_length, 
                                    dtype=sequences.dtype, device=sequences.device)
                padded_seq = torch.cat([sequences, padding], dim=-1)
            else:
                padded_seq = sequences
            padded_sequences.append(padded_seq)
        
        # Concatenate results: (batch_size, total_beam_size, seq_len)
        final_sequences = torch.cat(padded_sequences, dim=1)
        final_scores = torch.cat(all_scores, dim=1)
        
        # Sort by scores (descending)
        sorted_indices = torch.argsort(final_scores, dim=1, descending=True)
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
        
        sorted_sequences = final_sequences[batch_indices, sorted_indices]
        sorted_scores = final_scores[batch_indices, sorted_indices]
        
        return {
            'sequences': sorted_sequences,
            'scores': sorted_scores,
            'num_groups': self.config.num_groups,
            'group_size': self.config.group_size
        }
    
    def _get_logits(self, model: torch.nn.Module, sequences: torch.Tensor) -> torch.Tensor:
        """Get logits for decoder-only models."""
        batch_size, group_size, seq_len = sequences.shape
        
        # Reshape to (batch_size * group_size, seq_len)
        flat_sequences = sequences.view(-1, seq_len)
        
        # Get model outputs
        with torch.no_grad():
            outputs = model(flat_sequences)
            logits = outputs.logits[:, -1, :]  # Get last token logits
        
        # Reshape back to (batch_size, group_size, vocab_size)
        vocab_size = logits.shape[-1]
        return logits.view(batch_size, group_size, vocab_size)
    
    def _get_decoder_logits(self, model: torch.nn.Module, sequences: torch.Tensor, 
                          encoder_outputs, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get logits for encoder-decoder models - optimized version."""
        batch_size, group_size, seq_len = sequences.shape
        
        # Reshape to (batch_size * group_size, seq_len)
        flat_sequences = sequences.view(-1, seq_len)
        
        # Repeat encoder outputs for each beam - more efficient expansion
        if hasattr(encoder_outputs, 'last_hidden_state'):
            encoder_hidden_states = encoder_outputs.last_hidden_state
        else:
            encoder_hidden_states = encoder_outputs
            
        # More efficient expansion using repeat_interleave
        input_seq_len = encoder_hidden_states.shape[1]
        expanded_encoder_outputs = encoder_hidden_states.repeat_interleave(group_size, dim=0)
        
        # Expand attention mask if provided - more efficient
        expanded_attention_mask = None
        if attention_mask is not None:
            expanded_attention_mask = attention_mask.repeat_interleave(group_size, dim=0)
        
        # Get model outputs with mixed precision support
        with torch.no_grad():
            # Use model.generate's internal decoder logic if available
            if hasattr(model, 'generate') and hasattr(model, 'config'):
                # Try to use model's built-in generation utilities
                try:
                    outputs = model.decoder(
                        input_ids=flat_sequences,
                        encoder_hidden_states=expanded_encoder_outputs,
                        encoder_attention_mask=expanded_attention_mask,
                        use_cache=False,  # Disable caching for memory efficiency
                    )
                    logits = outputs.last_hidden_state[:, -1, :]  # Get last token logits
                    
                    # Apply language model head if it exists
                    if hasattr(model, 'lm_head'):
                        logits = model.lm_head(logits)
                except Exception:
                    # Fallback to basic forward pass
                    outputs = model(
                        input_ids=flat_sequences,
                        encoder_hidden_states=expanded_encoder_outputs,
                        encoder_attention_mask=expanded_attention_mask,
                    )
                    logits = outputs.logits[:, -1, :]
            else:
                outputs = model.decoder(
                    input_ids=flat_sequences,
                    encoder_hidden_states=expanded_encoder_outputs,
                    encoder_attention_mask=expanded_attention_mask,
                )
                logits = outputs.last_hidden_state[:, -1, :]
                
                # Apply language model head if it exists
                if hasattr(model, 'lm_head'):
                    logits = model.lm_head(logits)
        
        # Reshape back to (batch_size, group_size, vocab_size)
        vocab_size = logits.shape[-1]
        return logits.view(batch_size, group_size, vocab_size)


def diverse_beam_search_generate(model: torch.nn.Module,
                                input_ids: torch.Tensor,
                                attention_mask: Optional[torch.Tensor] = None,
                                num_groups: int = 2,
                                num_return_sequences: int = 4,
                                diversity_penalty: float = 0.5,
                                max_length: int = 512,
                                **kwargs) -> torch.Tensor:
    """
    Convenience function for diverse beam search generation.
    
    Args:
        model: The language model
        input_ids: Input token IDs
        attention_mask: Attention mask
        num_groups: Number of diverse groups
        num_return_sequences: Total number of sequences to return
        diversity_penalty: Diversity penalty strength
        max_length: Maximum generation length
        **kwargs: Additional arguments
        
    Returns:
        Generated sequences tensor
    """
    config = DiverseBeamSearchConfig(
        num_groups=num_groups,
        beam_size=num_return_sequences,
        diversity_penalty=diversity_penalty,
        max_length=max_length,
        **kwargs
    )
    
    searcher = DiverseBeamSearch(config)
    results = searcher.search(model, input_ids, attention_mask, **kwargs)
    
    return results['sequences']