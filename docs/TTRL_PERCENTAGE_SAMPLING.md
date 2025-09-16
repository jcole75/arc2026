# TTRL Sampling Strategies

## 🎯 **Overview**

The TTRL system supports two advanced sampling strategies for optimal training data selection:

1. **🆕 Per-Task Intelligent Sampling** (Recommended)
2. **📊 Percentage-Based Sampling** (Legacy)

---

## 🚀 **NEW: Per-Task Intelligent Sampling**

### **How It Works**

Instead of randomly sampling a percentage of the dataset, the new system:
- **Groups by Task**: Identifies unique tasks in your TTT dataset
- **Samples Per Task**: Takes exactly N samples from each task
- **Intelligent Selection**: Uses AI to choose the most valuable incorrect candidates
- **Complete Coverage**: Every task gets training data (no gaps!)

### **Configuration**

```python
'beam_search': {
    # Core beam search settings
    'num_beams': 8,
    'num_return_sequences': 6,
    'diversity_penalty': 1.0,
    'num_beam_groups': 2,
    'temperature': 1.2,
    
    # 🆕 NEW: Per-Task Intelligent Sampling
    'samples_per_task': 2,              # Exactly 2 samples per unique task
    'selection_strategy': 'max_diff',   # Choose most different from correct
    'diff_method': 'rowwise_char',      # Row-wise grid comparison
}
```

### **Selection Strategies**

- **`max_diff`**: Most different from correct answer (hardest cases)
- **`min_diff`**: Most similar to correct answer (subtle errors) 
- **`min_max_diff`**: Both most similar and most different (balanced)

### **Performance Benefits**

```
📊 Traditional: 5000 samples → 20% = 1000 samples → beam search
🚀 Per-Task: 5000 samples → 2 per task = 20 samples → beam search (50x faster!)
```

---

## 📊 **Legacy: Percentage-Based Sampling**

### **How It Works (Original System)**

The percentage-based system allows you to specify what percentage of your TTT dataset to use for beam search candidate generation.

## 🔧 **How It Works**

### **Before (Fixed max_samples):**
- `max_samples: 1000` - Use exactly 1000 samples regardless of TTT dataset size
- Problem: If TTT has 500 samples, you get 500. If TTT has 10K samples, you still only get 1000.

### **After (Percentage-based with constraints):**
```python
'sample_percentage': 30.0,      # Use 30% of TTT dataset
'max_samples': None,            # Override (None = use percentage)
'min_samples': 200,             # Safety net: at least 200 samples
'max_samples_cap': 1500,        # Cap: never more than 1500 samples
```

## 📊 **Configuration Examples**

### **codet5-small Model:**
```python
'beam_search': {
    'sample_percentage': 30.0,      # Use 30% of TTT dataset
    'min_samples': 200,             # Minimum 200 samples
    'max_samples_cap': 1500,        # Maximum 1500 samples
}
```

**Results:**
- TTT=1000 samples → 30% = 300 samples ✅
- TTT=5000 samples → 30% = 1500 samples (capped) ✅  
- TTT=500 samples → 30% = 150 → 200 samples (min applied) ✅

### **google/t5gemma-s-s-ul2 Model:**
```python
'beam_search': {
    'sample_percentage': 20.0,      # Use 20% of TTT dataset  
    'min_samples': 500,             # Minimum 500 samples
    'max_samples_cap': 2000,        # Maximum 2000 samples
}
```

**Results:**
- TTT=1000 samples → 20% = 200 → 500 samples (min applied) ✅
- TTT=5000 samples → 20% = 1000 samples ✅
- TTT=10000 samples → 20% = 2000 samples (capped) ✅

## ⚙️ **Configuration Parameters**

### **sample_percentage** (float)
- **Purpose**: Percentage of TTT dataset to use for TTRL
- **Range**: 1.0 - 100.0
- **Examples**: 
  - `20.0` = Use 20% of TTT samples
  - `50.0` = Use 50% of TTT samples

### **min_samples** (int)
- **Purpose**: Safety net to ensure minimum quality
- **Use case**: Small TTT datasets where percentage might be too low
- **Example**: If TTT has 500 samples and percentage is 10%, you'd get 50 samples, but min_samples=200 ensures you get 200

### **max_samples_cap** (int) 
- **Purpose**: Prevent excessive processing time/memory usage
- **Use case**: Large TTT datasets where percentage might be too high
- **Example**: If TTT has 20K samples and percentage is 30%, you'd get 6K samples, but max_samples_cap=2000 limits it to 2000

### **max_samples** (int, optional)
- **Purpose**: Override percentage system entirely
- **Use case**: When you need exact control
- **Example**: `max_samples: 1000` ignores percentage and uses exactly 1000 samples

## 🚀 **Benefits**

1. **Adaptive**: Automatically scales with your TTT dataset size
2. **Safe**: Min/max constraints prevent edge cases
3. **Efficient**: Process reasonable amounts regardless of TTT size
4. **Flexible**: Can still override with exact numbers if needed
5. **Intuitive**: "Use 30% of my training data" is much clearer than "use 1000 samples"

## 📈 **Real-World Examples**

### **Small Model (codet5-small) - Conservative 30%:**
- Small TTT (1K samples) → 300 TTRL samples
- Medium TTT (5K samples) → 1500 TTRL samples  
- Large TTT (10K samples) → 1500 TTRL samples (capped)

### **Large Model (t5gemma) - Aggressive 20%:**
- Small TTT (1K samples) → 500 TTRL samples (min applied)
- Medium TTT (5K samples) → 1000 TTRL samples
- Large TTT (10K samples) → 2000 TTRL samples (capped)

## 🔍 **Implementation Details**

The system calculates samples as follows:
```python
# 1. Calculate based on percentage
calculated_samples = int(total_ttt_samples * (sample_percentage / 100.0))

# 2. Apply constraints
final_samples = max(min_samples, min(calculated_samples, max_samples_cap))

# 3. Log the decision
logger.info(f"TTT dataset: {total_ttt_samples} samples")
logger.info(f"TTRL percentage: {sample_percentage}% = {calculated_samples} samples")  
logger.info(f"After constraints: {final_samples} samples")
```

## 🎯 **Usage**

No code changes needed! Just run your ARC solution and you'll see logs like:
```
TTT dataset: 5000 samples
TTRL percentage: 30.0% = 1500 samples
After constraints (min=200, max=1500): 1500 samples
Will process 1500 samples from TTT dataset
```

This makes TTRL much more intuitive and adaptive to different dataset sizes!

---

## 🔄 **Migration Guide**

### **Switching to Per-Task Sampling**

**Step 1**: Update your configuration
```python
# OLD (Percentage-based)
'beam_search': {
    'sample_percentage': 20.0,
    'max_samples': None,
    'min_samples': 500,
    'max_samples_cap': 2000,
}

# NEW (Per-task)  
'beam_search': {
    'samples_per_task': 2,          # 2 samples per task
    'selection_strategy': 'max_diff', # Focus on challenging cases
    'diff_method': 'rowwise_char',  # Grid comparison
    
    # Keep these for fallback (ignored when samples_per_task is set)
    'sample_percentage': 20.0,
    'max_samples': None,
    'min_samples': 500,
    'max_samples_cap': 2000,
}
```

**Step 2**: Choose your strategy
- **Conservative**: `samples_per_task: 1` (fastest)
- **Balanced**: `samples_per_task: 2` (recommended)
- **Intensive**: `samples_per_task: 3` (comprehensive)

**Step 3**: Monitor the logs
```
[TTRL Beam Search] Loaded full dataset with 3000 samples
[TTRL Beam Search] Per-task sampling: 10 unique tasks
[TTRL Beam Search] Sampled 2 samples per task = 20 total samples for beam search
```

### **Performance Expectations**

| Strategy | Dataset Size | Samples Processed | Expected Speedup |
|----------|-------------|-------------------|------------------|
| Percentage (20%) | 5000 | 1000 | 1x (baseline) |
| Per-Task (1/task) | 5000 | 10 | 100x faster |
| Per-Task (2/task) | 5000 | 20 | 50x faster |
| Per-Task (3/task) | 5000 | 30 | 33x faster |

### **When to Use Each Strategy**

**🆕 Use Per-Task Sampling When:**
- You want complete task coverage
- You need predictable training time
- You want to focus on quality over quantity
- You have limited compute resources

**📊 Use Percentage-Based When:**
- You want to maintain legacy behavior
- You have very large datasets (>10K samples)
- You don't have task_id information in your dataset
- You want to sample across task difficulty distributions

---

## 🎉 **Recommendation**

**Switch to Per-Task Sampling for:**
- ⚡ **50-100x faster beam search**
- 🎯 **Complete task coverage** 
- 📊 **Predictable results**
- 🧠 **Higher quality training pairs**

The new system is backward compatible, so you can try it risk-free!